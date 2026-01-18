"""Training workspace for diffusion policy with unlearning capability.

Implements gradient ascent on bad samples (as described by Nico)
"""
if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import copy
import os
import pathlib
import random

import hydra
import numpy as np
import torch
import tqdm
import wandb
from accelerate import Accelerator
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.dataset.umi_dataset import UmiDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
# Import local modified policy (with robust loss support)
from workspace.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainDiffusionWithUnlearning(BaseWorkspace):
    """Training workspace that supports unlearning bad behavior via gradient ascent.

    This extends the standard diffusion policy training to support a secondary
    "bad samples" dataset. During training, we apply:
    - Gradient descent on good samples (standard training)
    - Gradient ascent on bad samples (unlearning)

    - "model" refers to the neural network (DiffusionUnetImagePolicy)
    - "loss" refers to the scalar objective value computed by the model
    - When we call self.model(batch), it internally computes the diffusion loss
      (MSE between predicted and actual noise) and returns the mean loss value

    The unlearning objective is:
        L_total = L_good - c * L_bad
    where:
        - L_good = mean loss on good samples (we want to minimize this)
        - L_bad = mean loss on bad samples (we want to maximize this, hence negative sign)
        - c = unlearning strength parameter (controls the weight of the unlearning term)

    Configuration requirements:
        cfg.training.unlearning.enabled: bool - Enable unlearning
        cfg.training.unlearning.strength: float - Unlearning strength parameter c
        cfg.task.dataset.dataset_paths: list - Good dataset paths (must contain '_reconstructed_success')

    Note: Bad dataset paths are automatically derived by replacing '_reconstructed_success' with '_original_failed'
    """

    include_keys = ["global_step", "epoch"]
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: DiffusionUnetImagePolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: DiffusionUnetImagePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # Optionally freeze the vision encoder to prevent catastrophic forgetting
        if cfg.training.get("freeze_encoder", False):
            for param in self.model.obs_encoder.parameters():
                param.requires_grad = False
            print("==> Froze obs_encoder parameters")
            param_groups = [{"params": self.model.model.parameters()}]
        else:
            # Configure optimizer with potentially different learning rates for encoder
            obs_encoder_lr = cfg.optimizer.lr
            if cfg.policy.obs_encoder.pretrained:
                obs_encoder_lr *= 0.1
                print("==> reduce pretrained obs_encoder's lr")

            obs_encoder_params = []
            for param in self.model.obs_encoder.parameters():
                if param.requires_grad:
                    obs_encoder_params.append(param)

            print(f"obs_encoder params: {len(obs_encoder_params)}")
            param_groups = [{"params": self.model.model.parameters()}, {"params": obs_encoder_params, "lr": obs_encoder_lr}]

        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=param_groups)

        # configure training state
        self.global_step = 0
        self.epoch = 0

    def _compute_model_gradient_norm(self):
        """Compute the L2 norm of the model's current gradients.

        This is used to monitor the magnitude of gradient updates, which helps
        tune the unlearning_strength parameter to balance good and bad samples.

        Returns:
            float: L2 norm of gradients across all model parameters
        """
        total_norm = 0.0
        for param in self.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm**0.5
        return total_norm

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        print("FINETUNE CKPT:", cfg.training.finetune_checkpoint_path)
        print("UNLEARNING:", cfg.training.unlearning.enabled)

        # Check if unlearning is enabled
        unlearning_enabled = cfg.training.get("unlearning", {}).get("enabled", False)
        unlearning_strength = cfg.training.get("unlearning", {}).get("strength", 1.0)
        # mode: "gradient_ascent" (default), "dpo", "divergence_weighted"
        unlearning_mode = cfg.training.get("unlearning", {}).get("mode", "gradient_ascent")

        accelerator = Accelerator(log_with="wandb", mixed_precision=cfg.training.mixed_precision)
        wandb_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        wandb_cfg.pop("project")
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={"wandb": wandb_cfg},
        )

        # Resume or finetune
        assert not (cfg.training.resume and cfg.training.finetune_checkpoint_path is not None)
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                accelerator.print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        if cfg.training.finetune_checkpoint_path is not None:
            finetune_ckpt_path = pathlib.Path(cfg.training.finetune_checkpoint_path)

            # Check if file exists
            if not finetune_ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {finetune_ckpt_path}")

            accelerator.print(f"Finetune from checkpoint {finetune_ckpt_path}")

            # Load raw model + ema_model from checkpoint (exclude only optimizer)
            self.load_checkpoint(path=finetune_ckpt_path, exclude_keys=["optimizer"], include_keys=tuple(), map_location='cpu')

            # Verify loading worked
            accelerator.print(f"Successfully loaded checkpoint. Starting from epoch {self.epoch}, step {self.global_step}")
        
        # Set up compute_loss with robust loss support.
        # The FlowPolicy's _compute_loss always uses MSE. We wrap it to support
        # Welsch and Geman-McClure robust losses (configured via policy.robust_loss_type).
        robust_loss_type = cfg.policy.get('robust_loss_type', 'mse')
        robust_loss_c = cfg.policy.get('robust_loss_c', 0.15)
        accelerator.print(f"Robust loss: type={robust_loss_type}, c={robust_loss_c}")

        if robust_loss_type in ('mse', None):
            # Standard MSE - just alias the original method
            # Store as standalone function to survive DDP wrapping (accelerator.prepare
            # wraps self.model in DistributedDataParallel which hides custom attributes)
            self._compute_loss_fn = self.model._compute_loss
            accelerator.print("Using FlowPolicy _compute_loss (MSE)")
        else:
            # Wrap _compute_loss to apply robust loss instead of MSE
            accelerator.print(f"Wrapping FlowPolicy loss with robust loss: {robust_loss_type}")
            import types
            from einops import reduce as einops_reduce

            def _robust_compute_loss(model_self, batch, _loss_type=robust_loss_type, _loss_c=robust_loss_c):
                """Flow matching loss with robust loss function instead of MSE."""
                assert "valid_mask" not in batch
                nobs = model_self.normalizer.normalize(batch["obs"])
                nactions = model_self.normalizer["action"].normalize(batch["action"])

                assert model_self.obs_as_global_cond
                global_cond = model_self.obs_encoder(nobs)

                if model_self.train_diffusion_n_samples != 1:
                    global_cond = torch.repeat_interleave(global_cond, repeats=model_self.train_diffusion_n_samples, dim=0)
                    nactions = torch.repeat_interleave(nactions, repeats=model_self.train_diffusion_n_samples, dim=0)

                trajectory = nactions
                noise = torch.randn(trajectory.shape, device=trajectory.device)
                noise_new = noise + model_self.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)

                timesteps = model_self.noise_scheduler.timesteps.to(trajectory.device)[
                    torch.randint(0, model_self.noise_scheduler.config.num_train_timesteps, (nactions.shape[0],), device=trajectory.device).long()
                ]

                noisy_trajectory = model_self.noise_scheduler.scale_noise(trajectory, timesteps, noise_new)
                pred = model_self.model(noisy_trajectory, timesteps, local_cond=None, global_cond=global_cond)
                target = noise - trajectory

                # Apply robust loss
                error = pred - target
                if _loss_type in ('welsch', 'w', 'W'):
                    loss = _loss_c**2 * (1 - torch.exp(-(error / _loss_c)**2))
                elif _loss_type in ('geman_mcclure', 'gm', 'GM'):
                    error_sq = error ** 2
                    loss = error_sq / (_loss_c**2 + error_sq)
                else:
                    loss = error ** 2  # fallback to MSE

                loss = einops_reduce(loss, "b ... -> b (...)", "mean")
                loss = loss.mean()
                return loss

            # Store as standalone function to survive DDP wrapping (accelerator.prepare
            # wraps self.model in DistributedDataParallel which hides custom attributes)
            self._compute_loss_fn = types.MethodType(_robust_compute_loss, self.model)


        # Configure datasets
        dataset: UmiDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, UmiDataset)
        good_dataloader = DataLoader(dataset, **cfg.dataloader)

        # Load bad samples dataset if unlearning is enabled
        bad_dataloader = None
        if unlearning_enabled:
            # Check that dataset_paths exists
            if not hasattr(cfg.task.dataset, 'dataset_paths') or cfg.task.dataset.dataset_paths is None:
                raise ValueError(
                    "Unlearning enabled but cfg.task.dataset.dataset_paths is not set. "
                    "Please specify task.dataset_paths in your config or via command line."
                )

            good_paths = cfg.task.dataset.dataset_paths
            # Handle Hydra/OmegaConf types
            import ast
            from omegaconf import ListConfig
            if isinstance(good_paths, str):
                good_paths = ast.literal_eval(good_paths)
            elif isinstance(good_paths, ListConfig):
                good_paths = list(good_paths)  # Convert OmegaConf list to Python list
            
            bad_dataset_cfg = copy.deepcopy(cfg.task.dataset)
            if isinstance(good_paths, list):
                bad_paths = []
                for path in good_paths:
                    if '_reconstructed_success' not in path:
                        # Skip paths without paired bad data (e.g. original training data)
                        continue
                    bad_paths.append(path.replace('_reconstructed_success', '_original_failed'))
            else:
                if '_reconstructed_success' not in good_paths:
                    raise ValueError(
                        f"Good dataset path '{good_paths}' must contain '_reconstructed_success' suffix. "
                        f"Cannot auto-derive bad dataset path."
                    )
                bad_paths = good_paths.replace('_reconstructed_success', '_original_failed')

            bad_dataset_cfg.dataset_paths = bad_paths
            bad_dataset = hydra.utils.instantiate(bad_dataset_cfg)

            # Create bad_dataloader for all modes except divergence_weighted
            # (divergence_weighted creates its own dataloader with WeightedRandomSampler below)
            if unlearning_mode != "divergence_weighted":
                bad_dataloader = DataLoader(bad_dataset, **cfg.dataloader)
                accelerator.print(f"Bad dataset: {len(bad_dataset)} samples, {len(bad_dataloader)} batches")

            # Print summary
            print(f"\n{'='*60}")
            print(f"UNLEARNING ENABLED")
            print(f"  Strength (c): {unlearning_strength}")
            print(f"  Mode:         {unlearning_mode}")
            print(f"  Good dataset: {good_paths}")
            print(f"  Bad dataset:  {bad_paths}")
            print(f"{'='*60}\n")

        # Pre-load divergence weights if using divergence_weighted mode
        divergence_weights_map: dict = {}
        if unlearning_enabled and unlearning_mode == "divergence_weighted":
            import json as _json
            loaded, missing = 0, 0
            for path in (bad_paths if isinstance(bad_paths, list) else [bad_paths]):
                pair_dir = os.path.dirname(path)
                info_file = os.path.join(pair_dir, "divergence_info.json")
                if os.path.exists(info_file):
                    with open(info_file) as f:
                        info = _json.load(f)
                    divergence_weights_map[path] = float(info.get("divergence_weight", 1.0))
                    loaded += 1
                else:
                    divergence_weights_map[path] = 1.0  # fallback: uniform
                    missing += 1
            accelerator.print(f"Divergence weights: loaded={loaded}, missing={missing} (using 1.0)")

            assert isinstance(bad_dataset, UmiDataset)
            bad_dataloader = DataLoader(bad_dataset, **cfg.dataloader)
            accelerator.print(f"Bad dataset: {len(bad_dataset)} samples, {len(bad_dataloader)} batches")

        # Validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        # Validation dataset (bad samples) - if unlearning is enabled
        val_bad_dataloader = None
        if unlearning_enabled and bad_dataloader is not None:
            val_bad_dataset = bad_dataset.get_validation_dataset()
            val_bad_dataloader = DataLoader(val_bad_dataset, **cfg.val_dataloader)
            accelerator.print(f"Bad val dataset: {len(val_bad_dataset)} samples")
            
        accelerator.print(f"Good dataset: {len(dataset)} samples, {len(good_dataloader)} batches")
        accelerator.print(f"Val dataset: {len(val_dataset)} samples")

        # Configure normalizer
        # When finetuning, preserve the normalizer from the checkpoint (it was trained
        # on the original dataset's statistics). Recomputing from the small finetuning
        # dataset would give wrong scaling and break the model.
        if cfg.training.finetune_checkpoint_path is not None:
            accelerator.print("Finetuning: keeping normalizer from checkpoint (not recomputing from finetuning data)")
        else:
            normalizer = dataset.get_normalizer()
            self.model.set_normalizer(normalizer)
            if cfg.training.use_ema:
                self.ema_model.set_normalizer(normalizer)

        # LR scheduler
        # Use max of good and bad dataloader lengths to ensure scheduler covers full training
        # (since we iterate through good_dataloader and cycle through bad_dataloader)
        num_batches_per_epoch = len(good_dataloader)
        if unlearning_enabled and bad_dataloader is not None:
            num_batches_per_epoch = max(len(good_dataloader), len(bad_dataloader))

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(num_batches_per_epoch * cfg.training.num_epochs)
            // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1,
        )

        # Prepare with accelerator (must happen before EMA creation so model is on GPU)
        ema: EMAModel = None
        if unlearning_enabled:
            if val_bad_dataloader is not None:
                good_dataloader, bad_dataloader, val_dataloader, val_bad_dataloader, self.model, self.optimizer, lr_scheduler = (
                    accelerator.prepare(
                        good_dataloader, bad_dataloader, val_dataloader, val_bad_dataloader, self.model, self.optimizer, lr_scheduler
                    )
                )
            else:
                good_dataloader, bad_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = (
                    accelerator.prepare(
                        good_dataloader, bad_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
                    )
                )
            # Create iterator for bad samples
            bad_iter = iter(bad_dataloader)
        else:
            good_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
                good_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler
            )

        # EMA - created AFTER accelerator.prepare so weights can be moved to GPU.
        # NOTE: EMAModel.__init__ calls model.eval() and model.requires_grad_(False) on the
        # passed reference, so we MUST pass a deep copy, not self.model itself.
        if cfg.training.use_ema:
            # If we loaded a pretrained ema_model, use it as the EMA starting point
            # (better initialization than starting from the raw model).
            unwrapped = accelerator.unwrap_model(self.model)
            if self.ema_model is not None:
                ema_init = copy.deepcopy(unwrapped)
                ema_init.load_state_dict(self.ema_model.state_dict())
            else:
                ema_init = copy.deepcopy(unwrapped)
            ema = EMAModel(model=ema_init, power=cfg.ema.power)
            # Keep self.ema_model pointing to the EMA's averaged model so it gets
            # saved correctly by save_checkpoint / save_payload.
            self.ema_model = ema.averaged_model
        # Configure environment runner
        env_runner: BaseImageRunner
        env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        # Ensure directories exists
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)

        # Checkpoint manager
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"), **cfg.checkpoint.topk
        )

        # JSON logger
        json_logger = JsonLogger(os.path.join(self.output_dir, "logs.json.txt"))
        json_logger.start()
        
        # Training loop
        device = accelerator.device

        for local_epoch_idx in range(cfg.training.num_epochs):
            step_log = dict()

            # Training phase
            self.model.train()
            train_losses = []
            train_good_losses = []
            train_bad_losses = []
            train_grad_norms = []

            with tqdm.tqdm(
                good_dataloader,
                desc=f"Training epoch {self.epoch}",
                leave=False,
                mininterval=cfg.training.tqdm_interval_sec,
            ) as tepoch:
                for batch_idx, good_batch in enumerate(tepoch):
                    # Transfer good batch to device
                    good_batch = dict_apply(good_batch, lambda x: x.to(device, non_blocking=True))

                    if unlearning_enabled:
                        # Get bad batch
                        try:
                            bad_batch = next(bad_iter)
                        except StopIteration:
                            # Restart bad dataloader if we run out
                            bad_iter = iter(bad_dataloader)
                            bad_batch = next(bad_iter)

                        bad_batch = dict_apply(bad_batch, lambda x: x.to(device, non_blocking=True))

                        # Compute losses separately (simpler and more compatible)
                        good_loss = self._compute_loss_fn(good_batch)
                        bad_loss = self._compute_loss_fn(bad_batch)
                        
                        # Total loss with unlearning (gradient descent on good, gradient ascent on bad)
                        # L_total = L_good - c * L_bad
                        loss = (good_loss - unlearning_strength * bad_loss) / cfg.training.gradient_accumulate_every

                        # Track losses separately for logging
                        train_good_losses.append(good_loss.item())
                        train_bad_losses.append(bad_loss.item())

                    else:
                        # Standard training: gradient descent on good samples only
                        good_loss = self._compute_loss_fn(good_batch)
                        loss = good_loss / cfg.training.gradient_accumulate_every
                    # Backward pass
                    accelerator.backward(loss)
                    
                    # Monitor gradient norm (after backward, before optimizer step)
                    # This helps monitor training stability and tune the unlearning_strength parameter
                    # Then optimizer step
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        grad_norm = self._compute_model_gradient_norm()
                        train_grad_norms.append(grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()

                    # Update EMA
                    if cfg.training.use_ema:
                        ema.step(accelerator.unwrap_model(self.model))

                    # Logging
                    raw_loss_cpu = loss.item() * cfg.training.gradient_accumulate_every
                    train_losses.append(raw_loss_cpu)

                    postfix_dict = {"loss": raw_loss_cpu}
                    if unlearning_enabled:
                        postfix_dict["good_loss"] = good_loss.item()
                        postfix_dict["bad_loss"] = bad_loss.item()

                    tepoch.set_postfix(postfix_dict, refresh=False)

                    step_log = {
                        "train_loss": raw_loss_cpu,
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "lr": lr_scheduler.get_last_lr()[0],
                    }


                    if unlearning_enabled:
                        step_log["train_good_loss"] = good_loss.item()
                        step_log["train_bad_loss"] = bad_loss.item()
                        step_log["train_loss_ratio"] = bad_loss.item() / (good_loss.item() + 1e-8)
                        step_log["unlearning_strength"] = unlearning_strength

                    if len(train_grad_norms) > 0:
                        step_log["train_grad_norm"] = train_grad_norms[-1]

                    is_last_batch = batch_idx == (len(good_dataloader) - 1)
                    if not is_last_batch:
                        accelerator.log(step_log, step=self.global_step)
                        json_logger.log(step_log)
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) and batch_idx >= (cfg.training.max_train_steps - 1):
                        break

            # End of epoch logging
            train_loss = np.mean(train_losses)
            step_log["train_loss"] = train_loss

            if unlearning_enabled and len(train_good_losses) > 0:
                step_log["train_good_loss_epoch"] = np.mean(train_good_losses)
                step_log["train_bad_loss_epoch"] = np.mean(train_bad_losses)
                step_log["train_loss_ratio_epoch"] = np.mean(train_bad_losses) / (np.mean(train_good_losses) + 1e-8)

            if len(train_grad_norms) > 0:
                step_log["train_grad_norm_epoch"] = np.mean(train_grad_norms)

            # Validation on good data
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                with tqdm.tqdm(
                    val_dataloader,
                    desc=f"Validation epoch {self.epoch}",
                    leave=False,
                    mininterval=cfg.training.tqdm_interval_sec,
                ) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        loss = self._compute_loss_fn(batch)
                        val_losses.append(loss.item())
                        if (cfg.training.max_val_steps is not None) and batch_idx >= (cfg.training.max_val_steps - 1):
                            break

            val_loss = np.mean(val_losses)
            step_log["val_loss"] = val_loss

            # ========================================
            # Validation on BAD data (if unlearning enabled)
            # ========================================
            # Important: We want this loss to be HIGH (model should NOT fit bad data well)
            # We validate on the VALIDATION split of bad data (not training split) to check generalization
            if unlearning_enabled and val_bad_dataloader is not None:
                val_bad_losses = []
                with torch.no_grad():
                    with tqdm.tqdm(
                        val_bad_dataloader,
                        desc=f"Bad validation epoch {self.epoch}",
                        leave=False,
                        mininterval=cfg.training.tqdm_interval_sec,
                    ) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                            loss = self._compute_loss_fn(batch)
                            val_bad_losses.append(loss.item())
                            if (cfg.training.max_val_steps is not None) and batch_idx >= (
                                cfg.training.max_val_steps - 1
                            ):
                                break

                val_bad_loss = np.mean(val_bad_losses)
                step_log["val_bad_loss"] = val_bad_loss
                # Log the ratio to monitor if bad loss is staying high relative to good loss
                step_log["val_loss_ratio"] = val_bad_loss / (val_loss + 1e-8)

            # Checkpoint saving
            if (self.epoch % cfg.training.checkpoint_every) == 0:
                self.save_checkpoint(tag="checkpoint_epoch_%d" % self.epoch)
            if cfg.checkpoint.get('save_last_ckpt', True):
                self.save_checkpoint(tag="latest")

            # Policy rollout and evaluation
            if (self.epoch % cfg.training.rollout_every) == 0 and self.epoch > 0:
                runner_log = env_runner.run(self.model)
                step_log.update(runner_log)

                # Topk checkpoint management with support for val_bad_loss monitoring
                monitor_key = cfg.checkpoint.topk.monitor_key
                if monitor_key == "train_loss":
                    score = -train_loss
                elif monitor_key == "val_loss":
                    score = -val_loss
                elif monitor_key == "val_bad_loss":
                    # Higher bad validation loss is better (model is less confident on bad data)
                    score = step_log.get("val_bad_loss", 0.0)
                elif monitor_key == "val_loss_ratio":
                    # Higher ratio is better (bad loss >> good loss)
                    score = step_log.get("val_loss_ratio", 0.0)
                elif monitor_key == "test_mean_score":
                    score = runner_log["test/mean_score"]
                else:
                    raise ValueError(f"Unknown monitor key: {monitor_key}")
                topk_ckpt_path = topk_manager.get_ckpt_path(score)
                if topk_ckpt_path is not None:
                    self.save_checkpoint(path=topk_ckpt_path)

            # Final logging
            accelerator.log(step_log, step=self.global_step)
            json_logger.log(step_log)
            self.global_step += 1
            self.epoch += 1

        # Cleanup
        accelerator.end_training()

@hydra.main(
    version_base=None,
    config_path=".",  # Config is in same directory
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainDiffusionWithUnlearning(cfg)
    workspace.run()

if __name__ == "__main__":
    main()