"""Training workspace for diffusion policy with unlearning capability.

Implements gradient ascent on bad samples (as described by Nico)
"""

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
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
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
        cfg.training.unlearning.bad_dataset_path: str - Path to bad samples zarr
        cfg.training.unlearning.strength: float - Unlearning strength parameter c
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

    def _compute_unreduced_loss(self, batch):
        """Compute per-sample loss without reduction.

        This is a modified version of the model's compute_loss that returns
        unreduced per-sample losses instead of the mean loss. This allows us
        to apply different weights to good and bad samples.

        Args:
            batch: Dictionary with 'obs' and 'action' keys

        Returns:
            torch.Tensor: Per-sample losses of shape [batch_size]
        """
        # This is essentially the same as DiffusionUnetImagePolicy.compute_loss
        # but returns unreduced loss. We need to access the model's internal methods.
        model = self.model

        # normalize input
        nobs = model.normalizer.normalize(batch["obs"])
        nactions = model.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory

        if model.obs_as_global_cond:
            # reshape B, T, ... to B*T
            from diffusion_policy.common.pytorch_util import dict_apply

            this_nobs = dict_apply(nobs, lambda x: x[:, : model.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = model.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            # reshape B, T, ... to B*T
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = model.obs_encoder(this_nobs)
            # reshape back to B, T, Do
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        # generate impainting mask
        condition_mask = model.mask_generator(trajectory.shape)

        # Sample noise
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        noise_new = noise + model.input_pertub * torch.randn(trajectory.shape, device=trajectory.device)

        # Sample timesteps
        timesteps = torch.randint(
            0, model.noise_scheduler.config.num_train_timesteps, (trajectory.shape[0],), device=trajectory.device
        ).long()

        # Add noise
        noisy_trajectory = model.noise_scheduler.add_noise(trajectory, noise_new, timesteps)

        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Predict the noise residual
        pred = model.model(noisy_trajectory, timesteps, local_cond=local_cond, global_cond=global_cond)

        pred_type = model.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        from einops import reduce

        loss = torch.nn.functional.mse_loss(pred, target, reduction="none")
        loss = loss * loss_mask.type(loss.dtype)
        # Reduce to per-sample loss (mean over all dimensions except batch)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean(dim=-1)  # Mean over the flattened dimensions

        return loss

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

        # Check if unlearning is enabled
        unlearning_enabled = cfg.training.get("unlearning", {}).get("enabled", False)
        unlearning_strength = cfg.training.get("unlearning", {}).get("strength", 1.0)

        if unlearning_enabled:
            print(f"\n{'='*60}")
            print(f"UNLEARNING ENABLED")
            print(f"  Strength (c): {unlearning_strength}")
            print(f"  Bad dataset: {cfg.training.unlearning.bad_dataset_path}")
            print(f"{'='*60}\n")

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
            accelerator.print(f"Finetune from checkpoint {finetune_ckpt_path}")
            self.load_checkpoint(path=finetune_ckpt_path, exclude_keys=["optimizer"], include_keys=tuple())

        # Configure datasets
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        good_dataloader = DataLoader(dataset, **cfg.dataloader)

        # Load bad samples dataset if unlearning is enabled
        bad_dataloader = None
        if unlearning_enabled:
            bad_dataset_cfg = copy.deepcopy(cfg.task.dataset)
            bad_dataset_cfg.zarr_path = cfg.training.unlearning.bad_dataset_path
            bad_dataset = hydra.utils.instantiate(bad_dataset_cfg)
            assert isinstance(bad_dataset, BaseImageDataset)
            bad_dataloader = DataLoader(bad_dataset, **cfg.dataloader)
            accelerator.print(f"Bad dataset: {len(bad_dataset)} samples, {len(bad_dataloader)} batches")

        # Validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        accelerator.print(f"Good dataset: {len(dataset)} samples, {len(good_dataloader)} batches")
        accelerator.print(f"Val dataset: {len(val_dataset)} samples")

        # Configure training components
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

        # EMA
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = EMAModel(model=self.model, power=cfg.training.ema_power)

        # Prepare with accelerator
        if unlearning_enabled:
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

        # Configure environment runner
        env_runner: BaseImageRunner
        env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        # Checkpoint manager
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"), **cfg.checkpoint.topk
        )

        # JSON logger
        json_logger = JsonLogger(os.path.join(self.output_dir, "logs.json.txt"))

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

                        # ========================================================================
                        # Combine good and bad batches into single forward pass
                        # ========================================================================
                        # Instead of calling the model twice (once for good, once for bad), we:
                        # 1. Concatenate the batches
                        # 2. Run one forward pass through the model (encoder + diffusion network)
                        # 3. Split the unreduced per-sample losses
                        # 4. Compute separate means and apply weights
                        #
                        # This is more efficient because:
                        # - Single pass through expensive image encoder
                        # - Better GPU utilization with larger batch
                        # - Reduces memory fragmentation
                        #
                        # The combined forward pass computes the same result as two separate passes:
                        #   Combined: loss_all = model([good_batch; bad_batch])
                        #            -> split into loss_good and loss_bad
                        #            -> L_total = mean(loss_good) - c * mean(loss_bad)
                        #   Separate: loss_good = model(good_batch), loss_bad = model(bad_batch)
                        #            -> L_total = mean(loss_good) - c * mean(loss_bad)
                        # ========================================================================

                        # Concatenate observations and actions from both batches
                        combined_batch = {
                            "obs": {},
                            "action": torch.cat([good_batch["action"], bad_batch["action"]], dim=0),
                        }

                        # Concatenate image observations
                        for key in good_batch["obs"].keys():
                            combined_batch["obs"][key] = torch.cat(
                                [good_batch["obs"][key], bad_batch["obs"][key]], dim=0
                            )

                        # Get batch sizes for splitting later
                        good_batch_size = good_batch["action"].shape[0]
                        bad_batch_size = bad_batch["action"].shape[0]

                        # Single forward pass to get unreduced per-sample losses
                        combined_loss_unreduced = self._compute_unreduced_loss(combined_batch)

                        # Split losses back into good and bad
                        good_losses = combined_loss_unreduced[:good_batch_size]
                        bad_losses = combined_loss_unreduced[good_batch_size:]

                        # Compute weighted loss contributions
                        # L_total = mean(L_good) - c * mean(L_bad)
                        # We use mean reduction for each term separately to properly weight them
                        good_loss_mean = good_losses.mean()
                        bad_loss_mean = bad_losses.mean()

                        # Total loss with unlearning (gradient descent on good, gradient ascent on bad)
                        loss = (
                            good_loss_mean - unlearning_strength * bad_loss_mean
                        ) / cfg.training.gradient_accumulate_every

                        # Track losses separately for logging
                        train_good_losses.append(good_loss_mean.item())
                        train_bad_losses.append(bad_loss_mean.item())

                    else:
                        # Standard training: gradient descent on good samples only
                        good_loss = self.model.compute_loss(good_batch)
                        loss = good_loss / cfg.training.gradient_accumulate_every

                    # Backward pass
                    accelerator.backward(loss)

                    # Monitor gradient norm (after backward, before optimizer step)
                    # This helps monitor training stability and tune the unlearning_strength parameter
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        grad_norm = self._compute_model_gradient_norm()
                        train_grad_norms.append(grad_norm)

                    # Optimizer step
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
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
                        postfix_dict["good_loss"] = good_loss_mean.item()
                        postfix_dict["bad_loss"] = bad_loss_mean.item()

                    tepoch.set_postfix(postfix_dict, refresh=False)

                    step_log = {
                        "train_loss": raw_loss_cpu,
                        "global_step": self.global_step,
                        "epoch": self.epoch,
                        "lr": lr_scheduler.get_last_lr()[0],
                    }

                    if unlearning_enabled:
                        step_log["train_good_loss"] = good_loss_mean.item()
                        step_log["train_bad_loss"] = bad_loss_mean.item()
                        step_log["train_loss_ratio"] = bad_loss_mean.item() / (good_loss_mean.item() + 1e-8)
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
                        loss = self.model.compute_loss(batch)
                        val_losses.append(loss.item())
                        if (cfg.training.max_val_steps is not None) and batch_idx >= (cfg.training.max_val_steps - 1):
                            break

            val_loss = np.mean(val_losses)
            step_log["val_loss"] = val_loss

            # Validation on bad data (if unlearning is enabled)
            # Important: We want this loss to be HIGH (model should NOT fit bad data well)
            if unlearning_enabled and bad_dataloader is not None:
                val_bad_losses = []
                with torch.no_grad():
                    with tqdm.tqdm(
                        bad_dataloader,
                        desc=f"Bad validation epoch {self.epoch}",
                        leave=False,
                        mininterval=cfg.training.tqdm_interval_sec,
                    ) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                            loss = self.model.compute_loss(batch)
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
            if (self.epoch % cfg.checkpoint.save_freq) == 0:
                self.save_checkpoint()
            if (self.epoch % cfg.checkpoint.save_last_freq) == 0:
                self.save_checkpoint(tag="latest")

            # Policy rollout and evaluation
            if (self.epoch % cfg.training.rollout_every) == 0:
                runner_log = env_runner.run(self.model)
                step_log.update(runner_log)

                # Topk checkpoint management
                if cfg.checkpoint.topk.monitor_key == "train_loss":
                    score = -train_loss
                elif cfg.checkpoint.topk.monitor_key == "val_loss":
                    score = -val_loss
                elif cfg.checkpoint.topk.monitor_key == "test_mean_score":
                    score = runner_log["test/mean_score"]
                else:
                    raise ValueError(f"Unknown monitor key: {cfg.checkpoint.topk.monitor_key}")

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
