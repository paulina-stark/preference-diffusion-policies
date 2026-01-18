"""Training workspace extending the unlearning workspace with additional loss modes.

New unlearning modes (set via training.unlearning.mode):
  - "gradient_ascent"     : original L_good - c*L_bad  (inherited, default)
  - "dpo"                 : -log σ(β*(L_bad - L_good)) — DPO-style with natural saturation
  - "divergence_weighted" : gradient_ascent but c scaled by pre-computed per-pair divergence
                            (requires running scripts/compute_divergence.py first)
"""
if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import copy
import json
import os
import pathlib
import random

import hydra
import numpy as np
import torch
import torch.nn.functional as F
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
from workspace.diffusion_unet_image_policy import DiffusionUnetImagePolicy
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

# Re-use the base workspace for __init__, checkpoint helpers, etc.
from workspace.train_diffusion_with_unlearning_workspace import TrainDiffusionWithUnlearning

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainDiffusionDPO(TrainDiffusionWithUnlearning):
    """Extends unlearning workspace with DPO and divergence-weighted loss modes."""

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        unlearning_enabled = cfg.training.get("unlearning", {}).get("enabled", False)
        unlearning_strength = cfg.training.get("unlearning", {}).get("strength", 1.0)
        unlearning_mode = cfg.training.get("unlearning", {}).get("mode", "gradient_ascent")

        print("FINETUNE CKPT:", cfg.training.finetune_checkpoint_path)
        print(f"UNLEARNING: enabled={unlearning_enabled}  mode={unlearning_mode}  strength={unlearning_strength}")

        accelerator = Accelerator(log_with="wandb", mixed_precision=cfg.training.mixed_precision)
        wandb_cfg = OmegaConf.to_container(cfg.logging, resolve=True)
        wandb_cfg.pop("project")
        accelerator.init_trackers(
            project_name=cfg.logging.project,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={"wandb": wandb_cfg},
        )

        assert not (cfg.training.resume and cfg.training.finetune_checkpoint_path is not None)
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                accelerator.print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        if cfg.training.finetune_checkpoint_path is not None:
            finetune_ckpt_path = pathlib.Path(cfg.training.finetune_checkpoint_path)
            if not finetune_ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {finetune_ckpt_path}")
            accelerator.print(f"Finetune from checkpoint {finetune_ckpt_path}")
            # Load raw model + ema_model from checkpoint (exclude only optimizer)
            self.load_checkpoint(path=finetune_ckpt_path, exclude_keys=["optimizer"],
                                 include_keys=tuple(), map_location="cpu")
            accelerator.print(f"Loaded checkpoint. Starting from epoch {self.epoch}, step {self.global_step}")

        # Robust loss setup (identical to base workspace)
        robust_loss_type = cfg.policy.get("robust_loss_type", "mse")
        robust_loss_c = cfg.policy.get("robust_loss_c", 0.15)
        accelerator.print(f"Robust loss: type={robust_loss_type}, c={robust_loss_c}")
        if robust_loss_type in ("mse", None):
            self._compute_loss_fn = self.model._compute_loss
            accelerator.print("Using FlowPolicy _compute_loss (MSE)")
        else:
            accelerator.print(f"Wrapping FlowPolicy loss with robust loss: {robust_loss_type}")
            import types
            from einops import reduce as einops_reduce

            def _robust_compute_loss(model_self, batch, _loss_type=robust_loss_type, _loss_c=robust_loss_c):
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
                    torch.randint(0, model_self.noise_scheduler.config.num_train_timesteps,
                                  (nactions.shape[0],), device=trajectory.device).long()
                ]
                noisy_trajectory = model_self.noise_scheduler.scale_noise(trajectory, timesteps, noise_new)
                pred = model_self.model(noisy_trajectory, timesteps, local_cond=None, global_cond=global_cond)
                target = noise - trajectory
                error = pred - target
                if _loss_type in ("welsch", "w", "W"):
                    loss = _loss_c**2 * (1 - torch.exp(-(error / _loss_c)**2))
                elif _loss_type in ("geman_mcclure", "gm", "GM"):
                    error_sq = error ** 2
                    loss = error_sq / (_loss_c**2 + error_sq)
                else:
                    loss = error ** 2
                loss = einops_reduce(loss, "b ... -> b (...)", "mean")
                return loss.mean()

            self._compute_loss_fn = types.MethodType(_robust_compute_loss, self.model)

        # Datasets
        dataset: UmiDataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, UmiDataset)
        good_dataloader = DataLoader(dataset, **cfg.dataloader)

        # Optional: balanced sampling — give equal weight to "original" vs "stop40" zarrs
        # so that neither group dominates gradient updates by sheer sample count.
        if cfg.training.get("balanced_sampling", False):
            from torch.utils.data import WeightedRandomSampler as _WRS
            import zarr as _zarr_bs
            import ast as _ast_bs
            good_paths_bs = cfg.task.dataset.dataset_paths
            if isinstance(good_paths_bs, str):
                good_paths_bs = _ast_bs.literal_eval(good_paths_bs)
            from omegaconf import ListConfig as _ListConfig
            if isinstance(good_paths_bs, _ListConfig):
                good_paths_bs = list(good_paths_bs)

            # Classify each zarr as "original" (baseline sim data) or "new" (stop40 pairs)
            orig_flags = [("diffuse_tomatoes_simulated_data" in p or "SPLIT.zarr" in p)
                          for p in good_paths_bs]
            n_orig_zarrs = sum(orig_flags)
            n_new_zarrs = len(good_paths_bs) - n_orig_zarrs
            accelerator.print(f"Balanced sampling: {n_orig_zarrs} original zarrs, {n_new_zarrs} new zarrs")

            # Count episodes per zarr
            zarr_ep_counts_bs = []
            for path in good_paths_bs:
                with _zarr_bs.ZipStore(path, mode="r") as _zs:
                    _n = int(_zarr_bs.open(_zs, mode="r")["meta"]["episode_ends"].shape[0])
                zarr_ep_counts_bs.append(_n)

            # Map episode index → zarr index
            cum_eps_bs = np.concatenate([[0], np.cumsum(zarr_ep_counts_bs)])
            rb_bs = dataset.replay_buffer
            ep_ends_bs = np.array(rb_bs.episode_ends[:]).astype(int)
            ep_starts_bs = np.concatenate([[0], ep_ends_bs[:-1]]).astype(int)

            # Count samples per zarr by scanning sampler indices
            zarr_sample_counts_bs = np.zeros(len(good_paths_bs), dtype=np.int64)
            for _pos, (_ci, _si, _ei) in enumerate(dataset.sampler.indices):
                _ep_idx = int(np.searchsorted(ep_starts_bs, _si, side="left"))
                _ep_idx = min(_ep_idx, len(ep_ends_bs) - 1)
                _z_idx = int(np.searchsorted(cum_eps_bs[1:], _ep_idx, side="right"))
                _z_idx = min(_z_idx, len(good_paths_bs) - 1)
                zarr_sample_counts_bs[_z_idx] += 1

            n_orig_samples = max(int(zarr_sample_counts_bs[np.array(orig_flags)].sum()), 1)
            n_new_samples = max(int(zarr_sample_counts_bs[~np.array(orig_flags)].sum()), 1)
            accelerator.print(f"  orig samples={n_orig_samples}, new samples={n_new_samples}")

            # Assign per-sample weight: 0.5 split between groups
            sample_weights_bs = np.zeros(len(dataset.sampler.indices), dtype=np.float32)
            for _pos, (_ci, _si, _ei) in enumerate(dataset.sampler.indices):
                _ep_idx = int(np.searchsorted(ep_starts_bs, _si, side="left"))
                _ep_idx = min(_ep_idx, len(ep_ends_bs) - 1)
                _z_idx = int(np.searchsorted(cum_eps_bs[1:], _ep_idx, side="right"))
                _z_idx = min(_z_idx, len(good_paths_bs) - 1)
                if orig_flags[_z_idx]:
                    sample_weights_bs[_pos] = 0.5 / n_orig_samples
                else:
                    sample_weights_bs[_pos] = 0.5 / n_new_samples

            _dl_cfg_bs = {k: v for k, v in cfg.dataloader.items() if k != "shuffle"}
            _bs_sampler = _WRS(
                weights=torch.from_numpy(sample_weights_bs),
                num_samples=len(sample_weights_bs),
                replacement=True,
            )
            good_dataloader = DataLoader(dataset, sampler=_bs_sampler, **_dl_cfg_bs)
            accelerator.print("Balanced sampling enabled for good_dataloader")

        # Optional: filter stop40 success episodes in the good_dataloader to suffix only.
        # The shared prefix (steps 0..diverge_step) of a stop40 success episode is
        # *identical* to the corresponding failed episode — training on it as a "good"
        # example teaches the failure action pattern. This removes those steps from the
        # positive training signal, keeping only the success-specific suffix.
        if cfg.training.get("good_suffix_filter", False):
            import ast as _ast_gsf
            from omegaconf import ListConfig as _LC_gsf
            _good_paths_gsf = cfg.task.dataset.dataset_paths
            if isinstance(_good_paths_gsf, str):
                _good_paths_gsf = _ast_gsf.literal_eval(_good_paths_gsf)
            if isinstance(_good_paths_gsf, _LC_gsf):
                _good_paths_gsf = list(_good_paths_gsf)

            # Load diverge_step per zarr (None = original zarr, keep all steps)
            _gsf_diverge = []
            _gsf_ep_counts = []
            for _gpath in _good_paths_gsf:
                if "_reconstructed_success" in _gpath:
                    _info = os.path.join(os.path.dirname(_gpath), "divergence_info.json")
                    _ds = 0
                    if os.path.exists(_info):
                        with open(_info) as _f:
                            _ds = int(json.load(_f).get("diverge_step", 0))
                    _gsf_diverge.append(_ds)
                    _gsf_ep_counts.append(1)  # stop40 zarrs always have 1 episode
                else:
                    _gsf_diverge.append(None)  # keep all steps for original zarrs
                    import zarr as _zarr_gsf
                    with _zarr_gsf.ZipStore(_gpath, mode="r") as _zs:
                        _n = int(_zarr_gsf.open(_zs, mode="r")["meta"]["episode_ends"].shape[0])
                    _gsf_ep_counts.append(_n)

            _gsf_cum_ep = np.concatenate([[0], np.cumsum(_gsf_ep_counts)])
            _rb_gsf = dataset.replay_buffer
            _ep_ends_gsf = np.array(_rb_gsf.episode_ends[:]).astype(int)
            _ep_starts_gsf = np.concatenate([[0], _ep_ends_gsf[:-1]]).astype(int)

            _kept_gsf = []
            for _pos, (_ci, _si, _ei) in enumerate(dataset.sampler.indices):
                _ep_idx = int(np.searchsorted(_ep_starts_gsf, _si, side="left"))
                _z_idx = int(np.searchsorted(_gsf_cum_ep[1:], _ep_idx, side="right"))
                _z_idx = min(_z_idx, len(_good_paths_gsf) - 1)
                _ds = _gsf_diverge[_z_idx]
                if _ds is None or (_ci - _si) >= _ds:
                    _kept_gsf.append(_pos)

            _n_total_gsf = len(dataset.sampler.indices)
            _n_kept_gsf = len(_kept_gsf)
            accelerator.print(
                f"good_suffix_filter: kept {_n_kept_gsf}/{_n_total_gsf} good samples "
                f"({100.0 * _n_kept_gsf / max(_n_total_gsf, 1):.1f}%)"
            )
            from torch.utils.data import SubsetRandomSampler as _SRS_gsf
            _dl_cfg_gsf = {k: v for k, v in cfg.dataloader.items() if k != "shuffle"}
            good_dataloader = DataLoader(dataset, sampler=_SRS_gsf(_kept_gsf), **_dl_cfg_gsf)

        bad_dataloader = None
        bad_paths = []
        if unlearning_enabled:
            good_paths = cfg.task.dataset.dataset_paths
            import ast
            from omegaconf import ListConfig
            if isinstance(good_paths, str):
                good_paths = ast.literal_eval(good_paths)
            elif isinstance(good_paths, ListConfig):
                good_paths = list(good_paths)

            bad_dataset_cfg = copy.deepcopy(cfg.task.dataset)
            if isinstance(good_paths, list):
                bad_paths = []
                for path in good_paths:
                    if "_reconstructed_success" not in path:
                        continue
                    bad_paths.append(path.replace("_reconstructed_success", "_original_failed"))
            else:
                bad_paths = good_paths.replace("_reconstructed_success", "_original_failed")

            bad_dataset_cfg.dataset_paths = bad_paths
            bad_dataset = hydra.utils.instantiate(bad_dataset_cfg)

            print(f"\n{'='*60}")
            print(f"UNLEARNING ENABLED  mode={unlearning_mode}  β/c={unlearning_strength}")
            print(f"  Good: {len(good_paths) if isinstance(good_paths, list) else 1} paths")
            print(f"  Bad:  {len(bad_paths) if isinstance(bad_paths, list) else 1} paths")
            print(f"{'='*60}\n")

            assert isinstance(bad_dataset, UmiDataset)

            if unlearning_mode == "suffix_only":
                # Only apply unlearning loss to steps AFTER the divergence point.
                # Filters bad_dataset.sampler.indices to keep only samples where
                # current_idx - episode_start >= diverge_step (from divergence_info.json).
                bp_list = bad_paths if isinstance(bad_paths, list) else [bad_paths]
                rb = bad_dataset.replay_buffer
                episode_ends_arr = np.array(rb.episode_ends[:]).astype(int)
                ep_starts_arr = np.concatenate([[0], episode_ends_arr[:-1]]).astype(int)

                # Load diverge_step per zarr (each bad zarr corresponds to one episode)
                suffix_diverge_steps = []
                for path in bp_list:
                    info_file = os.path.join(os.path.dirname(path), "divergence_info.json")
                    if os.path.exists(info_file):
                        with open(info_file) as _f:
                            ds = int(json.load(_f).get("diverge_step", 0))
                    else:
                        ds = 0
                    suffix_diverge_steps.append(ds)

                # Find which dataset positions correspond to suffix samples
                from torch.utils.data import SubsetRandomSampler
                suffix_positions = []
                for pos, (current_idx, start_idx, end_idx) in enumerate(bad_dataset.sampler.indices):
                    ep_idx = int(np.searchsorted(ep_starts_arr, start_idx, side="left"))
                    diverge_step = suffix_diverge_steps[ep_idx] if ep_idx < len(suffix_diverge_steps) else 0
                    if current_idx - start_idx >= diverge_step:
                        suffix_positions.append(pos)

                n_total = len(bad_dataset.sampler.indices)
                n_kept = len(suffix_positions)
                accelerator.print(
                    f"Suffix-only: kept {n_kept}/{n_total} bad samples "
                    f"({100.0 * n_kept / max(n_total, 1):.1f}%)"
                )
                dl_cfg = {k: v for k, v in cfg.dataloader.items() if k != "shuffle"}
                bad_dataloader = DataLoader(bad_dataset, sampler=SubsetRandomSampler(suffix_positions), **dl_cfg)

            elif unlearning_mode == "divergence_weighted":
                # Build a WeightedRandomSampler so high-divergence pairs are sampled more often.
                # Steps:
                #   1. For each bad zarr, load its divergence_weight from divergence_info.json
                #   2. Expand to per-episode weights using the merged replay_buffer episode order
                #      (zarrs are merged in order, so episode indices are contiguous per zarr)
                #   3. Expand to per-sample weights (one weight per valid sample index)
                from torch.utils.data import WeightedRandomSampler
                import zarr as _zarr

                bp_list = bad_paths if isinstance(bad_paths, list) else [bad_paths]
                loaded, missing = 0, 0

                # Per-zarr episode counts (in loading order) and divergence weights
                zarr_ep_counts = []
                zarr_dw = []
                for path in bp_list:
                    with _zarr.ZipStore(path, mode="r") as zs:
                        n_ep = int(_zarr.open(zs, mode="r")["meta"]["episode_ends"].shape[0])
                    zarr_ep_counts.append(n_ep)
                    info_file = os.path.join(os.path.dirname(path), "divergence_info.json")
                    if os.path.exists(info_file):
                        with open(info_file) as f:
                            dw = float(json.load(f).get("divergence_weight", 1.0))
                        loaded += 1
                    else:
                        dw = 1.0
                        missing += 1
                    zarr_dw.append(dw)

                # Map each sample index → episode index → zarr → divergence weight
                # bad_dataset.sampler.indices are the valid sample indices
                # get_episode_idxs() uses numba (not available) — replicate with searchsorted
                rb = bad_dataset.replay_buffer
                episode_ends = np.array(rb.episode_ends[:])  # (n_episodes,)
                # +1 so array covers indices 0..episode_ends[-1] inclusive
                # clip so boundary step maps to last episode (not OOB n_episodes)
                step_range = np.arange(int(episode_ends[-1]) + 1)
                ep_idxs = np.minimum(
                    np.searchsorted(episode_ends, step_range, side='right'),
                    len(episode_ends) - 1,
                )  # step→episode_idx, shape (n_steps+1,)
                # Build per-episode weight array using cumulative zarr episode counts
                ep_weights = np.ones(rb.n_episodes, dtype=np.float32)
                ep_start = 0
                for n_ep, dw in zip(zarr_ep_counts, zarr_dw):
                    ep_weights[ep_start:ep_start + n_ep] = dw
                    ep_start += n_ep

                # sampler.indices is list of (current_idx, start_idx, end_idx) tuples
                # current_idx (col 0) is the step index into the replay buffer
                sample_indices = np.array(bad_dataset.sampler.indices)[:, 0]
                sample_ep = ep_idxs[sample_indices]
                sample_weights_arr = ep_weights[sample_ep]
                sample_weights_t = torch.from_numpy(sample_weights_arr).float()

                sampler = WeightedRandomSampler(
                    weights=sample_weights_t,
                    num_samples=len(sample_weights_t),
                    replacement=True,
                )
                dl_cfg = {k: v for k, v in cfg.dataloader.items() if k != "shuffle"}
                bad_dataloader = DataLoader(bad_dataset, sampler=sampler, **dl_cfg)
                accelerator.print(
                    f"Divergence-weighted sampler: loaded={loaded} missing={missing} "
                    f"weight range=[{sample_weights_arr.min():.3f}, {sample_weights_arr.max():.3f}]"
                )
            else:
                bad_dataloader = DataLoader(bad_dataset, **cfg.dataloader)

            accelerator.print(f"Bad dataset: {len(bad_dataset)} samples, {len(bad_dataloader)} batches")

        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
        val_bad_dataloader = None
        if unlearning_enabled and bad_dataloader is not None:
            val_bad_dataset = bad_dataset.get_validation_dataset()
            val_bad_dataloader = DataLoader(val_bad_dataset, **cfg.val_dataloader)

        accelerator.print(f"Good dataset: {len(dataset)} samples, {len(good_dataloader)} batches")

        # Normalizer: preserve from checkpoint when finetuning
        if cfg.training.finetune_checkpoint_path is not None:
            accelerator.print("Finetuning: keeping normalizer from checkpoint")
        else:
            normalizer = dataset.get_normalizer()
            self.model.set_normalizer(normalizer)
            if cfg.training.use_ema:
                self.ema_model.set_normalizer(normalizer)

        # LR scheduler
        num_batches_per_epoch = len(good_dataloader)
        if unlearning_enabled and bad_dataloader is not None:
            num_batches_per_epoch = max(len(good_dataloader), len(bad_dataloader))
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler, optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(num_batches_per_epoch * cfg.training.num_epochs)
            // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1,
        )

        # Accelerator prepare
        ema: EMAModel = None
        if unlearning_enabled:
            if val_bad_dataloader is not None:
                (good_dataloader, bad_dataloader, val_dataloader, val_bad_dataloader,
                 self.model, self.optimizer, lr_scheduler) = accelerator.prepare(
                    good_dataloader, bad_dataloader, val_dataloader, val_bad_dataloader,
                    self.model, self.optimizer, lr_scheduler)
            else:
                (good_dataloader, bad_dataloader, val_dataloader,
                 self.model, self.optimizer, lr_scheduler) = accelerator.prepare(
                    good_dataloader, bad_dataloader, val_dataloader,
                    self.model, self.optimizer, lr_scheduler)
            bad_iter = iter(bad_dataloader)
        else:
            good_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler = accelerator.prepare(
                good_dataloader, val_dataloader, self.model, self.optimizer, lr_scheduler)

        if cfg.training.use_ema:
            # If we loaded a pretrained ema_model, use it as the EMA starting point
            unwrapped = accelerator.unwrap_model(self.model)
            if self.ema_model is not None:
                ema_init = copy.deepcopy(unwrapped)
                ema_init.load_state_dict(self.ema_model.state_dict())
            else:
                ema_init = copy.deepcopy(unwrapped)
            ema = EMAModel(model=ema_init, power=cfg.ema.power)
            self.ema_model = ema.averaged_model

        env_runner: BaseImageRunner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "checkpoints"), exist_ok=True)
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, "checkpoints"), **cfg.checkpoint.topk)
        json_logger = JsonLogger(os.path.join(self.output_dir, "logs.json.txt"))
        json_logger.start()

        device = accelerator.device

        for local_epoch_idx in range(cfg.training.num_epochs):
            step_log = dict()
            self.model.train()
            train_losses, train_good_losses, train_bad_losses, train_grad_norms = [], [], [], []

            with tqdm.tqdm(good_dataloader, desc=f"Training epoch {self.epoch}",
                           leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, good_batch in enumerate(tepoch):
                    good_batch = dict_apply(good_batch, lambda x: x.to(device, non_blocking=True))

                    if unlearning_enabled:
                        try:
                            bad_batch = next(bad_iter)
                        except StopIteration:
                            bad_iter = iter(bad_dataloader)
                            bad_batch = next(bad_iter)
                        bad_batch = dict_apply(bad_batch, lambda x: x.to(device, non_blocking=True))

                        good_loss = self._compute_loss_fn(good_batch)
                        bad_loss  = self._compute_loss_fn(bad_batch)

                        if unlearning_mode == "dpo":
                            # -log σ(β*(L_bad - L_good))
                            # When L_bad >> L_good gradient is already large → saturation prevents explosion
                            loss = -F.logsigmoid(
                                unlearning_strength * (bad_loss - good_loss)
                            ) / cfg.training.gradient_accumulate_every

                        elif unlearning_mode == "divergence_weighted":
                            # Sampling already weighted by divergence (WeightedRandomSampler).
                            # Use standard gradient_ascent formula — high-divergence pairs appear
                            # more often so they naturally receive more total gradient.
                            loss = (good_loss - unlearning_strength * bad_loss) / cfg.training.gradient_accumulate_every

                        else:
                            # gradient_ascent (original): L_good - c*L_bad
                            loss = (good_loss - unlearning_strength * bad_loss) / cfg.training.gradient_accumulate_every

                        train_good_losses.append(good_loss.item())
                        train_bad_losses.append(bad_loss.item())

                    else:
                        good_loss = self._compute_loss_fn(good_batch)
                        loss = good_loss / cfg.training.gradient_accumulate_every

                    accelerator.backward(loss)

                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        grad_norm = self._compute_model_gradient_norm()
                        train_grad_norms.append(grad_norm)
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()

                    if cfg.training.use_ema:
                        ema.step(accelerator.unwrap_model(self.model))

                    raw_loss_cpu = loss.item() * cfg.training.gradient_accumulate_every
                    train_losses.append(raw_loss_cpu)

                    postfix = {"loss": raw_loss_cpu}
                    if unlearning_enabled:
                        postfix["good_loss"] = good_loss.item()
                        postfix["bad_loss"] = bad_loss.item()
                    tepoch.set_postfix(postfix, refresh=False)

                    step_log = {
                        "train_loss": raw_loss_cpu, "global_step": self.global_step,
                        "epoch": self.epoch, "lr": lr_scheduler.get_last_lr()[0],
                    }
                    if unlearning_enabled:
                        step_log["train_good_loss"] = good_loss.item()
                        step_log["train_bad_loss"] = bad_loss.item()
                        step_log["train_loss_ratio"] = bad_loss.item() / (good_loss.item() + 1e-8)
                        step_log["unlearning_strength"] = unlearning_strength
                        step_log["unlearning_mode"] = unlearning_mode
                    if train_grad_norms:
                        step_log["train_grad_norm"] = train_grad_norms[-1]

                    is_last_batch = batch_idx == (len(good_dataloader) - 1)
                    if not is_last_batch:
                        accelerator.log(step_log, step=self.global_step)
                        json_logger.log(step_log)
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) and batch_idx >= (cfg.training.max_train_steps - 1):
                        break

            train_loss = np.mean(train_losses)
            step_log["train_loss"] = train_loss
            if unlearning_enabled and train_good_losses:
                step_log["train_good_loss_epoch"] = np.mean(train_good_losses)
                step_log["train_bad_loss_epoch"] = np.mean(train_bad_losses)
                step_log["train_loss_ratio_epoch"] = np.mean(train_bad_losses) / (np.mean(train_good_losses) + 1e-8)
            if train_grad_norms:
                step_log["train_grad_norm_epoch"] = np.mean(train_grad_norms)

            # Validation
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}",
                               leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        val_losses.append(self._compute_loss_fn(batch).item())
                        if (cfg.training.max_val_steps is not None) and batch_idx >= (cfg.training.max_val_steps - 1):
                            break
            val_loss = np.mean(val_losses)
            step_log["val_loss"] = val_loss

            if unlearning_enabled and val_bad_dataloader is not None:
                val_bad_losses = []
                with torch.no_grad():
                    with tqdm.tqdm(val_bad_dataloader, desc=f"Bad validation epoch {self.epoch}",
                                   leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                            val_bad_losses.append(self._compute_loss_fn(batch).item())
                            if (cfg.training.max_val_steps is not None) and batch_idx >= (cfg.training.max_val_steps - 1):
                                break
                val_bad_loss = np.mean(val_bad_losses)
                step_log["val_bad_loss"] = val_bad_loss
                step_log["val_loss_ratio"] = val_bad_loss / (val_loss + 1e-8)

            if (self.epoch % cfg.training.checkpoint_every) == 0:
                self.save_checkpoint(tag="checkpoint_epoch_%d" % self.epoch)
            if cfg.checkpoint.get("save_last_ckpt", True):
                self.save_checkpoint(tag="latest")

            if (self.epoch % cfg.training.rollout_every) == 0 and self.epoch > 0:
                runner_log = env_runner.run(self.model)
                step_log.update(runner_log)
                monitor_key = cfg.checkpoint.topk.monitor_key
                if monitor_key == "train_loss":
                    score = -train_loss
                elif monitor_key == "val_loss":
                    score = -val_loss
                elif monitor_key == "val_bad_loss":
                    score = step_log.get("val_bad_loss", 0.0)
                elif monitor_key == "val_loss_ratio":
                    score = step_log.get("val_loss_ratio", 0.0)
                elif monitor_key == "test_mean_score":
                    score = runner_log["test/mean_score"]
                else:
                    raise ValueError(f"Unknown monitor key: {monitor_key}")
                topk_ckpt_path = topk_manager.get_ckpt_path(score)
                if topk_ckpt_path is not None:
                    self.save_checkpoint(path=topk_ckpt_path)

            accelerator.log(step_log, step=self.global_step)
            json_logger.log(step_log)
            self.global_step += 1
            self.epoch += 1

        accelerator.end_training()


@hydra.main(
    version_base=None,
    config_path=".",
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainDiffusionDPO(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
