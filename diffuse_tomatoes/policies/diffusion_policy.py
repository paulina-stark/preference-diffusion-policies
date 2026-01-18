"""Run a diffusion policy in inference mode."""

import pathlib
from collections import deque
from importlib import import_module

import dill
import numpy as np
import torch
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.real_world.real_inference_util import get_real_obs_dict
from diffusion_policy.workspace.base_workspace import BaseWorkspace

from diffuse_tomatoes.policies.interpolator import LinearInterpolator
from diffuse_tomatoes.policies.trajectory_stitcher import TrajectoryStitcher


class DiffusionPolicy(torch.nn.Module):
    """A Diffusion Policy Module."""

    def __init__(
        self,
        checkpoint: str,
        num_steps_to_roll_out: int,
        output_dir: str = "output",
        stitching_offset: int = 6,
        default_gripper_value: float = 0.05,
        force_raw_model: bool = False,
    ):
        """Initialize the DiffusionPolicy with a checkpoint and output directory.

        Args:
            checkpoint: Path to the checkpoint file.
            num_steps_to_roll_out: The number of steps to roll out from the last prediction.
            output_dir: Directory where output will be saved.
            stitching_offset: The offset for stitching actions in the trajectory.
        """
        super().__init__()

        self._default_gripper_value = default_gripper_value

        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

        # load checkpoint
        payload = torch.load(open(checkpoint, "rb"), pickle_module=dill)
        cfg = payload["cfg"]
        policy_module, policy_class = cfg._target_.rsplit(".", 1)
        # Fix for old checkpoints that used the wrong module name
        if policy_module == "diffusion_policy.workspace.train_diffusion_with_unlearning":
            policy_module = "diffusion_policy.workspace.train_diffusion_with_unlearning_workspace"
        cls = getattr(import_module(policy_module), policy_class)
        workspace = cls(cfg, output_dir=output_dir)
        workspace: BaseWorkspace
        # Strip 'module.' prefix from state dicts saved by DDP-wrapped training
        for key in payload.get("state_dicts", {}):
            sd = payload["state_dicts"][key]
            if any(k.startswith("module.") for k in sd):
                payload["state_dicts"][key] = {
                    k[len("module."):] if k.startswith("module.") else k: v
                    for k, v in sd.items()
                }
        workspace.load_payload(payload, exclude_keys=["optimizer"], include_keys=None)

        # get policy from workspace
        self._policy = workspace.model
        if cfg.training.use_ema and not force_raw_model:
            self._policy = workspace.ema_model

        self._policy.eval()

        self._shape_meta = cfg.task.shape_meta
        self._obs_horizon = cfg.task.low_dim_obs_horizon
        assert self._obs_horizon == cfg.task.img_obs_horizon

        self._down_sample_steps = cfg.task.obs_down_sample_steps

        self._buffer_size = (self._obs_horizon - 1) * self._down_sample_steps + 1
        self._observation_buffer = deque(maxlen=self._buffer_size)
        # For obs_horizon=2, down_sample=3, buffer_size=4: indices are [0, 3]
        # deque[0] is oldest, deque[3] is newest (most recent)
        self._obs_indices = list(range(0, self._buffer_size, self._down_sample_steps))

        self._trajectory_stitcher = TrajectoryStitcher(stitching_offset=stitching_offset)

        self._device = None
        self._last_action = None
        self._interpolator = None

        self._num_steps_to_roll_out = num_steps_to_roll_out
        self._num_steps_rolled_out = 0
        self._cold_start = True

        self._obs_keys = None

        self._action_pose_representation = cfg.task.dataset.pose_repr.action_pose_repr

    def _initialize_action_buffer(self, action_dim: int):
        """Initialize action buffer on the correct device."""
        if self._last_action is None:
            self._last_action = torch.zeros(
                (self._policy.action_horizon, action_dim), dtype=torch.float32, device=self._device
            )
            self._last_action[..., -1] = self._default_gripper_value

    def to(self, device: torch.device) -> "DiffusionPolicy":
        """Moves the policy to the specified device.

        Args:
            device: The device to move the policy to.

        Returns:
            The policy instance moved to the specified device.
        """
        super().to(device)
        self._device = device
        if self._last_action is not None:
            self._last_action = self._last_action.to(device)
        return self

    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        if self._obs_keys is None:
            self._obs_keys = list(observations.keys())

        self._observation_buffer.append({k: v[np.newaxis, ...].copy() for k, v in observations.items()})

        if self._last_action is None:
            self._initialize_action_buffer(action_dim=self._policy.action_dim)

        if len(self._observation_buffer) < self._buffer_size:
            # Not enough observations to make a prediction
            action = observations["state.robot0_joints_pos"].copy()
            return action

        if self._num_steps_rolled_out >= 1 and (self._num_steps_rolled_out // self._down_sample_steps < self._num_steps_to_roll_out):
            # If we have not rolled out enough steps, use the last action
            action = self._interpolator.interpolate(self._num_steps_rolled_out)
            self._num_steps_rolled_out += 1
            return action.cpu().numpy()

        obs_dict = {
            k: np.concatenate([
                self._observation_buffer[i][k] 
                for i in self._obs_indices
            ], axis=0)
            for k in self._obs_keys
        }

        obs_dict = {
            "robot0_joints_pos": obs_dict["state.robot0_joints_pos"],
            "camera0_rgb": obs_dict["camera0_rgb"],
            "camera1_rgb": obs_dict["camera1_rgb"],
        }
        obs_dict_mapped = get_real_obs_dict(obs_dict, self._shape_meta)
        obs_dict_mapped = dict_apply(
            obs_dict_mapped, lambda x: torch.from_numpy(x[np.newaxis, ...]).to(device=self._device, dtype=torch.float32)
        )

        with torch.no_grad():
            result = self._policy.predict_action(obs_dict_mapped)
            action = result["action"][0]

            robot_pos = torch.from_numpy(observations["state.robot0_joints_pos"]).to(
                device=self._device, dtype=torch.float32
            )

            if self._action_pose_representation == "relative":
                # action is relative, add current robot position to get absolute positions
                action = action + robot_pos.unsqueeze(0)
            elif self._action_pose_representation == "relative_head":
                # action is relative for first 6 joints, absolute for gripper
                # Add current robot position to first 6 joints for all timesteps
                action[:, :-1] = action[:, :-1] + robot_pos[:-1].unsqueeze(0)

            if self._cold_start:
                self._last_action = action
                self._cold_start = False
            else:
                self._last_action = self._trajectory_stitcher.stitch(
                    self._last_action, action, self._num_steps_rolled_out // self._down_sample_steps
                )

        self._interpolator = LinearInterpolator(self._last_action, self._down_sample_steps)

        self._num_steps_rolled_out = 1
        return self._interpolator.interpolate(0).cpu().numpy()

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        self._policy.reset()
        self._observation_buffer.clear()
        self._num_steps_rolled_out = 0
        self._cold_start = True
        self._interpolator = None

        if self._last_action is not None:
            self._last_action.zero_()
            self._last_action[..., -1] = self._default_gripper_value
