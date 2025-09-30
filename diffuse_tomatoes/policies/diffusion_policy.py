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

from diffuse_tomatoes.policies.trajectory_stitcher import TrajectoryStitcher
from diffuse_tomatoes.policies.interpolator import LinearInterpolator

class DiffusionPolicy(torch.nn.Module):
    """A Diffusion Policy Module."""

    def __init__(self, checkpoint: str, num_steps_to_roll_out: int, output_dir: str = 'output', stitching_offset: int = 6):
        """Initialize the DiffusionPolicy with a checkpoint and output directory.

        Args:
            checkpoint: Path to the checkpoint file.
            num_steps_to_roll_out: The number of steps to roll out from the last prediction.
            output_dir: Directory where output will be saved.
            stitching_offset: The offset for stitching actions in the trajectory.
        """
        super().__init__()

        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

        # load checkpoint
        payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
        cfg = payload['cfg']
        policy_module, policy_class = cfg._target_.rsplit('.', 1)
        cls = getattr(import_module(policy_module), policy_class)
        workspace = cls(cfg, output_dir=output_dir)
        workspace: BaseWorkspace
        workspace.load_payload(payload, exclude_keys=["optimizer"], include_keys=None)

        # get policy from workspace
        self._policy = workspace.model
        if cfg.training.use_ema:
            self._policy = workspace.ema_model

        self._policy.eval()

        self._shape_meta = cfg.task.shape_meta

        self._obs_horizon = cfg.task.low_dim_obs_horizon
        assert self._obs_horizon == cfg.task.img_obs_horizon

        self._down_sample_steps = cfg.task.obs_down_sample_steps

        self._observation_buffer = deque(maxlen=(self._obs_horizon - 1) * self._down_sample_steps + 1)

        self._trajectory_stitcher = TrajectoryStitcher(stitching_offset=stitching_offset)
        self._last_action = torch.zeros((cfg.task.action_horizon, self._policy.action_dim), dtype=torch.float32)
        self._last_action[..., -1] = 0.05
        self._num_steps_to_roll_out = num_steps_to_roll_out
        self._num_steps_rolled_out = 0

        self._action_pose_representation = cfg.task.dataset.pose_repr.action_pose_repr

    def to(self, device: torch.device) -> 'DiffusionPolicy':
        """Moves the policy to the specified device.

        Args:
            device: The device to move the policy to.

        Returns:
            The policy instance moved to the specified device.
        """
        super().to(device)
        self._last_action = self._last_action.to(device)
        return self

    def forward(self, observations: dict[str, np.ndarray]) -> np.ndarray:
        """Returns the action to take given the current observations.

        Args:
            observations: A dictionary containing the current observations.

        Returns:
            The action to take, typically a numpy array representing the action space.
        """
        self._observation_buffer.append({k: v[np.newaxis, ...].copy() for k, v in observations.items()})
        if len(self._observation_buffer) < (self._obs_horizon - 1) * self._down_sample_steps + 1:
            # Not enough observations to make a prediction
            action = np.zeros(self._policy.action_dim, dtype=np.float32)
            action[..., -1] = 0.05
            return action

        if self._num_steps_rolled_out // self._down_sample_steps < self._num_steps_to_roll_out:
            # If we have not rolled out enough steps, use the last action
            action = LinearInterpolator(self._last_action, self._down_sample_steps).interpolate(self._num_steps_rolled_out)
            self._num_steps_rolled_out += 1
            return action.detach().cpu().numpy()

        obs_dict = {
                k: np.concatenate([self._observation_buffer[i][k] for i in reversed(range(len(self._observation_buffer)-1, -1, -self._down_sample_steps))], axis=0)
            for k in observations.keys()
        }
        obs_dict = {
                "robot0_joints_pos": obs_dict["state.robot0_joints_pos"],
                "camera0_rgb": obs_dict["camera0_rgb"],
                "camera1_rgb": obs_dict["camera1_rgb"],
                }
        obs_dict = get_real_obs_dict(obs_dict, self._shape_meta)
        obs_dict = dict_apply(
            obs_dict, lambda x: torch.tensor(x[np.newaxis, ...], device=next(self.parameters()).device, dtype=torch.float32)
        )
        with torch.no_grad():
            result = self._policy.predict_action(obs_dict)
            action = result["action"].detach().cpu()[0]

            if self._action_pose_representation == "relative":
                action += observations["state.robot0_joints_pos"]
            elif self._action_pose_representation == "relative_head":
                action[..., :-1] += observations["state.robot0_joints_pos"][:-1]
            # Store the action for the next step
            self._last_action = self._trajectory_stitcher.stitch(self._last_action, result['action'][0], self._num_steps_rolled_out // self._down_sample_steps)

        self._num_steps_rolled_out = 1
        return self._last_action[0].detach().cpu().numpy()

    def reset(self) -> None:
        """Resets the policy state, if applicable."""
        # No state to reset in this random policy
        self._policy.reset()
        self._observation_buffer.clear()
        self._num_steps_rolled_out = 0
        self._last_action = torch.zeros_like(self._last_action, device=self._last_action.device, dtype=torch.float32)
        self._last_action[..., -1] = 0.05
