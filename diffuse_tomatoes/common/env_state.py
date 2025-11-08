"""Lightweight class for storing complete environment state for consistent resets."""

from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np


@dataclass
class EnvState:
    """Complete environment state for deterministic resets.

    This class captures all the necessary state to reset a MuJoCo environment
    to an exact previous state, including physics state, attachment states,
    and visual appearance properties (useful after domain randomization).
    """

    # Physics state
    qpos: np.ndarray
    qvel: np.ndarray
    time: float

    # Attachment states and transforms
    attachments: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Format: {branch_name: {"attached": bool, "target_pos": np.ndarray, "target_quat": np.ndarray}}

    # Visual appearance (model state)
    body_pos: np.ndarray | None = None
    body_quat: np.ndarray | None = None
    geom_rgba: np.ndarray | None = None
    mat_rgba: np.ndarray | None = None
    mat_texrepeat: np.ndarray | None = None
    geom_matid: np.ndarray | None = None
    light_pos: np.ndarray | None = None
    light_diffuse: np.ndarray | None = None

    # Mocap state (for attached branches)
    mocap_pos: np.ndarray | None = None
    mocap_quat: np.ndarray | None = None

    @classmethod
    def from_env(cls, env, include_visual: bool = True) -> "EnvState":
        """Capture the current state from a MuJoCo environment.

        Args:
            env: The MuJoCo environment to capture state from
            include_visual: Whether to capture visual appearance properties
                           (needed if domain randomization is used)

        Returns:
            EnvState object containing the complete environment state
        """
        # Capture physics state
        qpos = env.data.qpos.copy()
        qvel = env.data.qvel.copy()
        time = float(env.data.time)

        # Capture attachment states and transforms
        attachments = {}
        all_attachments = env.get_all_attachments()
        for name, att in all_attachments.items():
            attachments[name] = {
                "attached": att.attached,
                "target_pos": att.target_pos.copy() if att.attached else None,
                "target_quat": att.target_quat.copy() if att.attached else None,
            }

        # Capture visual appearance if requested
        visual_state = {}
        if include_visual:
            visual_state = {
                "body_pos": env.model.body_pos.copy(),
                "body_quat": env.model.body_quat.copy(),
                "geom_rgba": env.model.geom_rgba.copy(),
                "mat_rgba": env.model.mat_rgba.copy(),
                "mat_texrepeat": env.model.mat_texrepeat.copy(),
                "geom_matid": env.model.geom_matid.copy(),
                "light_pos": env.model.light_pos.copy(),
                "light_diffuse": env.model.light_diffuse.copy(),
                "mocap_pos": env.data.mocap_pos.copy(),
                "mocap_quat": env.data.mocap_quat.copy(),
            }

        return cls(
            qpos=qpos,
            qvel=qvel,
            time=time,
            attachments=attachments,
            **visual_state,
        )

    def restore_to_env(self, env) -> None:
        """Restore this state to a MuJoCo environment.

        Args:
            env: The MuJoCo environment to restore state to
        """
        # Restore physics state
        env.data.qpos[:] = self.qpos
        env.data.qvel[:] = self.qvel
        env.data.time = self.time

        # Restore visual appearance if it was captured
        if self.body_pos is not None:
            env.model.body_pos[:] = self.body_pos
        if self.body_quat is not None:
            env.model.body_quat[:] = self.body_quat
        if self.geom_rgba is not None:
            env.model.geom_rgba[:] = self.geom_rgba
        if self.mat_rgba is not None:
            env.model.mat_rgba[:] = self.mat_rgba
        if self.mat_texrepeat is not None:
            env.model.mat_texrepeat[:] = self.mat_texrepeat
        if self.geom_matid is not None:
            env.model.geom_matid[:] = self.geom_matid
        if self.light_pos is not None:
            env.model.light_pos[:] = self.light_pos
        if self.light_diffuse is not None:
            env.model.light_diffuse[:] = self.light_diffuse
        if self.mocap_pos is not None:
            env.data.mocap_pos[:] = self.mocap_pos
        if self.mocap_quat is not None:
            env.data.mocap_quat[:] = self.mocap_quat

        # Forward the physics to update dependent quantities
        mujoco.mj_forward(env.model, env.data)

        # Restore attachment states
        self._restore_attachments(env)

    def _restore_attachments(self, env) -> None:
        """Restore attachment states to the environment.

        Args:
            env: The MuJoCo environment to restore attachments to
        """
        all_attachments = env.get_all_attachments()

        for branch_name, attachment_obj in all_attachments.items():
            if branch_name not in self.attachments:
                continue

            attachment_info = self.attachments[branch_name]
            should_be_attached = attachment_info["attached"]

            if should_be_attached and not attachment_obj.attached:
                # Attach and restore attachment transform
                attachment_obj.attached = True
                if attachment_info["target_pos"] is not None:
                    attachment_obj.target_pos[:] = attachment_info["target_pos"]
                    attachment_obj.target_quat[:] = attachment_info["target_quat"]

                # Disable free body geoms
                for gid in attachment_obj.free_geom_ids:
                    env.model.geom_rgba[gid, 3] = 0.0
                    env.model.geom_contype[gid] = 0
                    env.model.geom_conaffinity[gid] = 0

                # Enable mocap body geoms
                for gid in attachment_obj.mocap_geom_ids:
                    env.model.geom_rgba[gid, 3] = 1.0
                    env.model.geom_contype[gid] = 4
                    env.model.geom_conaffinity[gid] = 7

            elif not should_be_attached and attachment_obj.attached:
                attachment_obj.detach_now()

    def to_dict(self) -> dict[str, Any]:
        """Convert state to a dictionary for serialization.

        Returns:
            Dictionary containing all state data
        """
        data = {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "time": np.array([self.time]),
        }

        # Add attachment data
        for branch_name, attachment_info in self.attachments.items():
            data[f"attachment_{branch_name}"] = np.array([attachment_info["attached"]])
            if attachment_info["target_pos"] is not None:
                data[f"attachment_{branch_name}_target_pos"] = attachment_info["target_pos"]
                data[f"attachment_{branch_name}_target_quat"] = attachment_info["target_quat"]

        # Add visual appearance data if present
        if self.body_pos is not None:
            data["body_pos"] = self.body_pos
        if self.body_quat is not None:
            data["body_quat"] = self.body_quat
        if self.geom_rgba is not None:
            data["geom_rgba"] = self.geom_rgba
        if self.mat_rgba is not None:
            data["mat_rgba"] = self.mat_rgba
        if self.mat_texrepeat is not None:
            data["mat_texrepeat"] = self.mat_texrepeat
        if self.geom_matid is not None:
            data["geom_matid"] = self.geom_matid
        if self.light_pos is not None:
            data["light_pos"] = self.light_pos
        if self.light_diffuse is not None:
            data["light_diffuse"] = self.light_diffuse
        if self.mocap_pos is not None:
            data["mocap_pos"] = self.mocap_pos
        if self.mocap_quat is not None:
            data["mocap_quat"] = self.mocap_quat

        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], branch_names: list[str] | None = None) -> "EnvState":
        """Create state from a dictionary (e.g., loaded from zarr).

        Args:
            data: Dictionary containing state data
            branch_names: List of branch names to load attachments for.
                         If None, will try common branch names.

        Returns:
            EnvState object reconstructed from the dictionary
        """
        # Extract physics state
        qpos = data["qpos"]
        qvel = data["qvel"]
        time = float(data["time"][0])

        # Extract attachment states
        if branch_names is None:
            branch_names = [f"branch{i}" for i in range(1, 7)]

        attachments = {}
        for branch_name in branch_names:
            key = f"attachment_{branch_name}"
            if key in data:
                is_attached = bool(data[key][0])
                target_pos = None
                target_quat = None

                pos_key = f"attachment_{branch_name}_target_pos"
                quat_key = f"attachment_{branch_name}_target_quat"
                if pos_key in data and quat_key in data:
                    target_pos = data[pos_key]
                    target_quat = data[quat_key]

                attachments[branch_name] = {
                    "attached": is_attached,
                    "target_pos": target_pos,
                    "target_quat": target_quat,
                }

        # Extract visual appearance data if present
        visual_state = {}
        visual_keys = [
            "body_pos",
            "body_quat",
            "geom_rgba",
            "mat_rgba",
            "mat_texrepeat",
            "geom_matid",
            "light_pos",
            "light_diffuse",
            "mocap_pos",
            "mocap_quat",
        ]
        for key in visual_keys:
            if key in data:
                visual_state[key] = data[key]

        return cls(
            qpos=qpos,
            qvel=qvel,
            time=time,
            attachments=attachments,
            **visual_state,
        )
