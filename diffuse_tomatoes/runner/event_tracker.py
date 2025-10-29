"""Tracks events relevant for benchmarking a policy."""

import mujoco
import numpy as np

from diffuse_tomatoes.envs.kinematic_attachment import KinematicAttachment


# --- Internal helper functions ---


def _get_robot_qvel_sum(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return the sum of absolute joint velocities for the robot joints."""
    qvel_sum = 0.0
    for id in [0, 1, 2, 3, 4, 5, 6]:
        qvel_sum += abs(data.qvel[id])
    return qvel_sum


def _gripper_open(model: mujoco.MjModel, data: mujoco.MjData, gripper_joint_name: str) -> bool:
    """Return True if the gripper is considered open."""
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gripper_joint_name)
    return data.qpos[gripper_id] > 0.03


def _have_contact(model: mujoco.MjModel, data: mujoco.MjData, geom_id_1: str, geom_id_2: str) -> bool:
    """Return True if there is a contact between the two given geoms."""
    for i in range(data.ncon):
        contact = data.contact[i]
        contact_names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
        if geom_id_1 in contact_names and geom_id_2 in contact_names:
            return True
    return False


def _peduncle_still_attached(attachment: KinematicAttachment) -> bool:
    """Return True if the peduncle is still kinematically attached to the gripper."""
    return attachment.attached


# --- Benchmark tracker class ---
class BenchmarkTracker:
    """Tracks benchmark events within an episode."""

    def __init__(
        self,
        env,
        target_branch_geom_name: str = "branch1_geom",
        target_branch_geom_name_lower: str = "branch1_geom_lower",
        target_branch: str = "branch1",
        other_branches: list[str] = ["branch2", "branch3", "branch4", "branch5", "branch6"],
        box_bottom_plate_geom_name: str = "box_bottom_plate",
        table_plate_geom_name: str = "table_plate",
        results: list = None,
        state: dict | None = None,
        run_benchmark: bool = False,
    ):
        """Initialize the BenchmarkTracker.

        Args:
            env: The environment instance.
            target_branch_geom_name: The geom name of the target branch's peduncle.
            target_branch_geom_name_lower: The geom name of the lower part of the target branch's peduncle.
            target_branch: The name of the target branch.
            other_branches: A list of names of the other branches.
            box_bottom_plate_geom_name: The geom name of the box bottom plate.
            table_plate_geom_name: The geom name of the table plate.
            results: A list to store benchmark results.
            state: The internal state of the tracker.
            run_benchmark: Whether to run the benchmark tracking.
        """
        self._env = env

        # Unwrap the environment to get to the base environment (handles RecordVideo wrapper)
        base_env = env
        while hasattr(base_env, "env"):
            base_env = base_env.env

        self._model: mujoco.MjModel = base_env.model
        self._data: mujoco.MjData = base_env.data

        self._results = results if results is not None else []
        self._run_benchmark = run_benchmark

        self._target_branch_geom_name = target_branch_geom_name
        self._target_branch_geom_name_lower = target_branch_geom_name_lower
        self._target_branch = target_branch
        self._other_branches = other_branches
        self._box_bottom_plate_geom_name = box_bottom_plate_geom_name
        self._table_plate_geom_name = table_plate_geom_name
        self._base_env = base_env
        self._kinematic_attachments = base_env.get_all_attachments()

        self._state = state if state is not None else self._default_state()

        if self._run_benchmark:
            print("Running benchmark episodes...")

    def _default_state(self) -> dict:
        """Return the default internal state."""
        return {
            "start_movement": False,
            "gripper_closed": False,
            "contact_target_peduncle": False,
            "contact_other_peduncle": False,
            "peduncle_dropped": False,
            "peduncle_in_crate": False,
        }

    def reset_state(self) -> None:
        """Reset the internal state of the tracker."""
        self._state = self._default_state()

    def update(self) -> None:
        """Update the tracker state based on the current simulation step."""
        if not self._run_benchmark:
            return

        model = self._model
        data = self._data

        # 1. Check if movement has started.
        if not self._state["start_movement"]:
            if _get_robot_qvel_sum(model, data) > 1:
                self._state["start_movement"] = True
                print("Movement started.")

        # 2. Check if the gripper is closed.
        if self._state["start_movement"] and not self._state["gripper_closed"]:
            if not _gripper_open(model, data, self._base_env._gripper_joint_name):
                self._state["gripper_closed"] = True
                print("Gripper closed.")

        # 3. Check contact with target or other peduncle.
        if self._state["gripper_closed"]:
            if not self._state["contact_target_peduncle"]:
                if not _peduncle_still_attached(self._kinematic_attachments[self._target_branch]):
                    self._state["contact_target_peduncle"] = True
                    print("Grasped target peduncle.")
            if not self._state["contact_other_peduncle"]:
                for other_branch in self._other_branches:
                    if not _peduncle_still_attached(self._kinematic_attachments[other_branch]):
                        self._state["contact_other_peduncle"] = True
                        print(f"Grasped other peduncle: {other_branch}.")
                        break

        # 4. Check if target peduncle is dropped or put in crate.
        if (
            self._state["contact_target_peduncle"]
            and _gripper_open(model, data, self._base_env._gripper_joint_name)
            and not self._state["peduncle_dropped"]
            and not self._state["peduncle_in_crate"]
        ):
            if _have_contact(model, data, self._target_branch_geom_name, self._table_plate_geom_name) or _have_contact(
                model, data, self._target_branch_geom_name_lower, self._table_plate_geom_name
            ):
                self._state["peduncle_dropped"] = True
                print("Peduncle dropped on table.")
            if _have_contact(
                model, data, self._target_branch_geom_name, self._box_bottom_plate_geom_name
            ) or _have_contact(model, data, self._target_branch_geom_name_lower, self._box_bottom_plate_geom_name):
                self._state["peduncle_in_crate"] = True
                print("Peduncle put in crate.")

    def finalize_benchmark(self) -> None:
        """Save the state and reset for the next episode."""
        if self._run_benchmark:
            self._results.append(self._state.copy())
            self.reset_state()

    def get_results(self) -> list[dict]:
        """Return a copy of the benchmark results."""
        return self._results.copy()
