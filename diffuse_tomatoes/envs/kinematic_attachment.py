import mujoco
import numpy as np

def _mat(data, arr, idx):
    # MuJoCo stores 3x3 mats flat; reshape view (no copy)
    return arr[idx].reshape(3, 3)

def _quat_mul(a, b):
    # wxyz * wxyz using MuJoCo util (in-place API), return new np.array
    out = np.empty(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, a, b)
    return out


class KinematicAttachment:
    """Manages attachment using mocap body (attached) and free body (detached)."""
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 branch_body_name: str, weld_site_name: str):
        self.m, self.d = model, data

        # Free body (with joint) - used when detached
        self.free_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, branch_body_name)
        # Mocap body - used when attached
        self.mocap_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{branch_body_name}_mocap")
        self.sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, weld_site_name)

        assert self.free_bid != -1 and self.mocap_bid != -1 and self.sid != -1, \
            f"Bad body/site names: {branch_body_name}, {branch_body_name}_mocap, {weld_site_name}"

        # Get mocap ID for the mocap body
        self.mocap_id = model.body_mocapid[self.mocap_bid]
        assert self.mocap_id != -1, f"Body {branch_body_name}_mocap must be a mocap body"

        # Get joint info for free body
        jadr = model.body_jntadr[self.free_bid]
        assert model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE, "Free body must have a free joint"
        self.qadr = model.jnt_qposadr[jadr]
        self.vadr = model.jnt_dofadr[jadr]

        # Find geoms for both bodies
        self.mocap_geom_ids = []
        self.free_geom_ids = []
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] == self.mocap_bid:
                self.mocap_geom_ids.append(gid)
            elif model.geom_bodyid[gid] == self.free_bid:
                self.free_geom_ids.append(gid)

        # Target pose from site frame to body frame at attach time
        self.target_pos = np.zeros(3)
        self.target_quat = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz
        self.attached = False

    def attach_now(self, force=False):
        """Switch from free body to mocap body for kinematic control.

        Args:
            force: If True, re-attach even if already attached (useful for resets)
        """
        if self.attached and not force:
            return

        mujoco.mj_forward(self.m, self.d)  # ensure xform up to date

        # Get current free body pose to transfer to mocap
        p_free = self.d.xpos[self.free_bid].copy()
        q_free = self.d.xquat[self.free_bid].copy()

        # Site world pose (pos + mat -> quat)
        p_s = self.d.site_xpos[self.sid].copy()
        R_s = _mat(self.d, self.d.site_xmat, self.sid).copy()
        q_s = np.empty(4); mujoco.mju_mat2Quat(q_s, R_s.flatten())

        # Δ orientation (site->body): dq = q_s^{-1} * q_b
        q_s_conj = q_s.copy(); q_s_conj[1:] *= -1
        dq = _quat_mul(q_s_conj, q_free)

        # Δ position expressed in site frame: dp = R_s^T (p_b - p_s)
        dp = R_s.T @ (p_free - p_s)

        # Store relative transform
        self.target_pos = dp
        self.target_quat = dq

        # Disable free body geoms (visual and collision)
        for gid in self.free_geom_ids:
            self.m.geom_rgba[gid, 3] = 0.0  # make transparent
            self.m.geom_contype[gid] = 0  # disable collision
            self.m.geom_conaffinity[gid] = 0  # disable collision
        # Enable mocap body geoms (visual and collision)
        for gid in self.mocap_geom_ids:
            self.m.geom_rgba[gid, 3] = 1.0  # make opaque
            self.m.geom_contype[gid] = 4  # enable collision (branch contype)
            self.m.geom_conaffinity[gid] = 7  # enable collision (branch conaffinity)

        self.attached = True

        # Current site world pose (target)
        p_s = self.d.site_xpos[self.sid]
        R_s = _mat(self.d, self.d.site_xmat, self.sid)
        q_s = np.empty(4); mujoco.mju_mat2Quat(q_s, R_s.flatten())

        # Target world pose: X_target = X_site ∘ Δ
        p_target = p_s + R_s @ self.target_pos
        q_target = _quat_mul(q_s, self.target_quat)

        # Set mocap position and orientation using mocap_id (not body_id)
        self.d.mocap_pos[self.mocap_id] = p_target
        self.d.mocap_quat[self.mocap_id] = q_target

    def detach_now(self):
        """Switch from mocap body to free body for dynamic control."""
        if not self.attached:
            return

        mujoco.mj_forward(self.m, self.d)  # ensure xform up to date

        # Copy mocap pose to free body
        p_mocap = self.d.xpos[self.mocap_bid].copy()
        q_mocap = self.d.xquat[self.mocap_bid].copy()

        # Set free body qpos
        self.d.qpos[self.qadr:self.qadr+3] = p_mocap
        self.d.qpos[self.qadr+3:self.qadr+7] = q_mocap

        # Zero velocity
        self.d.qvel[self.vadr:self.vadr+6] = 0.0

        # Disable mocap body geoms (visual and collision)
        for gid in self.mocap_geom_ids:
            self.m.geom_rgba[gid, 3] = 0.0  # make transparent
            self.m.geom_contype[gid] = 0  # disable collision
            self.m.geom_conaffinity[gid] = 0  # disable collision
        # Enable free body geoms (visual and collision)
        for gid in self.free_geom_ids:
            self.m.geom_rgba[gid, 3] = 1.0  # make opaque
            self.m.geom_contype[gid] = 4  # enable collision (branch contype)
            self.m.geom_conaffinity[gid] = 7  # enable collision (branch conaffinity)

        self.attached = False
