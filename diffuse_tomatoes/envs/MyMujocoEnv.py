import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
import os

class MyMujocoEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self):
        super().__init__()
        model_path = os.path.join(os.path.dirname(__file__), "..", "..", "scenes", "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        obs_dim = self.model.nq + self.model.nv
        act_dim = self.model.nu

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float64)
        self.action_space = spaces.Box(
            low=self.model.actuator_ctrlrange[:, 0],
            high=self.model.actuator_ctrlrange[:, 1],
            shape=(act_dim,),
            dtype=np.float64,
        )
        self.render_mode = "human"
        self.camera_name = None
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview_cam")

        from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

        default_camera_config = None
        max_geom = 1000
        visual_options = {}
        self.width = 1700
        self.height = 1000
        
        self.mujoco_renderer = MujocoRenderer(
            self.model,
            self.data,
            default_camera_config,
            self.width,
            self.height,
            max_geom,
            self.camera_id,
            self.camera_name,
            visual_options,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        if "initial_qpos" in options:
            self.data.qpos[:] = options["initial_qpos"]
            mujoco.mj_forward(self.model, self.data)  # Ensure consistency after manually setting qpos
        else:
            mujoco.mj_resetData(self.model, self.data)

        obs = self._get_obs()
        info = {}
        return obs, info


    def step(self, action):
        #self.data.ctrl[:] = action
        self.data.ctrl[:] = self.compute_torque(action)
        mujoco.mj_step(self.model, self.data)
        obs = self._get_obs()
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info
    
    def compute_torque(self, desired_joint_angles):
        joint_angles = self.data.qpos[:self.model.nu]
        torques = (desired_joint_angles - joint_angles) * 30000  # Proportional control
        print("torques:", round(torques[0], 3))
        torques[1:7] = np.zeros(6)  # Set torques for the first 6 joints to zero
        return torques

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel])

    # def render(self, mode="human"):
    #     if not hasattr(self, "_viewer") or self._viewer is None:
    #         self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

    #         # Set custom camera after launch
    #         cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview_cam")
    #         self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    #         self._viewer.cam.fixedcamid = cam_id
    #     else:
    #         self._viewer.sync()
    def render(self):
        """
        Render a frame from the MuJoCo simulation as specified by the render_mode.
        """
        return self.mujoco_renderer.render(self.render_mode)

    def close(self):
        pass
