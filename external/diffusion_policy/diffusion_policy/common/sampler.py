from typing import Optional
import numpy as np
import random
import scipy.interpolate as si
import scipy.spatial.transform as st
from diffusion_policy.common.replay_buffer import ReplayBuffer

def get_val_mask(n_episodes, val_ratio, seed=0):
    val_mask = np.zeros(n_episodes, dtype=bool)
    if val_ratio <= 0:
        return val_mask

    # have at least 1 episode for validation, and at least 1 episode for train
    n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes-1)
    rng = np.random.default_rng(seed=seed)
    val_idxs = rng.choice(n_episodes, size=n_val, replace=False)
    val_mask[val_idxs] = True
    return val_mask


class SequenceSampler:
    def __init__(self,
        shape_meta: dict,
        replay_buffer: ReplayBuffer,
        rgb_keys: list,
        lowdim_keys: list,
        action_keys: list,
        obs_key_horizon: dict,
        obs_key_latency_steps: dict,
        obs_key_down_sample_steps: dict,
        action_key_horizon: dict,
        action_key_latency_steps: dict,
        action_key_down_sample_steps: dict,
        episode_mask: Optional[np.ndarray]=None,
        action_padding: bool=False,
        max_duration: Optional[float]=None
    ):
        episode_ends = replay_buffer.episode_ends[:]

        action_horizon = list(action_key_horizon.values())[0]
        for horizon in action_key_horizon.values():
            if action_horizon != horizon:
                raise ValueError('All action horizons have to be equal.')

        action_down_sample_steps = list(action_key_down_sample_steps.values())[0]
        for down_sample_steps in action_key_down_sample_steps.values():
            if action_down_sample_steps != down_sample_steps:
                raise ValueError('All action down sample steps have to be equal.')

        # create indices, including (current_idx, start_idx, end_idx)
        indices = list()
        for i in range(len(episode_ends)):
            before_first_grasp = True # initialize for each episode
            if episode_mask is not None and not episode_mask[i]:
                # skip episode
                continue
            start_idx = 0 if i == 0 else episode_ends[i-1]
            end_idx = episode_ends[i]
            if max_duration is not None:
                end_idx = min(end_idx, max_duration * 60)
            for current_idx in range(start_idx, end_idx):
                if not action_padding and end_idx < current_idx + (action_horizon - 1) * action_down_sample_steps + 1:
                    continue
                indices.append((current_idx, start_idx, end_idx))
        
        # load low_dim to memory and keep rgb as compressed zarr array
        self.replay_buffer = dict(lowdim_obs=dict(), rgb_obs=dict(), actions=dict())
        self.num_robot = 0
        for key in lowdim_keys:
            if key.endswith('eef_pos'):
                self.num_robot += 1

            if key.endswith('pos_abs'):
                axis = shape_meta['obs'][key]['axis']
                if isinstance(axis, int):
                    axis = [axis]
                self.replay_buffer['lowdim_obs'][key] = replay_buffer['state.' + key[:-4]][:, list(axis)]
            elif key.endswith('quat_abs'):
                axis = shape_meta['obs'][key]['axis']
                if isinstance(axis, int):
                    axis = [axis]
                # HACK for hybrid abs/relative proprioception
                rot_in = replay_buffer['state.' + key[:-4]][:]
                rot_out = st.Rotation.from_quat(rot_in).as_euler('XYZ')
                self.replay_buffer['lowdim_obs'][key] = rot_out[:, list(axis)]
            elif key.endswith('axis_angle_abs'):
                axis = shape_meta['obs'][key]['axis']
                if isinstance(axis, int):
                    axis = [axis]
                rot_in = replay_buffer['state.' + key[:-4]][:]
                rot_out = st.Rotation.from_rotvec(rot_in).as_euler('XYZ')
                self.replay_buffer['lowdim_obs'][key] = rot_out[:, list(axis)]
            else:
                self.replay_buffer['lowdim_obs'][key] = replay_buffer['state.' + key][:]
        for key in rgb_keys:
            self.replay_buffer['rgb_obs'][key] = replay_buffer[key]
        for key in action_keys:
            self.replay_buffer['actions'][key] = replay_buffer['action.' + key]
        
        self.action_padding = action_padding
        self.indices = indices
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.action_keys = action_keys
        self.obs_key_horizon = obs_key_horizon
        self.obs_key_latency_steps = obs_key_latency_steps
        self.obs_key_down_sample_steps = obs_key_down_sample_steps
        self.action_key_horizon = action_key_horizon
        self.action_key_latency_steps = action_key_latency_steps
        self.action_key_down_sample_steps = action_key_down_sample_steps
        
        self.ignore_rgb_is_applied = False # speed up the interation when getting normalizaer

    def __len__(self):
        return len(self.indices)
    
    def sample_sequence(self, idx):
        current_idx, start_idx, end_idx = self.indices[idx]

        result = dict(obs=dict(), actions=dict())

        obs_keys = self.rgb_keys + self.lowdim_keys
        if self.ignore_rgb_is_applied:
            obs_keys = self.lowdim_keys

        # observation
        for key in obs_keys:
            if key in self.rgb_keys:
                obs_type = 'rgb_obs'
            else:
                obs_type = 'lowdim_obs'
            input_arr = self.replay_buffer[obs_type][key]
            this_horizon = self.obs_key_horizon[key]
            this_latency_steps = self.obs_key_latency_steps[key]
            this_downsample_steps = self.obs_key_down_sample_steps[key]
            
            if key in self.rgb_keys:
                assert this_latency_steps == 0
                num_valid = min(this_horizon, (current_idx - start_idx) // this_downsample_steps + 1)
                slice_start = current_idx - (num_valid - 1) * this_downsample_steps

                output = input_arr[slice_start: current_idx + 1: this_downsample_steps]
                assert output.shape[0] == num_valid
                
                # solve padding
                if output.shape[0] < this_horizon:
                    padding = np.repeat(output[:1], this_horizon - output.shape[0], axis=0)
                    output = np.concatenate([padding, output], axis=0)
            else:
                idx_with_latency = np.array(
                    [current_idx - idx * this_downsample_steps + this_latency_steps for idx in range(this_horizon)],
                    dtype=np.float32)
                idx_with_latency = idx_with_latency[::-1]
                idx_with_latency = np.clip(idx_with_latency, start_idx, end_idx - 1)
                interpolation_start = max(int(idx_with_latency[0]) - 5, start_idx)
                interpolation_end = min(int(idx_with_latency[-1]) + 2 + 5, end_idx)

                if 'rot' in key:
                    # rotation
                    rot_preprocess, rot_postprocess = None, None
                    if key.endswith('quat'):
                        rot_preprocess = st.Rotation.from_quat
                        rot_postprocess = st.Rotation.as_quat
                    elif key.endswith('axis_angle'):
                        rot_preprocess = st.Rotation.from_rotvec
                        rot_postprocess = st.Rotation.as_rotvec
                    else:
                        raise NotImplementedError
                    slerp = st.Slerp(
                        times=np.arange(interpolation_start, interpolation_end),
                        rotations=rot_preprocess(input_arr[interpolation_start: interpolation_end]))
                    output = rot_postprocess(slerp(idx_with_latency))
                else:
                    interp = si.interp1d(
                        x=np.arange(interpolation_start, interpolation_end),
                        y=input_arr[interpolation_start: interpolation_end],
                        axis=0, assume_sorted=True)
                    output = interp(idx_with_latency)
                
            result['obs'][key] = output

        # aciton
        for key in self.action_keys:
            action_horizon = self.action_key_horizon[key]
            action_latency_steps = self.action_key_latency_steps[key]
            assert action_latency_steps == 0
            action_down_sample_steps = self.action_key_down_sample_steps[key]
            slice_end = min(end_idx, current_idx + (action_horizon - 1) * action_down_sample_steps + 1)
            output = self.replay_buffer['actions'][key][current_idx: slice_end: action_down_sample_steps]
            # solve padding
            if not self.action_padding:
                assert output.shape[0] == action_horizon
            elif output.shape[0] < action_horizon:
                padding = np.repeat(output[-1:], action_horizon - output.shape[0], axis=0)
                output = np.concatenate([output, padding], axis=0)
            result['actions'][key] = output

        return result
    
    def ignore_rgb(self, apply=True):
        self.ignore_rgb_is_applied = apply
