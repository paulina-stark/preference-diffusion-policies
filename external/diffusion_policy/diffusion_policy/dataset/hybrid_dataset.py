import copy
from typing import Dict, Optional

import os
from datetime import datetime
import pathlib
import numpy as np
import torch
import zarr
from threadpoolctl import threadpool_limits
from tqdm import trange, tqdm
from filelock import FileLock
import shutil

from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from diffusion_policy.common.normalize_util import (
    array_to_stats, concatenate_normalizer, get_identity_normalizer_from_stat,
    get_image_identity_normalizer, get_range_normalizer_from_stat)
from diffusion_policy.common.pose_repr_util import convert_pose_mat_rep
from diffusion_policy.common.pose_repr_util import convert_joints_pos_rep
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, get_val_mask
from diffusion_policy.dataset.base_dataset import BaseDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.pose_util import pose_to_mat, mat_to_pose10d

register_codecs()

class HybridDataset(BaseDataset):
    def __init__(self,
        shape_meta: dict,
        dataset_path: str,
        cache_dir: Optional[str]=None,
        pose_repr: dict={},
        action_padding: bool=False,
        temporally_independent_normalization: bool=False,
        seed: int=42,
        val_ratio: float=0.0,
        max_duration: Optional[float]=None
    ):
        self.pose_repr = pose_repr
        self.obs_pose_repr = self.pose_repr.get('obs_pose_repr', 'rel')
        self.action_pose_repr = self.pose_repr.get('action_pose_repr', 'rel')
        
        if cache_dir is None:
            # load into memory store
            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                replay_buffer = ReplayBuffer.copy_from_store(
                    src_store=zip_store, 
                    store=zarr.MemoryStore()
                )
        else:
            # TODO: refactor into a stand alone function?
            # determine path name
            mod_time = os.path.getmtime(dataset_path)
            stamp = datetime.fromtimestamp(mod_time).isoformat()
            stem_name = os.path.basename(dataset_path).split('.')[0]
            cache_name = '_'.join([stem_name, stamp])
            cache_dir = pathlib.Path(os.path.expanduser(cache_dir))
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir.joinpath(cache_name + '.zarr.mdb')
            lock_path = cache_dir.joinpath(cache_name + '.lock')
            
            # load cached file
            print('Acquiring lock on cache.')
            with FileLock(lock_path):
                # cache does not exist
                if not cache_path.exists():
                    try:
                        with zarr.LMDBStore(str(cache_path),     
                            writemap=True, metasync=False, sync=False, map_async=True, lock=False
                            ) as lmdb_store:
                            with zarr.ZipStore(dataset_path, mode='r') as zip_store:
                                print(f"Copying data to {str(cache_path)}")
                                ReplayBuffer.copy_from_store(
                                    src_store=zip_store,
                                    store=lmdb_store
                                )
                        print("Cache written to disk!")
                    except Exception as e:
                        shutil.rmtree(cache_path)
                        raise e
            
            # open read-only lmdb store
            store = zarr.LMDBStore(str(cache_path), readonly=True, lock=False)
            replay_buffer = ReplayBuffer.create_from_group(
                group=zarr.group(store)
            )
        
        self.num_robot = len(
            set(filter(lambda x: x.startswith("robot"), map(lambda x: x.split("_")[0], shape_meta["obs"].keys())))
        )
        print(f"Number of robots: {self.num_robot}")
        rgb_keys = list()
        lowdim_keys = list()
        obs_key_horizon = dict()
        obs_key_down_sample_steps = dict()
        obs_key_latency_steps = dict()
        obs_key_noise = dict()
        obs_shape_meta = shape_meta['obs']
        for key, attr in obs_shape_meta.items():
            # solve obs type
            type = attr.get('type', 'low_dim')
            if type == 'rgb':
                rgb_keys.append(key)
            elif type == 'low_dim':
                lowdim_keys.append(key)

                noise = shape_meta['obs'][key].get('noise', None)
                obs_key_noise[key] = noise

            # solve obs_horizon
            horizon = shape_meta['obs'][key]['horizon']
            obs_key_horizon[key] = horizon

            # solve latency_steps
            latency_steps = shape_meta['obs'][key]['latency_steps']
            obs_key_latency_steps[key] = latency_steps

            # solve down_sample_steps
            down_sample_steps = shape_meta['obs'][key]['down_sample_steps']
            obs_key_down_sample_steps[key] = down_sample_steps

        action_keys = list()
        action_key_horizon = dict()
        action_key_down_sample_steps = dict()
        action_key_latency_steps = dict()
        act_shape_meta = shape_meta['action']
        for key in act_shape_meta.keys():
            action_keys.append(key)

            horizon = shape_meta['action'][key]['horizon']
            action_key_horizon[key] = horizon

            latency_steps = shape_meta['action'][key]['latency_steps']
            action_key_latency_steps[key] = latency_steps

            down_sample_steps = shape_meta['action'][key]['down_sample_steps']
            action_key_down_sample_steps[key] = down_sample_steps

        for robot_id in range(self.num_robot):
            if f'robot{robot_id}_eef_pos' in action_keys and f'robot{robot_id}_eef_pos' not in lowdim_keys:
                raise KeyError(f'robot{robot_id}_eef_pos in actions but robot{robot_id}_eef_pos not in observations.')
 
        for horizon in action_key_horizon.values():
            if horizon != list(action_key_horizon.values())[0]:
                raise ValueError('All action horizons have to be equal.')

        action_horizon = list(action_key_horizon.values())[0]

        for latency_steps in action_key_latency_steps.values():
            if latency_steps != list(action_key_latency_steps.values())[0]:
                raise ValueError('All action latency steps have to be equal.')

        action_latency_steps = list(action_key_latency_steps.values())[0]

        for down_sample_steps in action_key_down_sample_steps.values():
            if down_sample_steps != list(action_key_down_sample_steps.values())[0]:
                raise ValueError('All action down sample steps have to be equal.')

        action_down_sample_steps = list(action_key_down_sample_steps.values())[0]

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed
        )
        train_mask = ~val_mask

        self.sampler_lowdim_keys = list()
        self.timestamp_keys = list()
        for key in lowdim_keys:
            if not 'wrt' in key:
                self.sampler_lowdim_keys.append(key)
            if "timestamp" in key:
                self.timestamp_keys.append(key)
    
        for key in replay_buffer.keys():
            key = key.split('.')[-1]  # remove 'state.' prefix
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                self.sampler_lowdim_keys.append(key)
                query_key = key.split('_')[0] + '_eef_pos'
                obs_key_horizon[key] = shape_meta['obs'][query_key]['horizon']
                obs_key_latency_steps[key] = shape_meta['obs'][query_key]['latency_steps']
                obs_key_down_sample_steps[key] = shape_meta['obs'][query_key]['down_sample_steps']

        sampler = SequenceSampler(
            shape_meta=shape_meta,
            replay_buffer=replay_buffer,
            rgb_keys=rgb_keys,
            lowdim_keys=self.sampler_lowdim_keys,
            action_keys=action_keys,
            obs_key_horizon=obs_key_horizon,
            obs_key_latency_steps=obs_key_latency_steps,
            obs_key_down_sample_steps=obs_key_down_sample_steps,
            action_key_horizon=action_key_horizon,
            action_key_latency_steps=action_key_latency_steps,
            action_key_down_sample_steps=action_key_down_sample_steps,
            episode_mask=train_mask,
            action_padding=action_padding,
            max_duration=max_duration
        )
        self.shape_meta = shape_meta
        self.replay_buffer = replay_buffer
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.action_keys = action_keys
        self.obs_key_horizon = obs_key_horizon
        self.obs_key_latency_steps = obs_key_latency_steps
        self.obs_key_down_sample_steps = obs_key_down_sample_steps
        self.obs_key_noise = obs_key_noise
        self.action_key_horizon = action_key_horizon
        self.action_key_latency_steps = action_key_latency_steps
        self.action_key_down_sample_steps = action_key_down_sample_steps
        self.val_mask = val_mask
        self.action_padding = action_padding
        self.max_duration = max_duration
        self.sampler = sampler
        self.temporally_independent_normalization = temporally_independent_normalization
        self.threadpool_limits_is_applied = False

        self.action_horizon = action_horizon
        self.action_latency_steps = action_latency_steps
        self.action_down_sample_steps = action_down_sample_steps

    
    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            shape_meta=self.shape_meta,
            replay_buffer=self.replay_buffer,
            rgb_keys=self.rgb_keys,
            lowdim_keys=self.sampler_lowdim_keys,
            action_keys=self.action_keys,
            obs_key_horizon=self.obs_key_horizon,
            obs_key_latency_steps=self.obs_key_latency_steps,
            obs_key_down_sample_steps=self.obs_key_down_sample_steps,
            action_key_horizon=self.action_key_horizon,
            action_key_latency_steps=self.action_key_latency_steps,
            action_key_down_sample_steps=self.action_key_down_sample_steps,
            episode_mask=self.val_mask,
            action_padding=self.action_padding,
            max_duration=self.max_duration
        )
        val_set.val_mask = ~self.val_mask
        return val_set
    
    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # enumerate the dataset and save low_dim data
        data_cache = {
            'lowdim_obs': {key: list() for key in self.lowdim_keys},
            'action_dict': {key: list() for key in self.action_keys},
        }
        self.sampler.ignore_rgb(True)
        dataloader = torch.utils.data.DataLoader(
            dataset=self,
            batch_size=64,
            num_workers=32,
        )
        for batch in tqdm(dataloader, desc='iterating dataset to get normalization'):
            for key in self.lowdim_keys:
                data_cache['lowdim_obs'][key].append(copy.deepcopy(batch['obs'][key]))
            for key in self.action_keys:
                data_cache['action_dict'][key].append(copy.deepcopy(batch['action_dict'][key]))
        self.sampler.ignore_rgb(False)

        for t in ['lowdim_obs', 'action_dict']:
            for key in data_cache[t].keys():
                data_cache[t][key] = np.concatenate(data_cache[t][key])
                assert data_cache[t][key].shape[0] == len(self.sampler)
                assert len(data_cache[t][key].shape) == 3
                B, T, D = data_cache[t][key].shape
                if not self.temporally_independent_normalization:
                    data_cache[t][key] = data_cache[t][key].reshape(B*T, D)

        # action
        action_normalizers = list()
        for key in self.action_keys:
            stat = array_to_stats(data_cache['action_dict'][key])

            if key.endswith('pos'):
                action_normalizers.append(get_range_normalizer_from_stat(stat)) # pos
            elif key.endswith('rot_axis_angle'):
                action_normalizers.append(get_identity_normalizer_from_stat(stat))  # rot
            elif key.endswith('gripper_width'):
                action_normalizers.append(get_range_normalizer_from_stat(stat))  # gripper
            else:
                action_normalizers.append(get_range_normalizer_from_stat(stat))

        normalizer['action'] = concatenate_normalizer(action_normalizers)

        # obs
        for key in self.lowdim_keys:
            stat = array_to_stats(data_cache['lowdim_obs'][key])

            if key.endswith('pos') or 'pos_wrt' in key:
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('pos_abs'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('efforts'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith('rot_axis_angle') or 'rot_axis_angle_wrt' in key:
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith('gripper_width'):
                this_normalizer = get_range_normalizer_from_stat(stat)
            else:
                print(f'No normalizer type specified for lowdim_obs {key}, using get_range_normalizer_from_stat')
                this_normalizer = get_range_normalizer_from_stat(stat)
            normalizer[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer[key] = get_image_identity_normalizer()
        return normalizer

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if not self.threadpool_limits_is_applied:
            threadpool_limits(1)
            self.threadpool_limits_is_applied = True
        data = self.sampler.sample_sequence(idx)

        obs_dict = dict()
        for key in self.rgb_keys:
            if not key in data['obs']:
                continue
            # move channel last to channel first
            # T,H,W,C
            # convert uint8 image to float32
            obs_dict[key] = np.moveaxis(data['obs'][key], -1, 1).astype(np.float32) / 255.
            # T,C,H,W
            del data['obs'][key]
        for key in set(self.sampler_lowdim_keys) - set(self.timestamp_keys):
            observation = data['obs'][key].copy()
            if self.obs_key_noise[key] is not None:
                if self.obs_key_noise[key]['type'] == 'gaussian':
                    noise = np.random.normal(
                        loc=self.obs_key_noise[key]['loc'], 
                        scale=self.obs_key_noise[key]['scale'], 
                        size=observation.shape
                    )
                    observation += noise
                else:
                    raise NotImplementedError(f"Noise type {self.obs_key_noise[key]['type']} not implemented.")
            obs_dict[key] = observation.astype(np.float32)
        for key in self.timestamp_keys:
            obs_dict[key] = data['obs'][key].astype(np.float64)
            del data['obs'][key]

        for robot_id in range(self.num_robot):
            if f'robot{robot_id}_eef_pos' in self.lowdim_keys:
                if f'robot{robot_id}_eef_rot_axis_angle' not in self.lowdim_keys: 
                    # add missing rotation information
                    obs_dict[f'robot{robot_id}_eef_rot_axis_angle'] = np.tile([1,0,0], (self.obs_key_horizon[f'robot{robot_id}_eef_pos'], 1)).astype(np.float32)
        
        # generate relative pose between two ees
        for robot_id in range(self.num_robot):
            if f'robot{robot_id}_eef_pos' not in obs_dict:
                continue

            pose_mat = pose_to_mat(np.concatenate([
                obs_dict[f'robot{robot_id}_eef_pos'],
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
            ], axis=-1))
            for other_robot_id in range(self.num_robot):
                if robot_id == other_robot_id:
                    continue
                if not f'robot{other_robot_id}_eef_pos' in self.lowdim_keys:
                    continue
                if not f'robot{robot_id}_eef_pos_wrt{other_robot_id}' in self.lowdim_keys:
                    continue
                other_pose_mat = pose_to_mat(np.concatenate([
                    obs_dict[f'robot{other_robot_id}_eef_pos'],
                    obs_dict[f'robot{other_robot_id}_eef_rot_axis_angle']
                ], axis=-1))
                rel_obs_pose_mat = convert_pose_mat_rep(
                    pose_mat,
                    base_pose_mat=other_pose_mat[-1],
                    pose_rep='relative',
                    backward=False)
                rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
                obs_dict[f'robot{robot_id}_eef_pos_wrt{other_robot_id}'] = rel_obs_pose[:,:3]
                if f'robot{robot_id}_eef_rot_axis_angle' in self.lowdim_keys and f'robot{other_robot_id}_eef_rot_axis_angle' in self.lowdim_keys:
                    obs_dict[f'robot{robot_id}_eef_rot_axis_angle_wrt{other_robot_id}'] = rel_obs_pose[:,3:]
                    
        # generate relative pose with respect to episode start
        for robot_id in range(self.num_robot):
            if f'robot{robot_id}_eef_pos' not in obs_dict:
                continue

            # HACK: add noise to episode start pose
            if (f'robot{robot_id}_eef_pos_wrt_start' not in self.shape_meta['obs']) and \
                (f'robot{robot_id}_eef_rot_axis_angle_wrt_start' not in self.shape_meta['obs']):
                continue
            
            # convert pose to mat
            pose_mat = pose_to_mat(np.concatenate([
                obs_dict[f'robot{robot_id}_eef_pos'],
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
            ], axis=-1))
            
            # get start pose
            start_pose = obs_dict[f'robot{robot_id}_demo_start_pose'][0]
            # HACK: add noise to episode start pose
            start_pose += np.random.normal(scale=[0.05,0.05,0.05,0.05,0.05,0.05],size=start_pose.shape)
            start_pose_mat = pose_to_mat(start_pose)
            rel_obs_pose_mat = convert_pose_mat_rep(
                pose_mat,
                base_pose_mat=start_pose_mat,
                pose_rep='relative',
                backward=False)
            
            rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
            # HACK: add noise to episode start pose
            # obs_dict[f'robot{robot_id}_eef_pos_wrt_start'] = rel_obs_pose[:,:3]
            obs_dict[f'robot{robot_id}_eef_rot_axis_angle_wrt_start'] = rel_obs_pose[:,3:]

        del_keys = list()
        for key in obs_dict:
            if key.endswith('_demo_start_pose') or key.endswith('_demo_end_pose'):
                del_keys.append(key)
        for key in del_keys:
            del obs_dict[key]

        actions = list()
        action_dict = dict()
        for robot_id in range(self.num_robot):
            if f'robot{robot_id}_eef_pos' in self.lowdim_keys:

                # convert pose to mat
                pose_mat = pose_to_mat(np.concatenate([
                    obs_dict[f'robot{robot_id}_eef_pos'],
                    obs_dict[f'robot{robot_id}_eef_rot_axis_angle']
                ], axis=-1))

                # solve relative obs
                obs_pose_mat = convert_pose_mat_rep(
                    pose_mat, 
                    base_pose_mat=pose_mat[-1],
                    pose_rep=self.obs_pose_repr,
                    backward=False)

                obs_pose = mat_to_pose10d(obs_pose_mat)

                # generate data
                obs_dict[f'robot{robot_id}_eef_pos'] = obs_pose[:,:3]
                obs_dict[f'robot{robot_id}_eef_rot_axis_angle'] = obs_pose[:,3:]

            action_pose = np.zeros((self.action_horizon, 0))
            if f'robot{robot_id}_joints_pos' in self.action_keys:
                action_joints_pos = data['actions'][f'robot{robot_id}_joints_pos'].astype(np.float32)

                observation_joints_pos = data['obs'][f'robot{robot_id}_joints_pos'].astype(np.float32)
                action_joints_pos = convert_joints_pos_rep(
                    action_joints_pos,
                    observation_joints_pos[-1],
                    pose_repr=self.action_pose_repr)
                action_dict[f'robot{robot_id}_joints_pos'] = action_joints_pos
                actions.append(action_dict[f'robot{robot_id}_joints_pos'])
                del data['obs'][f'robot{robot_id}_joints_pos']

            if f'robot{robot_id}_eef_pos' in self.action_keys:

                if f'robot{robot_id}_eef_rot_axis_angle' not in self.action_keys:
                    data['actions'][f'robot{robot_id}_eef_rot_axis_angle'] = np.tile([[1,0,0]], (self.action_horizon, 1)).astype(np.float32)

                action_pose = np.concatenate([
                    data['actions'][f'robot{robot_id}_eef_pos'],
                    data['actions'][f'robot{robot_id}_eef_rot_axis_angle']
                    ], axis=-1
                )
                action_mat = pose_to_mat(action_pose)
                
                action_pose_mat = convert_pose_mat_rep(
                    action_mat, 
                    base_pose_mat=pose_mat[-1],
                    pose_rep=self.obs_pose_repr,
                    backward=False)
            
                # convert pose to pos + rot6d representation
                action_pose = mat_to_pose10d(action_pose_mat)

                action_dict[f'robot{robot_id}_eef_pos'] = action_pose[:,:3].astype(np.float32)
                actions.append(action_dict[f'robot{robot_id}_eef_pos'])
                if f'robot{robot_id}_eef_rot_axis_angle' in self.action_keys:
                    action_dict[f'robot{robot_id}_eef_rot_axis_angle'] = action_pose[:,3:].astype(np.float32)
                    actions.append(action_dict[f'robot{robot_id}_eef_rot_axis_angle'])

            for key in self.action_keys:
                if key.endswith('eef_pos') or key.endswith('eef_rot_axis_angle') or key.endswith('joints_pos'):
                    continue

                key = '_'.join(key.split('_')[1:])  # strip robot{robot_id} from key

                action_dict[f'robot{robot_id}_{key}'] = data['actions'][f'robot{robot_id}_{key}'].astype(np.float32)

                actions.append(action_dict[f'robot{robot_id}_{key}'])

            if f'robot{robot_id}_eef_rot_axis_angle' not in self.lowdim_keys and f'robot{robot_id}_eef_rot_axis_angle' in self.lowdim_keys:
                del obs_dict[f'robot{robot_id}_eef_rot_axis_angle']

        action = np.concatenate(actions, axis=-1)

        torch_data = {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action_dict': dict_apply(action_dict, torch.from_numpy),
            'action': torch.from_numpy(action.astype(np.float32)),
        }
        return torch_data
