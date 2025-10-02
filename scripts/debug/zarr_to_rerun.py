import rerun as rr
import zarr
from diffusion_policy.codecs.imagecodecs_numcodecs import JpegXl, register_codecs
from diffusion_policy.common.replay_buffer import ReplayBuffer

register_codecs()


@click.command()
@click.argument("dataset_path", type=str)
def _main(dataset_path):
    with zarr.ZipStore(dataset_path, mode='r') as zip_store:
        replay_buffer = ReplayBuffer.copy_from_store(
            src_store=zip_store, 
            store=zarr.MemoryStore()
        )

    n_episodes = replay_buffer.n_episodes

    for episode_idx in range(n_episodes):
        episode = replay_buffer.get_episode(episode_idx)
        for k, image in enumerate(episode["camera1_rgb"]):
            rr.set_time("frame", sequence=k)
            rr.log(f"camera1_rgb/episode_{episode_idx}", rr.Image(image))

        for k, image in enumerate(episode["camera0_rgb"]):
            rr.set_time("frame", sequence=k)
            rr.log(f"camera0_rgb/_{episode_idx}", rr.Image(image))

        for k, state in enumerate(episode["state.robot0_joints_pos"]):
            rr.set_time("frame", sequence=k)
            rr.log(f"joints_state/_{episode_idx}", rr.Scalars(state))

        for k, action in enumerate(episode["action.robot0_joints_pos"]):
            rr.set_time("frame", sequence=k)
            rr.log(f"action/_{episode_idx}", rr.Scalars(action))

if __name__ == "__main__":
    rr.init("zarr_visualization", spawn=True)
    # rr.serve_grpc(grpc_port=9878)
    # rr.connect_grpc(url="rerun+http://127.0.0.1:9878/proxy")
    # print("Connect to rerun+http://127.0.0.1:9876/proxy")

    _main()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
