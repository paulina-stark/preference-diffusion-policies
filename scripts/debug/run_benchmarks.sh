#!/bin/bash
set -e  # stop if any command fails

CHECKPOINT="polybot/policies/diffuse_tomatoes.ckpt"
ZARR_PATH="polybot/data/2025.20.08_new_lab_lab_recording/umi_dataset.zarr.zip"
DEVICE="cuda:0"

for rollout in 2 4 6; do
  for offset in 0 2 5; do
    echo "=== Running benchmark: rollout=$rollout, offset=$offset ==="

    OUT_DIR="benchmarks/rollout_${rollout}_offset_${offset}"
    mkdir -p "$OUT_DIR"
    mkdir -p "$OUT_DIR/videos"

    python -m diffuse_tomatoes.scripts.run_rollouts \
      --policy-class "diffuse_tomatoes.policies.diffusion_policy:DiffusionPolicy" \
      --policy-config "{'checkpoint': '${CHECKPOINT}', 'num_steps_to_roll_out': ${rollout}, 'stitching_offset': ${offset}}" \
      --desired-control-frequency 60 \
      --env-class "diffuse_tomatoes.envs.z1_replay_env:Z1ReplayEnv" \
      --env-config "{'zarr_file_path': '${ZARR_PATH}', 'num_episodes': 20}" \
      --device ${DEVICE} \
      --run-benchmark \
      --no-real-time\
      --benchmark-results-path "$OUT_DIR"\
      --record-video

    # Move videos to output directory
    if ls rl-video-*.mp4 1> /dev/null 2>&1; then
      echo "Moving videos to $OUT_DIR/videos/"
      mv rl-video-*.mp4 "$OUT_DIR/videos/"
    fi

    echo "Completed: rollout=$rollout, offset=$offset"
    echo ""
  done
done

echo "=== All benchmarks completed ==="
