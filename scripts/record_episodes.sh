#!/bin/bash
# Record multiple episodes with success/failure tracking

# Set PYTHONPATH - must be absolute paths that work inside container
export PYTHONPATH="/mnt/code:/mnt/code/external/polybot/thirdparty/universal_manipulation_interface:$PYTHONPATH"

# Configuration
START_EP=${1:-1}
END_EP=${2:-220}
CHECKPOINT=${CHECKPOINT:-"local/checkpoints/2025.12.08-14.12.55_train_diffusion_unet_timm_umi_diffuse_tomatoes_2025.12.07_filtered_v3_large_consistent.ckpt"}
POSITION_NOISE_SCALE=${POSITION_NOISE:-0.05}
ZARR_FILE="local/2025.07.22_lab_recording.zarr.zip"
DEVICE="cuda:0"
OUTPUT_DIR=${OUTPUT_DIR:-"data/filtered_v3_large_consistent_pos_noise_05cm_random_vis"}

# Create output directories
mkdir -p "$OUTPUT_DIR"
TEMP_BENCHMARK_DIR="$OUTPUT_DIR/tmp_benchmarks_$$"
mkdir -p "$TEMP_BENCHMARK_DIR"

echo "Recording episodes from $START_EP to $END_EP..."
echo "Checkpoint: $CHECKPOINT"
echo "Dataset: $ZARR_FILE"
echo ""

SUCCESSFUL_EPS=()
FAILED_EPS=()

for i in $(seq $START_EP $END_EP); do
  echo "========================================="
  echo "Episode $i"
  echo "========================================="

  BENCHMARK_PATH="$TEMP_BENCHMARK_DIR/ep${i}_benchmark"

  python -m diffuse_tomatoes.scripts.policy_consistency record \
    --policy-class "diffuse_tomatoes.policies.diffusion_policy:DiffusionPolicy" \
    --policy-config "{'checkpoint': '$CHECKPOINT', 'num_steps_to_roll_out': 6, 'stitching_offset': 2}" \
    --desired-control-frequency 60 \
    --env-class "diffuse_tomatoes.envs.z1_replay_env:Z1ReplayEnv" \
    --env-config "{'zarr_file_path': '$ZARR_FILE', 'episode_id': $i, 'randomize_visuals': True, 'position_noise_scale': $POSITION_NOISE_SCALE}" \
    --device $DEVICE \
    --output-path "$OUTPUT_DIR/ep${i}.zarr" \
    --run-benchmark \
    --benchmark-results-path "$BENCHMARK_PATH" \
    --record-video


  if [ $? -ne 0 ]; then
    echo "ERROR: Failed to record episode $i"
    FAILED_EPS+=($i)
  elif [ -f "$BENCHMARK_PATH/results.json" ] && grep -q '"peduncle_in_crate": true' "$BENCHMARK_PATH/results.json"; then
    echo "SUCCESS: Episode $i"
    SUCCESSFUL_EPS+=($i)
  else
    echo "FAILED: Episode $i (peduncle not in crate)"
    FAILED_EPS+=($i)
  fi
done

# Summary
TOTAL=$((${#SUCCESSFUL_EPS[@]} + ${#FAILED_EPS[@]}))
SUCCESS_RATE=$((${#SUCCESSFUL_EPS[@]} * 100 / TOTAL))

echo ""
echo "========================================="
echo "Summary"
echo "========================================="
echo "Successful (${#SUCCESSFUL_EPS[@]}): ${SUCCESSFUL_EPS[@]}"
echo "Failed (${#FAILED_EPS[@]}): ${FAILED_EPS[@]}"
echo "Success rate: $SUCCESS_RATE%"

# Save results
printf '%s\n' "${SUCCESSFUL_EPS[@]}" > "$OUTPUT_DIR/successful_episodes.txt"
printf '%s\n' "${FAILED_EPS[@]}" > "$OUTPUT_DIR/failed_episodes.txt"

cat > "$OUTPUT_DIR/summary.json" <<EOF
{
  "total": $TOTAL,
  "successful": ${#SUCCESSFUL_EPS[@]},
  "failed": ${#FAILED_EPS[@]},
  "success_rate": $SUCCESS_RATE,
  "successful_episodes": [$(IFS=,; echo "${SUCCESSFUL_EPS[*]}")],
  "failed_episodes": [$(IFS=,; echo "${FAILED_EPS[*]}")]
}
EOF

rm -rf "$TEMP_BENCHMARK_DIR"
echo "Results saved to $OUTPUT_DIR/"
