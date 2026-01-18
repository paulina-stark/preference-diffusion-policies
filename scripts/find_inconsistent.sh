#!/bin/bash
# Find inconsistent rollout pairs (one successful, one failed) for policy consistency analysis

export PYTHONPATH="/mnt/code:/mnt/code/external/polybot/thirdparty/universal_manipulation_interface:$PYTHONPATH"

set -e

# Defaults
CAPTURE_STEP=""
ROLLOUT_STEPS=""
MAX_ATTEMPTS=12
CHECKPOINT="local/checkpoints/2025.12.09-12.46.42_train_diffusion_unet_timm_umi_diffuse_tomatoes_2025.12.07_filtered_v3_small_small.ckpt"
DEVICE="cuda:0"
DESIRED_FREQ=60
SKIP_SUCCESSFUL=  
DATA_DIR="data/full_eps_v3_small_small"
AUTO_CAPTURE_OFFSET=45
SAVE_VIDEOS=false
NOISE_SCALE=0.02
NOISE_TYPE="white"
USE_RANGE_SCALING=true
RANGE_SCALE_FILE="/home/pstark/Documents/diffuse_tomatoes/data/action_ranges.npy"
RANGE_SCALE_PERCENT=0.1
ANNEAL_NOISE=true
NOISE_STEPS=40
RANDOMIZE_VISUALS=false

# Parse arguments
EPISODE=""
EPISODE_START=""
EPISODE_END=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --episode) EPISODE="$2"; shift 2 ;;
    --episode-id) EPISODE_ID="$2"; EPISODE="ep${2}"; shift 2 ;;
    --episode-range) IFS='-' read -r EPISODE_START EPISODE_END <<< "$2"; shift 2 ;;
    --episode-file) EPISODE_FILE="$2"; shift 2 ;;
    --capture-step) CAPTURE_STEP="$2"; shift 2 ;;
    --rollout-steps) ROLLOUT_STEPS="$2"; shift 2 ;;
    --max-attempts) MAX_ATTEMPTS="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --skip-successful) SKIP_SUCCESSFUL=true; shift ;;
    --auto-capture-offset) AUTO_CAPTURE_OFFSET="$2"; shift 2 ;;
    --save-videos) SAVE_VIDEOS=true; shift ;;
    --no-videos) SAVE_VIDEOS=false; shift ;;
    --noise-scale) NOISE_SCALE="$2"; shift 2 ;;
    --noise-type) NOISE_TYPE="$2"; shift 2 ;;
    --use-range-scaling) USE_RANGE_SCALING=true; shift ;;
    --no-range-scaling) USE_RANGE_SCALING=false; shift ;;
    --range-scale-file) RANGE_SCALE_FILE="$2"; shift 2 ;;
    --range-scale-percent) RANGE_SCALE_PERCENT="$2"; shift 2 ;;
    --anneal-noise) ANNEAL_NOISE=true; shift ;;
    --no-anneal-noise) ANNEAL_NOISE=false; shift ;;
    --noise-steps) NOISE_STEPS="$2"; shift 2 ;;
    --stop-after-success) STOP_AFTER_SUCCESS="$2"; shift 2 ;;
    --randomize-visuals) RANDOMIZE_VISUALS="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    *)
      echo "Usage: $0 [--episode <ep> | --episode-id <id> | --episode-range <start-end> | --episode-file <file>] --rollout-steps <steps> [options]"
      exit 1
      ;;
  esac
done

# Validate required arguments
if [ -z "$EPISODE" ] && [ -z "$EPISODE_START" ] && [ -z "$EPISODE_FILE" ]; then
  echo "Error: Must specify episodes via --episode, --episode-id, --episode-range, or --episode-file"
  exit 1
fi

if [ -z "$ROLLOUT_STEPS" ]; then
  echo "Error: Missing required argument --rollout-steps"
  exit 1
fi

# Load episodes
if [ -n "$EPISODE_FILE" ]; then
  if [ ! -f "$EPISODE_FILE" ]; then
    echo "Error: Episode file not found: $EPISODE_FILE"
    exit 1
  fi
  EPISODES=()
  while IFS= read -r line; do
    ep_num=$(echo "$line" | sed 's/^ep//' | tr -d '[:space:]')
    [ -n "$ep_num" ] && EPISODES+=("$ep_num")
  done < "$EPISODE_FILE"
  echo "Loaded ${#EPISODES[@]} episodes from $EPISODE_FILE"
elif [ -n "$EPISODE_START" ]; then
  EPISODES=($(seq $EPISODE_START $EPISODE_END))
else
  EPISODES=("${EPISODE#ep}")
fi

# Helper: Get metadata from zarr
get_metadata() {
  local zarr_path=$1
  python3 -c "
import zarr
import sys

try:
    with zarr.ZipStore('$zarr_path', mode='r') as store:
        root = zarr.open(store, mode='r')
        
        # Try new metadata format
        if 'consistency_meta' in root and hasattr(root['consistency_meta'], 'attrs'):
            meta = root['consistency_meta']
            gripper_step = meta.attrs.get('gripper_close_step', None)
            success = meta.attrs.get('success', None)
            if gripper_step is not None:
                print(f'{gripper_step}|{success}|new')
                sys.exit(0)
        
        # Fallback: detect gripper close from actions
        data = root['data']
        episode_end = int(root['meta']['episode_ends'][0])
        actions = data['action'][:episode_end]
        for step, gripper_pos in enumerate(actions[:, -1]):
            if gripper_pos < 0.03:
                print(f'{step}|unknown|old')
                sys.exit(0)
        print('-1|unknown|old')
except Exception as e:
    print(f'-1|unknown|error', file=sys.stderr)
"
}

# Build noise suffix for directory naming
MODEL_NAME=$(basename "$DATA_DIR" | sed 's/^full_eps_//')
NOISE_SUFFIX=""
NOISE_CONFIG="unlabeled"
if [ "$NOISE_SCALE" != "0.0" ] && [ "$NOISE_SCALE" != "0" ]; then
  NOISE_SUFFIX="_${NOISE_TYPE}${NOISE_SCALE}"
  NOISE_CONFIG="${NOISE_TYPE}${NOISE_SCALE}"
  [ "$ANNEAL_NOISE" = false ] && NOISE_SUFFIX="${NOISE_SUFFIX}_noanneal" && NOISE_CONFIG="${NOISE_CONFIG}_noanneal"
  [ -n "$NOISE_STEPS" ] && [ "$NOISE_STEPS" -gt 0 ] && NOISE_SUFFIX="${NOISE_SUFFIX}_steps${NOISE_STEPS}" && NOISE_CONFIG="${NOISE_CONFIG}_steps${NOISE_STEPS}"
fi
if [ -n "$STOP_AFTER_SUCCESS" ]; then
  NOISE_SUFFIX="${NOISE_SUFFIX}_stop${STOP_AFTER_SUCCESS}"
  NOISE_CONFIG="${NOISE_CONFIG}_stop${STOP_AFTER_SUCCESS}"
fi
FULL_CONFIG="${MODEL_NAME}_${NOISE_CONFIG}"

# Process each episode
for EP_ID in "${EPISODES[@]}"; do
  EPISODE="ep${EP_ID}"
  ZARR_PATH="${DATA_DIR}/${EPISODE}.zarr"

  if [ ! -f "$ZARR_PATH" ]; then
    echo "Skipping $EPISODE (file not found: $ZARR_PATH)"
    continue
  fi

  # Determine capture step
  EPISODE_CAPTURE_STEP="$CAPTURE_STEP"
  if [ -z "$EPISODE_CAPTURE_STEP" ]; then
    echo "========================================="
    echo "Auto-detecting capture step for $EPISODE"
    echo "========================================="
    
    IFS='|' read -r GRIPPER_CLOSE_STEP ORIGINAL_SUCCESS METADATA_TYPE <<< "$(get_metadata "$ZARR_PATH")"
    
    if [ "$GRIPPER_CLOSE_STEP" == "-1" ] || [ -z "$GRIPPER_CLOSE_STEP" ]; then
      echo "Warning: Gripper never closed in $EPISODE, skipping"
      continue
    fi
    
    EPISODE_CAPTURE_STEP=$((GRIPPER_CLOSE_STEP - AUTO_CAPTURE_OFFSET))
    
    if [ $EPISODE_CAPTURE_STEP -lt 0 ]; then
      echo "Warning: Calculated capture step is negative ($EPISODE_CAPTURE_STEP), skipping"
      continue
    fi
    
    if [ "$SKIP_SUCCESSFUL" = true ] && [ "$ORIGINAL_SUCCESS" == "True" ]; then
      echo "Skipping $EPISODE (originally successful)"
      continue
    fi
    
    echo "Gripper closed at step $GRIPPER_CLOSE_STEP, using capture step $EPISODE_CAPTURE_STEP"
  fi

  # Setup directories
  TEMP_OUTPUT_DIR="temp_pair_search_${EPISODE}_step${EPISODE_CAPTURE_STEP}${NOISE_SUFFIX}"
  FINAL_OUTPUT_DIR="inconsistent_pairs_collection/adjusted/${FULL_CONFIG}/inconsistent_pair_${EPISODE}_step${EPISODE_CAPTURE_STEP}${NOISE_SUFFIX}"
  ALL_VIDEOS_DIR="rollout_videos_collection/noise/${FULL_CONFIG}/all_rollout_videos_${EPISODE}_step${EPISODE_CAPTURE_STEP}${NOISE_SUFFIX}"

  rm -rf "$TEMP_OUTPUT_DIR"
  mkdir -p "$TEMP_OUTPUT_DIR"
  [ "$SAVE_VIDEOS" = true ] && mkdir -p "$ALL_VIDEOS_DIR"

  echo "========================================="
  echo "Searching for Inconsistent Pair"
  echo "Episode: $EPISODE | Capture: $EPISODE_CAPTURE_STEP | Rollout: $ROLLOUT_STEPS"
  echo "========================================="

  # Run rollouts
  SUCCESSFUL_ROLLOUT=""
  FAILED_ROLLOUT=""
  ATTEMPT=0
  DROPPED_COUNT=0

  while [ $ATTEMPT -lt $MAX_ATTEMPTS ]; do
    echo "Attempt $((ATTEMPT + 1))/$MAX_ATTEMPTS"
    
    ROLLOUT_OUTPUT_DIR="$TEMP_OUTPUT_DIR/rollout_${ATTEMPT}"
    
    # Build flags
    VIDEO_FLAG=$([ "$SAVE_VIDEOS" = true ] && echo "--save-videos" || echo "--no-videos")
    ANNEAL_FLAG=$([ "$ANNEAL_NOISE" = true ] && echo "--anneal-noise" || echo "--no-anneal-noise")
    NOISE_STEPS_FLAG=$([ -n "$NOISE_STEPS" ] && echo "--noise-steps $NOISE_STEPS" || echo "")
    STOP_SUCCESS_FLAG=$([ -n "$STOP_AFTER_SUCCESS" ] && echo "--stop-after-success $STOP_AFTER_SUCCESS" || echo "")
    
    if [ "$USE_RANGE_SCALING" = true ]; then
      RANGE_FLAG="--use-range-scaling --range-scale-file $RANGE_SCALE_FILE --range-scale-percent $RANGE_SCALE_PERCENT"
    else
      RANGE_FLAG="--no-range-scaling"
    fi

    python -m diffuse_tomatoes.scripts.policy_consistency test \
      --zarr-path "$ZARR_PATH" \
      --capture-step $EPISODE_CAPTURE_STEP \
      --policy-class "diffuse_tomatoes.policies.diffusion_policy:DiffusionPolicy" \
      --policy-config "{'checkpoint': '$CHECKPOINT', 'num_steps_to_roll_out': 6, 'stitching_offset': 2}" \
      --env-class "diffuse_tomatoes.envs.z1_replay_env:Z1ReplayEnv" \
      --env-config "{'zarr_file_path': 'local/2025.07.22_lab_recording.zarr.zip', 'provide_next_action': False, 'randomize_visuals': $RANDOMIZE_VISUALS}" \
      --device $DEVICE \
      --num-rollouts 1 \
      --rollout-steps $ROLLOUT_STEPS \
      --output-dir "$ROLLOUT_OUTPUT_DIR" \
      --desired-control-frequency $DESIRED_FREQ \
      --action-noise-scale $NOISE_SCALE \
      --noise-type "$NOISE_TYPE" \
      --seed $RANDOM \
      $RANGE_FLAG $ANNEAL_FLAG $NOISE_STEPS_FLAG $STOP_SUCCESS_FLAG $VIDEO_FLAG \
      2>&1 | tee "$TEMP_OUTPUT_DIR/rollout_${ATTEMPT}.log"

    # Check results
    BENCHMARK_FILE="$ROLLOUT_OUTPUT_DIR/trajectories/rollout_0_benchmark.json"
    
    if [ ! -f "$BENCHMARK_FILE" ]; then
      echo "Warning: Benchmark file not found"
      ATTEMPT=$((ATTEMPT + 1))
      continue
    fi

    # Parse benchmark
    BENCHMARK_DATA=$(python3 -c "
import json
data = json.load(open('$BENCHMARK_FILE'))
print('success' if data.get('peduncle_in_crate', False) else 'fail')
print('dropped' if data.get('peduncle_dropped', False) else 'not_dropped')
")
    
    IFS=$'\n' read -rd '' -a BENCHMARK_ARRAY <<< "$BENCHMARK_DATA" || true
    IS_SUCCESSFUL=$([ "${BENCHMARK_ARRAY[0]}" == "success" ] && echo "true" || echo "false")
    PEDUNCLE_DROPPED="${BENCHMARK_ARRAY[1]}"

    # Save video if requested
    if [ "$SAVE_VIDEOS" = true ] && [ -f "$ROLLOUT_OUTPUT_DIR/videos/rollout_0.mp4" ]; then
      suffix=$([ "$IS_SUCCESSFUL" == "true" ] && echo "success" || echo "failure")
      cp "$ROLLOUT_OUTPUT_DIR/videos/rollout_0.mp4" "$ALL_VIDEOS_DIR/rollout_${ATTEMPT}_${suffix}.mp4"
    fi

    # Track results
    if [ "$IS_SUCCESSFUL" == "true" ]; then
      echo "  Result: SUCCESS"
      [ -z "$SUCCESSFUL_ROLLOUT" ] && SUCCESSFUL_ROLLOUT=$ATTEMPT
    else
      echo "  Result: FAILURE"
      [ -z "$FAILED_ROLLOUT" ] && FAILED_ROLLOUT=$ATTEMPT
      [ "$PEDUNCLE_DROPPED" == "dropped" ] && DROPPED_COUNT=$((DROPPED_COUNT + 1))
    fi

    # Check for inconsistency
    FOUND_INCONSISTENCY=false
    
    if [ "$ORIGINAL_SUCCESS" == "True" ] && [ "$IS_SUCCESSFUL" == "false" ]; then
      echo "Found inconsistency: Original SUCCESS → Rollout FAILURE"
      SUCCESSFUL_ROLLOUT="original"
      FAILED_ROLLOUT=$ATTEMPT
      FOUND_INCONSISTENCY=true
    elif [ "$ORIGINAL_SUCCESS" == "False" ] && [ "$IS_SUCCESSFUL" == "true" ]; then
      echo "Found inconsistency: Original FAILURE → Rollout SUCCESS"
      FAILED_ROLLOUT="original"
      SUCCESSFUL_ROLLOUT=$ATTEMPT
      FOUND_INCONSISTENCY=true
    elif [ "$ORIGINAL_SUCCESS" == "unknown" ] && [ "$SKIP_SUCCESSFUL" == "true" ] && [ "$IS_SUCCESSFUL" == "true" ]; then
      echo "Found inconsistency: Original FAILURE (assumed) → Rollout SUCCESS"
      FAILED_ROLLOUT="original"
      SUCCESSFUL_ROLLOUT=$ATTEMPT
      FOUND_INCONSISTENCY=true
    elif [ -n "$SUCCESSFUL_ROLLOUT" ] && [ -n "$FAILED_ROLLOUT" ]; then
      echo "Found inconsistency: Rollout $SUCCESSFUL_ROLLOUT (SUCCESS) vs Rollout $FAILED_ROLLOUT (FAILURE)"
      FOUND_INCONSISTENCY=true
    fi

    # Save inconsistent pair if found
    if [ "$FOUND_INCONSISTENCY" == "true" ]; then
      rm -rf "$FINAL_OUTPUT_DIR"
      mkdir -p "$FINAL_OUTPUT_DIR"

      # Copy successful rollout
      if [ "$SUCCESSFUL_ROLLOUT" == "original" ]; then
        cp "$ZARR_PATH" "$FINAL_OUTPUT_DIR/successful_rollout_original.zarr"
      else
        [ -f "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/rollout_episodes/rollout_0.zarr" ] && \
          cp "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/rollout_episodes/rollout_0.zarr" "$FINAL_OUTPUT_DIR/successful_rollout.zarr"
        [ -f "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/trajectories/rollout_0_benchmark.json" ] && \
          cp "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/trajectories/rollout_0_benchmark.json" "$FINAL_OUTPUT_DIR/successful_benchmark.json"
        [ -f "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/videos/rollout_0.mp4" ] && \
          mkdir -p "$FINAL_OUTPUT_DIR/videos" && \
          cp "$TEMP_OUTPUT_DIR/rollout_${SUCCESSFUL_ROLLOUT}/videos/rollout_0.mp4" "$FINAL_OUTPUT_DIR/videos/successful_rollout.mp4"
      fi

      # Copy failed rollout
      if [ "$FAILED_ROLLOUT" == "original" ]; then
        cp "$ZARR_PATH" "$FINAL_OUTPUT_DIR/failed_rollout_original.zarr"
      else
        [ -f "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/rollout_episodes/rollout_0.zarr" ] && \
          cp "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/rollout_episodes/rollout_0.zarr" "$FINAL_OUTPUT_DIR/failed_rollout.zarr"
        [ -f "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/trajectories/rollout_0_benchmark.json" ] && \
          cp "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/trajectories/rollout_0_benchmark.json" "$FINAL_OUTPUT_DIR/failed_benchmark.json"
        [ -f "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/videos/rollout_0.mp4" ] && \
          mkdir -p "$FINAL_OUTPUT_DIR/videos" && \
          cp "$TEMP_OUTPUT_DIR/rollout_${FAILED_ROLLOUT}/videos/rollout_0.mp4" "$FINAL_OUTPUT_DIR/videos/failed_rollout.mp4"
      fi

      # Save metadata
      cat > "$FINAL_OUTPUT_DIR/metadata.json" <<EOF
{
  "episode": "$EPISODE",
  "zarr_path": "$ZARR_PATH",
  "capture_step": $EPISODE_CAPTURE_STEP,
  "rollout_steps": $ROLLOUT_STEPS,
  "successful_attempt": "$SUCCESSFUL_ROLLOUT",
  "failed_attempt": "$FAILED_ROLLOUT",
  "total_attempts": $((ATTEMPT + 1)),
  "checkpoint": "$CHECKPOINT",
  "noise_config": {
    "noise_type": "$NOISE_TYPE",
    "noise_scale": $NOISE_SCALE,
    "anneal_noise": $ANNEAL_NOISE,
    "noise_steps": ${NOISE_STEPS:-null}
  }
}
EOF

      echo "Pair saved to: $FINAL_OUTPUT_DIR/"
      
      # Reconstruct full episode
      python scripts/debug/reconstruct_full_episodes.py --pair-dir "$FINAL_OUTPUT_DIR" --output-dir "$FINAL_OUTPUT_DIR"
      
      rm -rf "$TEMP_OUTPUT_DIR"
      echo "Success! Pair found in $((ATTEMPT + 1)) attempts"
      break
    fi

    ATTEMPT=$((ATTEMPT + 1))
  done

  # Report if no pair found
  if [ -z "$SUCCESSFUL_ROLLOUT" ] || [ -z "$FAILED_ROLLOUT" ]; then
    echo "Failed to find inconsistent pair for $EPISODE after $MAX_ATTEMPTS attempts"
    [ $DROPPED_COUNT -ge 3 ] && echo "WARNING: $DROPPED_COUNT rollouts dropped the peduncle - try higher --auto-capture-offset"
  fi

  rm -rf "$TEMP_OUTPUT_DIR"
done

echo "All episodes processed"