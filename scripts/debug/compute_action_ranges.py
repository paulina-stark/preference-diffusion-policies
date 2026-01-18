#!/usr/bin/env python3
"""Compute action ranges from successful episodes for data-driven noise scaling.

This script analyzes successful episodes to compute per-joint action ranges,
which can then be used to scale noise proportionally to typical joint motion.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import zarr


def compute_action_ranges(
    data_dir: str,
    output_path: str = None,
    only_successful: bool = True,
    percentile: float = 99.0,
):
    """Compute action ranges from episodes.

    Args:
        data_dir: Directory containing episode zarr files
        output_path: Where to save the computed ranges (JSON)
        only_successful: Only include episodes marked as successful
        percentile: Use this percentile for robust range estimation (default: 99%)

    Returns:
        Dict with action statistics per joint
    """
    data_path = Path(data_dir)
    zarr_files = sorted(data_path.glob("ep*.zarr"))

    if not zarr_files:
        print(f"No episode files found in {data_dir}")
        return None

    print(f"Found {len(zarr_files)} episode files in {data_dir}")

    # Collect all actions
    all_actions = []
    successful_count = 0
    failed_count = 0
    skipped_count = 0

    for zf in zarr_files:
        try:
            with zarr.ZipStore(str(zf), mode='r') as zs:
                root = zarr.open(zs, mode='r')

                # Check if episode was successful
                is_successful = True
                if only_successful:
                    if 'consistency_meta' in root:
                        meta = root['consistency_meta']
                        is_successful = meta.attrs.get('success', True)
                    elif 'meta' in root:
                        is_successful = root['meta'].attrs.get('success', True)

                if only_successful and not is_successful:
                    failed_count += 1
                    continue

                # Load actions
                if 'data' in root and 'action' in root['data']:
                    actions = root['data']['action'][:]
                    all_actions.append(actions)
                    successful_count += 1
                else:
                    skipped_count += 1

        except Exception as e:
            print(f"Error reading {zf.name}: {e}")
            skipped_count += 1

    print(f"\nProcessed episodes:")
    print(f"  Successful: {successful_count}")
    print(f"  Failed (skipped): {failed_count}")
    print(f"  Errors (skipped): {skipped_count}")

    if not all_actions:
        print("No actions found!")
        return None

    # Concatenate all actions
    all_actions = np.concatenate(all_actions, axis=0)
    print(f"\nTotal action samples: {len(all_actions)}")

    num_joints = all_actions.shape[1]
    print(f"Number of joints: {num_joints}")

    # Compute statistics per joint
    stats = {
        "data_dir": str(data_dir),
        "num_episodes": successful_count,
        "num_samples": len(all_actions),
        "percentile": percentile,
        "joints": {}
    }

    print(f"\n{'Joint':<8} {'Min':>10} {'Max':>10} {'Range':>10} {'Std':>10} {'10% Range':>10}")
    print("-" * 60)

    ranges = []
    for j in range(num_joints):
        joint_actions = all_actions[:, j]

        # Use percentiles for robust estimation (avoid outliers)
        p_low = np.percentile(joint_actions, (100 - percentile) / 2)
        p_high = np.percentile(joint_actions, 100 - (100 - percentile) / 2)

        min_val = float(joint_actions.min())
        max_val = float(joint_actions.max())
        range_val = float(p_high - p_low)
        std_val = float(joint_actions.std())
        ten_percent = range_val * 0.1

        ranges.append(range_val)

        joint_name = f"joint_{j}" if j < num_joints - 1 else "gripper"

        stats["joints"][joint_name] = {
            "index": j,
            "min": min_val,
            "max": max_val,
            "percentile_low": float(p_low),
            "percentile_high": float(p_high),
            "range": range_val,
            "std": std_val,
            "ten_percent_range": ten_percent,
        }

        print(f"{joint_name:<8} {min_val:>10.4f} {max_val:>10.4f} {range_val:>10.4f} {std_val:>10.4f} {ten_percent:>10.4f}")

    # Add summary
    stats["noise_scaling"] = {
        "description": "Per-joint noise scale for 10% of action range",
        "scales": [stats["joints"][f"joint_{j}" if j < num_joints - 1 else "gripper"]["ten_percent_range"]
                   for j in range(num_joints)],
    }

    print("\n" + "=" * 60)
    print("Noise scaling vector (10% of range per joint):")
    print(f"  {stats['noise_scaling']['scales']}")

    # Save to file
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"\nSaved action ranges to: {output_file}")

        # Also save as numpy array for easy loading
        np_path = output_file.with_suffix('.npy')
        np.save(np_path, np.array(stats['noise_scaling']['scales']))
        print(f"Saved scaling vector to: {np_path}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Compute action ranges from successful episodes"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/full_eps_v3_small_small",
        help="Directory containing episode zarr files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/action_ranges.json",
        help="Output path for computed ranges",
    )
    parser.add_argument(
        "--all-episodes",
        action="store_true",
        help="Include all episodes, not just successful ones",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="Percentile for robust range estimation (default: 99%%)",
    )

    args = parser.parse_args()

    compute_action_ranges(
        data_dir=args.data_dir,
        output_path=args.output,
        only_successful=not args.all_episodes,
        percentile=args.percentile,
    )


if __name__ == "__main__":
    main()
