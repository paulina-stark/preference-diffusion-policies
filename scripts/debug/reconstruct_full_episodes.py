#!/usr/bin/env python3
"""
Reconstruct full successful episodes from inconsistent pairs.

Takes the original failed episode prefix (before capture point) and combines it
with the successful rollout suffix (from capture point onward) to create a
complete successful episode zarr file.
"""

import os
import json
import zarr
import numpy as np
from pathlib import Path
import argparse


def reconstruct_episode(pair_dir, output_dir):
    """Reconstruct a full successful episode from an inconsistent pair."""

    pair_path = Path(pair_dir)

    # Read metadata
    metadata_file = pair_path / "metadata.json"
    if not metadata_file.exists():
        print(f"Warning: No metadata.json in {pair_dir}, skipping")
        return None

    # Read and fix JSON if needed (some old files have unquoted values)
    with open(metadata_file) as f:
        content = f.read()
        # Fix unquoted 'original' value
        content = content.replace(': original,', ': "original",')
        content = content.replace(': original\n', ': "original"\n')
        metadata = json.loads(content)

    episode = metadata["episode"]
    capture_step = metadata["capture_step"]
    original_zarr_path = metadata["zarr_path"]

    print(f"\nProcessing {episode}:")
    print(f"  Capture step: {capture_step}")
    print(f"  Original zarr: {original_zarr_path}")

    # Load original failed episode
    if not os.path.exists(original_zarr_path):
        print(f"  Error: Original zarr not found at {original_zarr_path}")
        return None

    # Open with ZipStore if it's a file, otherwise as directory
    if os.path.isfile(original_zarr_path):
        original_store = zarr.storage.ZipStore(original_zarr_path, mode='r')
        original_root = zarr.open(original_store, mode='r')
    else:
        original_root = zarr.open(original_zarr_path, mode='r')

    # Load successful rollout from complete zarr file (new format with all observations)
    successful_zarr_file = pair_path / "successful_rollout.zarr"
    if not successful_zarr_file.exists():
        print(f"  Error: No successful_rollout.zarr found")
        return None

    # Open successful rollout zarr
    if os.path.isfile(successful_zarr_file):
        successful_store = zarr.storage.ZipStore(successful_zarr_file, mode='r')
        successful_root = zarr.open(successful_store, mode='r')
    else:
        successful_root = zarr.open(successful_zarr_file, mode='r')

    successful_data = successful_root['data']
    print(f"  Loaded successful rollout with keys: {list(successful_data.keys())}")

    # Create output zarr (as zip file to match format)
    output_path = Path(output_dir) / f"{episode}_reconstructed_success.zarr"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        os.remove(output_path)

    # Use ZipStore to create a single file (matching input format)
    output_store = zarr.storage.ZipStore(str(output_path), mode='w')
    output_root = zarr.open(output_store, mode='w')

    # Copy data group structure
    data_group = output_root.create_group('data')

    # Get all keys from original episode
    original_data = original_root['data']

    # Determine the split point and lengths
    prefix_length = capture_step  # Use data from original up to capture step

    # Get suffix length from any key in successful data
    first_successful_key = list(successful_data.keys())[0]
    suffix_length = len(successful_data[first_successful_key])
    total_length = prefix_length + suffix_length

    print(f"  Prefix length (from original): {prefix_length}")
    print(f"  Suffix length (from rollout): {suffix_length}")
    print(f"  Total reconstructed length: {total_length}")

    # Get all keys from both original and successful data
    original_keys = set(original_data.keys())
    successful_keys = set(successful_data.keys())
    all_keys = original_keys | successful_keys

    print(f"  Original data keys: {sorted(original_keys)}")
    print(f"  Successful rollout keys: {sorted(successful_keys)}")

    # Read all data into memory first (to avoid ZipStore issues)
    original_arrays = {}
    for key in original_keys:
        original_arrays[key] = original_data[key][:]

    successful_arrays = {}
    for key in successful_keys:
        successful_arrays[key] = successful_data[key][:]

    # Legacy alias keys: these should always mirror their canonical counterpart.
    # The rollout only stores the canonical key (e.g. 'action'), but the original
    # zarr also has the alias (e.g. 'action.robot0_joints_pos'). If we don't handle
    # this, the alias gets filled with stale data from the failed episode.
    canonical_for_alias = {
        'action.robot0_joints_pos': 'action',
    }

    # Process each key
    action_data = None  # Store action data for legacy format
    for key in sorted(all_keys):
        if key in successful_arrays and key in original_arrays:
            # Key exists in both - combine prefix from original with suffix from rollout
            prefix = original_arrays[key][:prefix_length]
            suffix = successful_arrays[key]
            combined = np.concatenate([prefix, suffix], axis=0)

            print(f"  Combined {key}: {prefix.shape} + {suffix.shape} = {combined.shape}")
            data_group.create_dataset(key, data=combined)

            if key == 'action':
                action_data = combined

        elif key in successful_arrays:
            # Key only in successful rollout - pad prefix with zeros or first frame
            suffix = successful_arrays[key]
            prefix = np.repeat(suffix[0:1], prefix_length, axis=0)
            combined = np.concatenate([prefix, suffix], axis=0)

            print(f"  Padded prefix for {key}: {prefix.shape} + {suffix.shape} = {combined.shape}")
            data_group.create_dataset(key, data=combined)

            if key == 'action':
                action_data = combined

        elif key in canonical_for_alias and canonical_for_alias[key] in successful_arrays:
            # This is an alias key (e.g. action.robot0_joints_pos) whose canonical
            # key (e.g. action) exists in the rollout but the alias itself doesn't.
            # Use original prefix + rollout suffix from the canonical key.
            canonical = canonical_for_alias[key]
            prefix = original_arrays[key][:prefix_length]
            suffix = successful_arrays[canonical]
            combined = np.concatenate([prefix, suffix], axis=0)

            print(f"  Combined {key} (alias of {canonical}): {prefix.shape} + {suffix.shape} = {combined.shape}")
            data_group.create_dataset(key, data=combined)

        else:
            # Key only in original - truncate or pad to total_length
            original_array = original_arrays[key]
            if len(original_array) >= total_length:
                truncated = original_array[:total_length]
                print(f"  Truncated {key}: {original_array.shape} -> {truncated.shape}")
                data_group.create_dataset(key, data=truncated)
            else:
                # Pad with last frame
                padding_length = total_length - len(original_array)
                padded = np.concatenate([
                    original_array,
                    np.repeat(original_array[-1:], padding_length, axis=0)
                ], axis=0)
                print(f"  Padded {key}: {original_array.shape} -> {padded.shape}")
                data_group.create_dataset(key, data=padded)

    # Add legacy format key (action.robot0_joints_pos) if not already present
    if action_data is not None and 'action.robot0_joints_pos' not in all_keys:
        data_group.create_dataset('action.robot0_joints_pos', data=action_data)
        print(f"  Added legacy format: action.robot0_joints_pos {action_data.shape}")

    # Copy metadata and update success flag
    meta_group = output_root.create_group('meta')
    if 'meta' in original_root:
        # Copy all attributes from original meta
        for key, value in original_root['meta'].attrs.items():
            meta_group.attrs[key] = value

        # Copy episode_ends array if it exists
        if 'episode_ends' in original_root['meta']:
            # Update episode_ends to reflect new total length
            meta_group.create_dataset('episode_ends', data=np.array([total_length], dtype=np.int64))
        else:
            # Create episode_ends for replay buffer compatibility
            meta_group.create_dataset('episode_ends', data=np.array([total_length], dtype=np.int64))

    # Override success to True
    meta_group.attrs['success'] = True
    meta_group.attrs['reconstructed'] = True
    meta_group.attrs['capture_step'] = capture_step
    meta_group.attrs['original_episode'] = episode

    # Close stores to ensure data is written
    output_store.close()
    if isinstance(original_root.store, zarr.storage.ZipStore):
        original_root.store.close()
    if isinstance(successful_root.store, zarr.storage.ZipStore):
        successful_root.store.close()

    print(f"  ✓ Saved to {output_path}")

    # Also copy the corresponding failed original episode
    failed_output_path = Path(output_dir) / f"{episode}_original_failed.zarr"
    if not failed_output_path.exists():
        import shutil
        shutil.copy2(original_zarr_path, failed_output_path)
        print(f"  ✓ Copied failed original to {failed_output_path}")

    return str(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct full successful episodes from inconsistent pairs"
    )
    parser.add_argument(
        "--pair-dir",
        type=str,
        help="Single pair directory to process"
    )
    parser.add_argument(
        "--pair-dir-pattern",
        type=str,
        default="inconsistent_pair_*",
        help="Pattern to match pair directories (default: inconsistent_pair_*)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/reconstructed_successful_episodes",
        help="Output directory for reconstructed episodes"
    )

    args = parser.parse_args()

    # Find pair directories
    if args.pair_dir:
        pair_dirs = [args.pair_dir]
    else:
        from glob import glob
        pair_dirs = sorted(glob(args.pair_dir_pattern))

    if not pair_dirs:
        print(f"No pair directories found matching pattern: {args.pair_dir_pattern}")
        return

    print(f"Found {len(pair_dirs)} pair directories to process")
    print(f"Output directory: {args.output_dir}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each pair
    successful = []
    failed = []

    for pair_dir in pair_dirs:
        try:
            result = reconstruct_episode(pair_dir, args.output_dir)
            if result:
                successful.append(result)
            else:
                failed.append(pair_dir)
        except Exception as e:
            print(f"Error processing {pair_dir}: {e}")
            failed.append(pair_dir)

    print("\n" + "="*60)
    print(f"Successfully reconstructed: {len(successful)} episodes")
    print(f"Failed to reconstruct: {len(failed)} episodes")

    if failed:
        print("\nFailed directories:")
        for f in failed:
            print(f"  - {f}")

    # Create a summary file
    summary_file = Path(args.output_dir) / "reconstruction_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            "total_pairs": len(pair_dirs),
            "successful": len(successful),
            "failed": len(failed),
            "reconstructed_episodes": successful,
            "failed_dirs": failed
        }, f, indent=2)

    print(f"\nSummary saved to {summary_file}")


if __name__ == "__main__":
    main()

