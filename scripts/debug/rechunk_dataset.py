#!/usr/bin/env python3
"""Rechunk zarr files to uniform chunk sizes for faster loading."""

import argparse
import ast
import os
import shutil
from pathlib import Path
from zipfile import is_zipfile

import zarr
from tqdm import tqdm


# Suggested chunk sizes (can be customized)
CHUNK_CONFIG = {
    'action': (128, None),  # None means keep original dimension
    'action.robot0_joints_pos': (128, None),
    'next_action': (128, None),
    'state': (128, None),
    'state.robot0_joints_pos': (128, None),
    'state.robot0_joints_vel': (128, None),
    'camera0_rgb': (16, 224, 224, 3),
    'camera1_rgb': (16, 224, 224, 3),
}


def get_target_chunks(key, original_shape):
    """Get target chunk size for a given array key."""
    if key not in CHUNK_CONFIG:
        # Default: chunk along first dimension only
        return (min(128, original_shape[0]),) + original_shape[1:]

    config = CHUNK_CONFIG[key]
    chunks = []
    for i, (cfg, dim) in enumerate(zip(config, original_shape)):
        if cfg is None:
            chunks.append(dim)
        else:
            chunks.append(min(cfg, dim))

    return tuple(chunks)


def open_zarr_store(path, mode='r'):
    """Open a zarr store, handling both directory and ZIP formats."""
    path = Path(path)

    if path.is_file() and is_zipfile(path):
        # ZIP store
        store = zarr.ZipStore(path, mode=mode)
        return zarr.open(store, mode=mode)
    else:
        # Directory store
        return zarr.open(path, mode=mode)


def copy_group_recursive(input_group, output_group, path_prefix=""):
    """Recursively copy zarr groups and arrays, rechunking arrays."""
    # Copy group attributes
    if hasattr(input_group, 'attrs'):
        output_group.attrs.update(dict(input_group.attrs))

    # Iterate over all items in the group
    for key in input_group.keys():
        item = input_group[key]
        current_path = f"{path_prefix}/{key}" if path_prefix else key

        if isinstance(item, zarr.Group):
            # Create subgroup and recurse
            subgroup = output_group.create_group(key)
            copy_group_recursive(item, subgroup, current_path)

        elif isinstance(item, zarr.Array):
            # Get target chunks
            target_chunks = get_target_chunks(key, item.shape)

            # Create rechunked array
            output_array = output_group.create_dataset(
                key,
                shape=item.shape,
                chunks=target_chunks,
                dtype=item.dtype,
                compressor=item.compressor,
                fill_value=item.fill_value,
            )

            # Copy data
            output_array[:] = item[:]

            # Copy attributes
            if hasattr(item, 'attrs'):
                output_array.attrs.update(dict(item.attrs))


def rechunk_zarr_file(input_path, output_path, overwrite=False):
    """Rechunk a single zarr file (supports both ZIP and directory stores)."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Check if output exists
    if output_path.exists():
        if overwrite:
            if output_path.is_file():
                output_path.unlink()
            else:
                shutil.rmtree(output_path)
        else:
            print(f"  Skipping {output_path.name} (already exists)")
            return False

    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Open input (auto-detect ZIP or directory)
    input_store = open_zarr_store(input_path, mode='r')

    # Create output as ZIP store (more portable, single file)
    output_zip_store = zarr.ZipStore(output_path, mode='w')
    output_store = zarr.open(output_zip_store, mode='w')

    # Recursively copy all groups and arrays
    copy_group_recursive(input_store, output_store)

    # Close the ZIP store
    output_zip_store.close()

    return True


def rechunk_dataset(dataset_file, output_dir, overwrite=False, limit=None):
    """Rechunk all zarr files in a dataset."""
    dataset_file = Path(dataset_file)
    output_dir = Path(output_dir)

    # Read dataset paths
    with open(dataset_file) as f:
        paths = ast.literal_eval(f.read())

    if limit:
        paths = paths[:limit]

    print(f"Rechunking {len(paths)} zarr files")
    print(f"Output directory: {output_dir}")
    print()

    output_dir.mkdir(parents=True, exist_ok=True)

    rechunked_paths = []
    skipped = 0
    failed = 0

    for rel_path in tqdm(paths, desc="Rechunking"):
        input_path = Path(rel_path)
        if not input_path.exists():
            print(f"  Warning: {input_path} not found, skipping")
            failed += 1
            continue

        # Preserve directory structure
        rel_to_data = input_path.relative_to('data')
        output_path = output_dir / rel_to_data

        # Create parent directory
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Rechunk
        try:
            result = rechunk_zarr_file(input_path, output_path, overwrite=overwrite)
            if result:
                rechunked_paths.append(str(output_path))
            else:
                rechunked_paths.append(str(output_path))  # Already exists
                skipped += 1
        except Exception as e:
            print(f"  Error rechunking {input_path.name}: {e}")
            failed += 1

    # Save new dataset list
    output_dataset_file = output_dir / dataset_file.name
    output_dataset_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_dataset_file, 'w') as f:
        f.write(str(rechunked_paths))

    print()
    print("=" * 80)
    print("RECHUNKING COMPLETE")
    print("=" * 80)
    print(f"Total files: {len(paths)}")
    print(f"Rechunked: {len(rechunked_paths) - skipped}")
    print(f"Skipped (already exist): {skipped}")
    print(f"Failed: {failed}")
    print()
    print(f"New dataset file: {output_dataset_file}")
    print()
    print("Update your training config to use:")
    print(f"  {output_dataset_file}")


def main():
    parser = argparse.ArgumentParser(description="Rechunk zarr dataset files")
    parser.add_argument(
        "dataset_file",
        type=Path,
        help="Path to dataset file (e.g., data/flat/test_dataset_v1/dataset_good.txt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/rechunked"),
        help="Output directory for rechunked files (default: data/rechunked)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing rechunked files",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit number of files to rechunk (for testing)",
    )

    args = parser.parse_args()

    rechunk_dataset(args.dataset_file, args.output_dir, args.overwrite, args.limit)


if __name__ == "__main__":
    main()
