#!/usr/bin/env python3
"""Generate dataset paths file from specified folders."""

import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Generate dataset paths file")
    parser.add_argument("folders", nargs="+", help="Folder names to include")
    parser.add_argument("--output", "-o", required=True, help="Output name")
    parser.add_argument("--base-dir", required=True, help="Base directory")
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir).expanduser().resolve()
    project_root = Path.cwd().resolve()

    good_files = []
    bad_files = []

    for folder in args.folders:
        folder_path = base_dir / folder

        if not folder_path.exists():
            print(f"Skipping {folder}: does not exist")
            continue

        for success_file in sorted(folder_path.glob("*_reconstructed_success.zarr")):
            rel_path = success_file.relative_to(project_root)
            good_files.append(str(rel_path))

            bad_file = success_file.parent / success_file.name.replace(
                "_reconstructed_success", "_original_failed"
            )
            if bad_file.exists():
                bad_rel_path = bad_file.relative_to(project_root)
                bad_files.append(str(bad_rel_path))
    
    output_dir = base_dir / args.output
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / "dataset_good.txt", "w") as f:
        f.write(str(good_files))
    
    with open(output_dir / "dataset_bad.txt", "w") as f:
        f.write(str(bad_files))

    print(f"Good files: {len(good_files)}")
    print(f"Bad files: {len(bad_files)}")
    print(f"Saved to: {output_dir}")

if __name__ == "__main__":
    main()