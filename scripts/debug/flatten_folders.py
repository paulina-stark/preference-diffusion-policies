#!/usr/bin/env python3
"""Flatten nested folders by copying zarr files."""

import argparse
import shutil
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Flatten nested folder structure")
    parser.add_argument("source", help="Source folder path")
    parser.add_argument("--dest", "-d", required=True, help="Destination folder path")
    args = parser.parse_args()
    
    source = Path(args.source).expanduser().resolve()
    dest = Path(args.dest).expanduser().resolve()
    
    if not source.exists():
        print(f"Source {source} does not exist")
        return
    
    # Create destination folder (including parent directories)
    dest.mkdir(parents=True, exist_ok=True)
    
    print(f"Copying from: {source}")
    print(f"          to: {dest}\n")
    
    copied = 0
    for subdir in source.iterdir():
        if not subdir.is_dir():
            continue
        
        for zarr_file in subdir.glob("ep*.zarr"):
            new_path = dest / zarr_file.name
            print(f"Copying: {zarr_file.name}")
            
            # Check if zarr is a directory or file
            if zarr_file.is_dir():
                shutil.copytree(str(zarr_file), str(new_path))
            else:
                shutil.copy2(str(zarr_file), str(new_path))
            
            copied += 1
    
    print(f"\nCopied {copied} files")

if __name__ == "__main__":
    main()