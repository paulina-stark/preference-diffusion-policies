"""Evaluate benchmark results from JSON files using click."""

import json
from pathlib import Path

import click


def load_data(file_path: Path) -> list[dict]:
    """Load JSON data and handle errors."""
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        click.echo(f"Error: File not found at {file_path}")
        return []
    except json.JSONDecodeError:
        click.echo(f"Error: Could not decode JSON from {file_path}")
        return []
    return data if data else []


def evaluate_data(data: list[dict], file_name: str) -> None:
    """Compute and print evaluation metrics for benchmark data."""
    total = len(data)
    if total == 0:
        click.echo(f"\nResults for {file_name}:")
        click.echo("  No samples found.")
        click.echo("-" * 40)
        return

    # Track indices for each event
    target_grasps_indices = [i for i, d in enumerate(data) if d.get("contact_target_peduncle", False)]
    wrong_grasps_indices = [i for i, d in enumerate(data) if d.get("contact_other_peduncle", False)]
    overlaps_indices = [i for i, d in enumerate(data) if d.get("contact_target_peduncle", False) and d.get("contact_other_peduncle", False)]
    crate_success_indices = [i for i, d in enumerate(data) if d.get("peduncle_in_crate", False)]
    correct_success_indices = [i for i, d in enumerate(data) if d.get("contact_target_peduncle", False) and d.get("peduncle_in_crate", False)]

    target_grasps = len(target_grasps_indices)
    wrong_grasps = len(wrong_grasps_indices)
    overlaps = len(overlaps_indices)
    crate_success = len(crate_success_indices)
    correct_success = len(correct_success_indices)

    click.echo(f"\nResults for {file_name}:")
    click.echo(f"  Target peduncle grasped: {target_grasps / total * 100:.2f}% ({target_grasps}/{total})")
    click.echo(f"    Benchmarks: {target_grasps_indices}")
    click.echo(f"  Wrong peduncle grasped: {wrong_grasps / total * 100:.2f}% ({wrong_grasps}/{total})")
    click.echo(f"    Benchmarks: {wrong_grasps_indices}")
    click.echo(f"  (Overlaps: both target and wrong peduncle grasped in {overlaps} cases)")
    click.echo(f"    Benchmarks: {overlaps_indices}\n")
    click.echo(f"  Peduncle placed in crate: {crate_success / total * 100:.2f}% ({crate_success}/{total})")
    click.echo(f"    Benchmarks: {crate_success_indices}")
    click.echo(f"  (Out of the {target_grasps} correct grasps, {correct_success} led to successful placement)")
    click.echo(f"    Benchmarks: {correct_success_indices}")
    click.echo("-" * 40)


@click.command()
@click.argument("files", type=click.Path(exists=True), nargs=-1, required=True)
def main(files):
    """Evaluate benchmark results from one or more JSON FILES."""
    for file_path in files:
        path = Path(file_path)
        data = load_data(path)
        evaluate_data(data, path.stem)


if __name__ == "__main__":
    main()
