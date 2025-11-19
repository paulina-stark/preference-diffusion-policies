"""Run rollouts with a specified policy and environment."""

import click

from diffuse_tomatoes.runner.rollout_runner import rollout_runner


@click.command()
@click.option("--desired-control-frequency", type=float, default=100.0, help="Control frequency in Hz.")
@click.option("--render-frequency", type=float, default=60.0, help="Render frequency in Hz.")
@click.option(
    "--policy-class",
    type=str,
    default="diffuse_tomatoes.policies.random_policy:RandomPolicy",
    help="Path to the policy class.",
)
@click.option("--policy-config", type=str, default="{}", help="JSON string with policy configuration parameters.")
@click.option(
    "--env-class",
    type=str,
    default="diffuse_tomatoes.envs.Z1TeleopEnv:Z1TeleopEnv",
    help="Path to the environment class.",
)
@click.option("--env-config", type=str, default="{}", help="JSON string with environment configuration parameters.")
@click.option("--device", type=str, default="cpu", help="Device to run the policy on (e.g., 'cpu' or 'cuda').")
@click.option("--render", is_flag=True, default=False, help="Enable rendering of the environment.")
@click.option("--record", is_flag=True, default=False, help="Record the rollout.")
@click.option("--output-path", type=str, default="", help="Path to save the recorded rollout data.")
@click.option(
    "--obs-to-record",
    type=str,
    default=None,
    help="Comma-separated list of observation keys to record. If None, all observations are recorded.",
)
@click.option(
    "--real-time/--no-real-time",
    is_flag=True,
    default=True,
    help="Run in real-time mode if True, otherwise run as fast as possible.",
)
@click.option("--record-video/--no-record-video", is_flag=True, default=False, help="Record videos of rollouts")
@click.option(
    "--run-benchmark", is_flag=True, default=False, help="Run benchmark episodes instead of continuous rollouts."
)
@click.option("--benchmark-results-path", type=str, default=None, help="Path to save benchmark results.")
@click.option(
    "--split-by-success",
    is_flag=True,
    default=False,
    help="Split recorded episodes into successful and failed datasets.",
)
@click.option("--split-output-dir", type=str, default=None, help="Directory to save split datasets.")
def _main(**args):
    """Run rollouts with the specified policy and environment."""
    rollout_runner(**args)


if __name__ == "__main__":
    _main()
