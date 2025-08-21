"""Script to run a training job on a cluster."""

import os
import sys

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)

import cluster_utils
import hydra
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

from collections.abc import MutableMapping


def _flatten(dictionary, parent_key="", separator="_"):
    items = []
    for key, value in dictionary.items():
        new_key = parent_key + separator + key if parent_key else key
        if isinstance(value, MutableMapping):
            items.extend(_flatten(value, new_key, separator=separator).items())
        else:
            items.append((new_key, value))
    return dict(items)


@cluster_utils.cluster_main
def main(**params):
    """Main function to run the training job on a cluster."""
    overrides = [
        key.removesuffix(".null") + "=" + str(value)
        for key, value in _flatten(params["overrides"], separator=".").items()
    ]
    overrides.append("hydra.run.dir=" + params["working_dir"])
    overrides.append("hydra.runtime.output_dir=" + params["working_dir"])

    hydra.initialize(version_base=None, config_path=params["config_path"])
    cfg = hydra.compose(config_name=params["config_name"], overrides=overrides, return_hydra_config=True)

    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    HydraConfig.instance().set_config(cfg)

    os.makedirs(cfg.hydra.run.dir, exist_ok=True)

    with open(os.path.join(cfg.hydra.run.dir, "hydra_config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

    return {}


if __name__ == "__main__":
    main()
