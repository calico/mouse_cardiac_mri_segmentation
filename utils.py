from typing import Any, Dict

import torch
import json
import numpy as np
from munch import Munch
import yaml


def get_device() -> torch.device:
    """
    Returns the first gpu device if available, else cpu.
    """
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def safe_parse_dict_mandatory(
    params: Dict[str, Any], key: str, default: Any = None
) -> Any:
    """
    Ensures that key is present in params dict, if not raises custom exception.
    """

    if key not in params:
        if default is None:
            raise KeyError(
                "the configuration is missing {} and has no defaults, this key is mandatory".format(
                    key
                )
            )
        else:
            return default

    return params[key]


def parse_config_file(config_file: str) -> Dict[str, Any]:
    """
    Parses config yaml file.

    Returns:
        Dict containing the configs as key_value pairs.
    """

    with open(config_file, "r") as fp:
        configs = yaml.load(fp, Loader=yaml.FullLoader)

    if "root" not in configs:
        raise KeyError("invalid config file specification, root not present")

    return Munch.fromDict(configs["root"])


def parse_and_merge_configs(
    config_file: str, config_keys_and_defaults: Dict[str, Any]
) -> Munch:
    """
    Loads and parses the configs file.
    If some config keys aren't present, fills them with the defaults.
    Args:
        config_file: file_system path to config file

    Returns:
        config object
    """
    parsed_config_file = parse_config_file(config_file)

    final_configs = {}
    for key, default in config_keys_and_defaults.items():
        val = safe_parse_dict_mandatory(parsed_config_file, key, default)
        final_configs[key] = val

    return Munch.fromDict(final_configs)  # Munchify recursively


class NumPyJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NumPyJSONEncoder, self).default(obj)


def parse_and_merge_configs(
    config_file: str, config_keys_and_defaults: Dict[str, Any]
) -> Munch:
    """
    Loads and parses the configs file.
    If some config keys aren't present, fills them with the defaults.
    Args:
        config_file: file_system path to config file

    Returns:
        config object
    """
    parsed_config_file = parse_config_file(config_file)

    final_configs = {}
    for key, default in config_keys_and_defaults.items():
        val = safe_parse_dict_mandatory(parsed_config_file, key, default)
        final_configs[key] = val

    return Munch.fromDict(final_configs)  # Munchify recursively


def load_model_from_checkpoint(
    checkpoint_path: str,
    model_architecture: str,
    model_parameters: Dict,
    device: torch.device,
) -> torch.nn.Module:
    """
    Load a PyTorch model directly from a checkpoint file.

    Args:
        checkpoint_path: Path to the .pth or .pt checkpoint file
        model_architecture: Python module path to the model class (e.g., "cardiac_mri.unet2d.model.UNet2D")
        model_parameters: Dictionary of parameters to initialize the model
        device: Device to load the model on

    Returns:
        Loaded model in eval mode
    """
    # Dynamically import the model class
    module_path, class_name = model_architecture.rsplit(".", 1)
    module = __import__(module_path, fromlist=[class_name])
    model_class = getattr(module, class_name)

    # Initialize the model
    model = model_class(**model_parameters)

    # Load the checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Remove 'model.' if present (from Lightning)
    state_dict = {k.replace("model.", ""): v for k, v in state_dict.items()}

    # Load the state dict
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model
