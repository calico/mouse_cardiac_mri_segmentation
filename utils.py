from typing import Any, Dict

import torch
import json
import numpy as np
from munch import Munch
import yaml

import torchio as tio
import skimage.exposure


def get_device() -> torch.device:
    """
    Returns the first gpu device if available, else cpu.
    """
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def safe_parse_dict_mandatory(params: Dict[str, Any], key: str, default: Any = None) -> Any:
    """
    Ensures that key is present in params dict, if not raises custom exception.
    """

    if key not in params:
        if default is None:
            raise KeyError("the configuration is missing {} and has no defaults, this key is mandatory".format(key))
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


def parse_and_merge_configs(config_file: str, config_keys_and_defaults: Dict[str, Any]) -> Munch:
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


def get_intensity_transforms(norm_params: Munch) -> tio.Compose:
    """
    Parse config to determine intensity transforms.
    This should be applied in the same way for both training and inference.

    Args:
        norm_params: config containing some subset of these keys:
            inp_range: (float, float)
            out_range: (float, float)
            z_normalize: bool
            equalize_histogram: bool

    Returns:
        composed intensity transform
    """
    transforms = []
    if norm_params.out_range is not None:
        # rescale intensity range
        # if no input range specified, will use full dynamic range
        in_min_max = tuple(norm_params.inp_range) if norm_params.inp_range is not None else None
        out_min_max = tuple(norm_params.out_range)
        transforms.append(tio.RescaleIntensity(in_min_max=in_min_max, out_min_max=out_min_max))
    if norm_params.z_normalize:
        # subtract mean, divide stddev
        transforms.append(tio.ZNormalization())
    if norm_params.equalize_histogram:
        def equalize_func(x):
            return torch.from_numpy(skimage.exposure.equalize_hist(x.numpy()))
        equalizer = tio.Lambda(equalize_func, types_to_apply=[tio.INTENSITY])
        transforms.append(equalizer)
    return tio.Compose(transforms)