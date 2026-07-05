import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

# Package imports
from spatial_mapper.io.nc import read_nc
from spatial_mapper.rock_processing.regions.workflow import generate_regions_of_interest
from spatial_mapper.rock_processing.regions.core import largest_box_inside_cylinder
from spatial_mapper.utils.enums import Config as EnumConfig

def load_pickle(filepath: str):
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def save_pickle(data: object, filepath: str):
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)

def load_metadata(regions_path: str, stats_path: str) -> Tuple[dict, dict]:
    metadata_regions = load_pickle(regions_path)
    metadata_stats = load_pickle(stats_path)
    return metadata_regions, metadata_stats

def load_and_mask_volume(
    volume_path: str, 
    mask_path: str, 
    region_info: pd.DataFrame, 
    safety_margin: int = 0,
    should_return_mask: bool = False,
    should_infer_mask_from_sample: bool = False,
) -> np.ndarray:
    """
    Loads a NetCDF volume and applies a mask.
        If mask_path is None, it generates a mask from region_info.
        Returns the flattened array of values within the mask.
    """
    volume = read_nc(volume_path).astype(float)
    
    if mask_path:
        if not should_infer_mask_from_sample:
            rock_region = read_nc(mask_path).astype(bool)
        else:
            rock_region_box = largest_box_inside_cylinder(read_nc(mask_path).astype(bool))
            rock_region = np.zeros_like(volume, dtype=bool)
            rock_region[
                rock_region_box['z'][0]:rock_region_box['z'][1], 
                rock_region_box['y'][0]:rock_region_box['y'][1], 
                rock_region_box['x'][0]:rock_region_box['x'][1]
            ] = True
    else:
        # Generate mask dynamically
        volume_region = generate_regions_of_interest(volume.shape, region_info, safety_margin)
        rock_region = volume_region == EnumConfig.RegionCode.ROCK + 1
    if should_return_mask:
        return volume, rock_region
    return volume[rock_region]

def get_calibration_standards(stat_info: dict, reference_standard_values: List[int]) -> np.ndarray:
    """Extracts mode values for Teflon to Aluminium from stats."""
    return np.array([
        stat_info[region_index]['mode']
            for region_index in reference_standard_values
    ])

def get_reference_values(reference_standard_values: List[int]) -> np.ndarray:
    return np.array([
        EnumConfig.RegionMap[region_idx] for region_idx in reference_standard_values
    ])
