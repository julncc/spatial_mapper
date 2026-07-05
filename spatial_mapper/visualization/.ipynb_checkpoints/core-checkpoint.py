import numpy as np
import pandas as pd
from typing import Tuple, List, Optional, Union

# Package imports
from spatial_mapper.rock_processing.regions.workflow import generate_regions_of_interest
from spatial_mapper.utils import enums
import spatial_mapper.visualization.config as cfg

def get_center_slices(volume: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns orthogonal slices from the center of the volume (XY, XZ, YZ)."""
    nz, ny, nx = volume.shape
    return (
        volume[nz // 2, :, :],
        volume[:, ny // 2, :],
        volume[:, :, nx // 2]
    )

def get_specific_slice(volume: np.ndarray, axis: int) -> np.ndarray:
    """Extracts a single center slice along the specified axis."""
    nz, ny, nx = volume.shape
    if axis == 0:
        return volume[nz // 2, :, :]
    elif axis == 1:
        return volume[:, ny // 2, :]
    elif axis == 2:
        return volume[:, :, nx // 2]
    else:
        raise ValueError("Axis must be 0 (Z), 1 (Y), or 2 (X).")

def adjust_contrast(data: np.ndarray, n_std: int = 3) -> np.ndarray:
    """Clips data to mean +/- n_std and ensures non-negativity."""
    avg, std = np.mean(data), np.std(data)
    clipped = np.clip(data, avg - n_std * std, avg + n_std * std)
    clipped[clipped < 0] = 0
    return clipped

def generate_region_overlays(
    volume_shape: Tuple[int, ...], 
    regions_info: pd.DataFrame,
    target_axis: Optional[int] = None
) -> Union[List[List[np.ndarray]], List[np.ndarray]]:
    """
    Generates RGB overlays.
    If target_axis is None: Returns list of 3 lists (one per orthogonal view).
    If target_axis is set: Returns list of masks for that specific axis only.
    """
    regions_3d = generate_regions_of_interest(volume_shape, regions_info)
    
    # Determine which slices to process
    if target_axis is not None:
        raw_slices = [get_specific_slice(regions_3d, target_axis)]
    else:
        raw_slices = get_center_slices(regions_3d)
    
    all_overlays = []
    for mask_slice in raw_slices:
        slice_overlays = []
        for i in range(enums.Config.EXPECTED_NUMBER_OF_REGIONS):
            region_mask = (mask_slice == (i + 1))
            if not np.any(region_mask):
                slice_overlays.append(None)
                continue
            
            # Create RGBA
            color = cfg.REGION_COLORS[i % len(cfg.REGION_COLORS)]
            rgba = np.zeros((*mask_slice.shape, 4))
            rgba[..., :3] = color
            rgba[..., 3] = region_mask.astype(float)
            slice_overlays.append(rgba)
        all_overlays.append(slice_overlays)
            
    # Return simpler structure if single axis requested
    if target_axis is not None:
        return all_overlays[0]
    return all_overlays
