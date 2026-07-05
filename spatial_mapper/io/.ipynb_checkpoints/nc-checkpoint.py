import xarray as xr
import numpy as np

# for interface programming
from abc import ABC, abstractmethod

# for path handling
from pathlib import Path

# for better documentation
from typing import Optional, List, Tuple

# package imports
from spatial_mapper.utils.enums import Config

logger = logging.getLogger(__name__)

def read_nc(
    filename: str,
    field_name: str = Config.DEFAULT_FIELD_NAME,
    n_slices: Optional[int] = None,
    read_region: Optional[List[Tuple[int, int]]] = None
) -> np.ndarray:
    with xr.open_dataset(filename) as ds:
        if n_slices is not None and read_region is not None:
            raise ValueError("Specify either `n_slices` or `read_region`, not both.")
        
        with xr.open_dataset(filename) as ds:
            info = ds[field_name]
            z_slices = info.shape[0]

            if n_slices is not None:
                if n_slices > z_slices:
                    raise ValueError(
                        f"Requested {n_slices} slices, but the file contains only {z_slices} slices."
                    )
                step = max(1, z_slices // n_slices)
                data = info[::step][:n_slices]
            elif read_region is not None:
                if len(read_region) != 3:
                    raise ValueError("The parameter `read_region` must be a list of three (start, end) tuples.")
                index = tuple(slice(start, end) for start, end in read_region)
                data = info[index]
            else:
                # Read entire array
                data = info[:]
    return np.array(data)


    import xarray as xr
import numpy as np
import pickle
import logging
from abc import ABC, abstractmethod
from typing import Optional, List, Tuple, Any
from pathlib import Path

# package imports
# Assuming this exists in your environment, otherwise mock it or remove the default
try:
    from spatial_mapper.utils.enums import Config
    
except ImportError:
    DEFAULT_FIELD = 'data'

logger = logging.getLogger(__name__)

# --- 1. Your Specific Low-Level Implementation ---

def read_nc(
    filename: str,
    field_name: str = DEFAULT_FIELD,
    n_slices: Optional[int] = None,
    read_region: Optional[List[Tuple[int, int]]] = None
) -> np.ndarray:
    """
    Reads a NetCDF file using xarray.
    """
    # Check for conflicting arguments
    if n_slices is not None and read_region is not None:
        raise ValueError("Specify either `n_slices` or `read_region`, not both.")
    
    try:
        with xr.open_dataset(filename) as ds:
            # Check if field exists
            if field_name not in ds:
                raise KeyError(f"Field '{field_name}' not found in {filename}. Available: {list(ds.keys())}")
            
            info = ds[field_name]
            
            # Logic for slicing
            if n_slices is not None:
                z_slices = info.shape[0]
                if n_slices > z_slices:
                    raise ValueError(f"Requested {n_slices} slices, but file has only {z_slices}.")
                step = max(1, z_slices // n_slices)
                data = info[::step][:n_slices]
            
            elif read_region is not None:
                if len(read_region) != 3:
                    raise ValueError("`read_region` must be a list of three (start, end) tuples.")
                index = tuple(slice(start, end) for start, end in read_region)
                data = info[index]
            
            else:
                # Read entire array
                data = info[:]
            
            return np.array(data)
            
    except FileNotFoundError:
        logger.error(f"File not found: {filename}")
        raise
    except Exception as e:
        logger.error(f"Error reading {filename}: {e}")
        raise

# --- 2. High-Level Abstractions (For Dependency Injection) ---

class VolumeLoader(ABC):
    """Abstract interface for loading volumes and metadata."""
    
    @abstractmethod
    def load_volume(self, path: str, **kwargs) -> np.ndarray:
        pass

    @abstractmethod
    def load_metadata(self, regions_path: str, stats_path: str) -> Tuple[dict, dict]:
        pass

    @abstractmethod
    def generate_mask(self, volume_shape: Tuple, region_info: Any, margin: int = 0) -> np.ndarray:
        pass

class NCVolumeLoader(VolumeLoader):
    """Concrete implementation using the standalone read_nc function."""
    
    def __init__(self):
        # Import here to avoid circular dependencies if this file grows
        try:
            from spatial_mapper.rock_processing.regions import generate_regions_of_interest
            from spatial_mapper.utils.enums import Config
            self._gen_regions = generate_regions_of_interest
            self._rock_code = Config.RegionCode.ROCK
        except ImportError:
            logger.warning("spatial_mapper package not found. Mask generation may fail.")
            self._gen_regions = None

    def load_volume(self, path: str, **kwargs) -> np.ndarray:
        # Delegates to your function
        return read_nc(path, **kwargs)

    def load_metadata(self, regions_path: str, stats_path: str) -> Tuple[dict, dict]:
        with open(regions_path, 'rb') as f:
            regions = pickle.load(f)
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
        return regions, stats

    def generate_mask(self, volume_shape: Tuple, region_info: Any, margin: int = 0) -> np.ndarray:
        if not self._gen_regions:
            raise ImportError("Cannot generate mask: spatial_mapper not installed.")
            
        # +1 because regions usually start at 1 in the enums/generation
        vol_regions = self._gen_regions(volume_shape, region_info, margin)
        return vol_regions == (self._rock_code + 1)
