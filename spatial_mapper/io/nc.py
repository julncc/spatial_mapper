import xarray as xr
import numpy as np

# for better documentation
from typing import Optional, List, Tuple

# package imports
from spatial_mapper.utils.enums import Config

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
