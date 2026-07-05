import pathlib
import xarray as xr
import numpy as np

# package imports
import spatial_mapper.utils.enums as enums

def convert_raw_to_numpy_array(
    filename: pathlib.Path,
    z: int,
    x: int,
    y: int,
    dtype: np.dtype = enums.Config.DEFAULT_NUMERIC_RESOLUTION, 
) -> np.ndarray:
    count = z * x * y
    with open(filename, 'rb') as f:
        data = np.fromfile(f, dtype = dtype)
    if data.size != count:
        raise ValueError(
            f"File {filename} contains {data.size} elements, "
            f"but expected {count} elements for shape ({z}, {x}, {y})."
        )
    return data.reshape((z, x, y))

def convert_numpy_to_netcdf(
    data: np.ndarray,
    filename: pathlib.Path,
    z: int,
    x: int,
    y: int,
    dtype: np.dtype = enums.Config.DEFAULT_NUMERIC_RESOLUTION,
    field_name: str = enums.Config.DEFAULT_FIELD_NAME,
) -> None:
    ds = xr.DataArray(
        data,
        dims = ['z', 'x', 'y'],
        coords = {
            'z': np.arange(z),
            'x': np.arange(x),
            'y': np.arange(y)
        },
        name = field_name
    )
    ds.to_netcdf(filename.with_suffix('.nc'))
    ds.close()

def convert_raw_to_netcdf(
    filename: pathlib.Path,
    z: int,
    x: int,
    y: int,
    dtype: np.dtype = enums.Config.DEFAULT_NUMERIC_RESOLUTION,
    field_name: str = enums.Config.DEFAULT_FIELD_NAME,
) -> None:
    data = convert_raw_to_numpy_array(filename, z, x, y, dtype)
    ds = xr.DataArray(
        data,
        dims = ['z', 'x', 'y'],
        coords = {
            'z': np.arange(z),
            'x': np.arange(x),
            'y': np.arange(y)
        },
        name = field_name
    )
    ds.to_netcdf(filename.with_suffix('.nc'))
    ds.close()

def convert_netcdf_to_raw(
    filename: pathlib.Path,
    field_name: str = enums.Config.DEFAULT_FIELD_NAME,
) -> str:
    with xr.open_dataset(filename) as ds:
        data = np.array(ds[field_name])
        raw_filename = filename.parent / \
            f'{filename.stem}_z_{data.shape[0]}_x_{data.shape[1]}_y_{data.shape[2]}_dtype_{data.dtype}.raw'
        with open(raw_filename, 'wb') as f:
            data.tofile(f)
    return raw_filename 