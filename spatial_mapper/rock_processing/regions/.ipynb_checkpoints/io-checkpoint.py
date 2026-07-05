import os
import pandas as pd
import numpy as np
from typing import Optional, Tuple, List, Union

from spatial_mapper.io.nc import read_nc
from spatial_mapper.utils.enums import Config as EnumConfig

def extract_resolution_from_filename(
    filename: str, 
    resolution_idx: int, 
    suffix_pos_idx: int
) -> float:
    basename = os.path.basename(filename).split('.')[0]
    try:
        res_str = basename.split('_')[resolution_idx][:suffix_pos_idx]
        return float(res_str) * 10**(-3)
    except (IndexError, ValueError) as e:
        raise ValueError(f"Could not parse resolution from {basename}. Check format or indices.") from e

def determine_z_limits(
    basename: str, 
    total_slices: int, 
    cuts_file_path: Optional[str] = None, 
    hard_z_cut: Optional[Union[List[int], float]] = None
) -> Tuple[int, int]:
    
    z_ini = 0
    z_fin = total_slices - 1
    
    if cuts_file_path:
        cuts_df = pd.read_pickle(cuts_file_path) if cuts_file_path.endswith('.p') else pd.read_csv(cuts_file_path, sep=';')
        clean_name = basename[:-3] 
        row = cuts_df[cuts_df['name'] == clean_name]
        if not row.empty:
            z_ini, z_fin = row[['z_ini','z_fin']].iloc[0]
            
    elif hard_z_cut:
        if isinstance(hard_z_cut, list):
            z_ini = hard_z_cut[0]
            z_fin = hard_z_cut[1]
        else:
            cut = int((total_slices * hard_z_cut)/100)
            z_ini = cut
            z_fin = z_fin - cut
            
    return int(z_ini), int(z_fin)

def load_volume_and_metadata(
    nc_filename: str,
    field_name: str
) -> np.ndarray:
    return read_nc(nc_filename, field_name=field_name)

def save_regions_csv(df: pd.DataFrame, folder: str, basename: str):
    filepath = os.path.join(folder, basename[:-2] + 'csv')
    df.to_csv(filepath, sep=';')
    print(f"Saved regions to {filepath}")
