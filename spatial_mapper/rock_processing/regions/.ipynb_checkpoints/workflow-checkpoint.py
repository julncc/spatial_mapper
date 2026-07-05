import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from typing import Optional, Tuple
from pathlib import Path

# package imports
import spatial_mapper.rock_processing.regions.core as core
import spatial_mapper.rock_processing.regions.io as io
from spatial_mapper.rock_processing.regions.config import RegionsConfig
from spatial_mapper.utils.enums import Config as EnumConfig

def retrieve_regions_of_interest(config_path: str) -> pd.DataFrame:
    cfg = RegionsConfig.from_json(config_path)
    
    if cfg.execution.debug:
        print('Loading data...', flush=True)

    # 1. Load Data
    volume = io.load_volume_and_metadata(cfg.files.nc_filename, cfg.files.field_name)
    basename = os.path.basename(cfg.files.nc_filename)
    
    # 2. Determine Processing Parameters
    sample_resolution = io.extract_resolution_from_filename(
        cfg.files.nc_filename, 
        cfg.execution.resolution_idx, 
        cfg.execution.suffix_pos_idx
    )

    z_ini, z_fin = io.determine_z_limits(
        basename, 
        volume.shape[0], 
        cfg.files.cuts_filename, 
        cfg.execution.hard_z_cut
    )

    # Adjust contrast
    avg, std = np.mean(volume), np.std(volume)
    volume = np.clip(volume, avg - 3*std, avg + 3*std)

    # 3. Select Slices
    if cfg.execution.n_slices:
        selected_slices = np.linspace(z_ini, z_fin, cfg.execution.n_slices, endpoint=True, dtype=int)
    else:
        selected_slices = [int(volume.shape[0] // 2)]

    # Prepare data for parallel execution (copying slices to avoid memory contention issues usually good practice)
    slices_to_process = [
        (slice_idx, volume[slice_idx, :, :].copy()) 
            for slice_idx in selected_slices
    ]

    if cfg.execution.debug:
        print(f'Volume size: {volume.shape}')
        print(f'Slice shape: {slices_to_process[0][1].shape}')
        print(f'Performing detection on {len(selected_slices)} slices.')
        print(f'Radii to detect: {cfg.detection.possible_radii_mm}')
        print(f'Number of slices to process {len(slices_to_process)}')

    # 4. Parallel Execution
    regions_info_list = Parallel(n_jobs=cfg.execution.n_jobs)(
        delayed(core.process_slice_detection)(
            basename,
            slice_data,
            slice_idx,
            sample_resolution,
            radius,
            idx,
            cfg.detection
        )
        for idx, radius in enumerate(cfg.detection.possible_radii_mm) 
            for (slice_idx, slice_data) in slices_to_process
    )

    # 5. Result Aggregation & Post-Processing
    full_frame = pd.DataFrame(regions_info_list, columns=EnumConfig.DEFAULT_COLUMNS_NAMES)
    full_frame = full_frame.sort_values(['region', 'slice'])

    # Apply safety margin to the output CSV if requested
    if cfg.execution.safety_margin != 0:
        full_frame = core.apply_safety_margin(full_frame, cfg.execution.safety_margin)

    # 6. Save
    io.save_regions_csv(
        full_frame,
        str(Path(cfg.files.output_folder["base_folder"]).joinpath(cfg.files.output_folder["region_subfolder"])),
        basename
    )
    
    return full_frame

def generate_regions_of_interest(volume_shape: Tuple[int, int, int], regions_df: Optional[pd.DataFrame], safety_margin: int = 0) -> np.ndarray:
    """
    Generates a 3D labeled mask based on the regions DataFrame.
    """
    # 1. Interpolate
    interpolated_regions = core.interpolate_regions_linear(
        regions_df, np.arange(volume_shape[0])
    )

    # Check data integrity
    unique_slices = len(np.unique(regions_df['slice']))
    if len(regions_df) != unique_slices * EnumConfig.EXPECTED_NUMBER_OF_CIRCLES:
        raise ValueError(f'The provided frame does not have the required number of regions: {EnumConfig.EXPECTED_NUMBER_OF_CIRCLES}')
    
    # 2. Apply Safety Margin (for mask generation)
    if safety_margin:
        interpolated_regions = core.apply_safety_margin(interpolated_regions, safety_margin)

    # 3. Build 3D Mask
    masked_volume = np.zeros(volume_shape, dtype=np.uint8)
    H, W = volume_shape[1:]
    yy, xx = np.indices((H, W))

    # Iterate slices (Sequential usually fine here as vectorization is on the 2D grid)
    for slice_idx in range(masked_volume.shape[0]):
        slice_info = interpolated_regions[interpolated_regions['slice'] == slice_idx]
        
        # Rock
        rock_row = slice_info.loc[slice_info["region"].eq(0)].iloc[0]
        rock_mask = core.create_circular_mask(yy, xx, rock_row["center_y"], rock_row["center_x"], rock_row['radii'])
        masked_volume[slice_idx, rock_mask] = 1

        # Rings
        for (inner_reg, outer_reg, label) in [(1, 2, 2), (3, 4, 3), (5, 6, 4)]:
            inner = slice_info.loc[slice_info["region"].eq(inner_reg)]
            outer = slice_info.loc[slice_info["region"].eq(outer_reg)]
            irow = inner.iloc[0]
            orow = outer.iloc[0]
            outer_m = core.create_circular_mask(yy, xx, orow["center_y"], orow["center_x"], orow['radii'])
            inner_m = core.create_circular_mask(yy, xx, irow["center_y"], irow["center_x"], irow['radii'])
            
            # Ring logic: Outer AND NOT Inner
            masked_volume[slice_idx, outer_m & (~inner_m)] = label
    return masked_volume

def calculate_standard_statistics(config_path: str, regions_info: pd.DataFrame) -> dict:
    cfg = RegionsConfig.from_json(config_path)
    volume = io.load_volume_and_metadata(cfg.files.nc_filename, cfg.files.field_name)
    bins = np.linspace(0, 2**16 -1, cfg.execution.bins)

    basename = Path(cfg.files.nc_filename).stem
    statistics = {basename:{}}
    regions = generate_regions_of_interest(volume.shape, regions_info)

    for region_idx, _ in enumerate(EnumConfig.DEFAULT_REGIONS_NAMES):
        mask = np.where(regions == region_idx + 1, True, False)
        selected_region = volume[mask].flatten()
        hist, _ = np.histogram(selected_region, bins = bins)
        mode_idx = np.argmax(hist)
        statistics[basename][region_idx] = dict(
            mean = np.mean(selected_region),
            std = np.std(selected_region, ddof = 1),
            mode = (bins[mode_idx + 0] + bins[mode_idx + 1])/2,
            hist = hist,
            bins = bins,
        )
    return statistics
