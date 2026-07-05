import numpy as np
import pandas as pd
from typing import List, Tuple
from scipy.stats import linregress
from skimage.transform import hough_circle, hough_circle_peaks
from skimage.feature import canny

# Package imports
from spatial_mapper.utils.normalization import normalize

def _largest_rectangle_in_binary(mask2d):
    """
    Find the largest axis-aligned rectangle of 1s in a 2D binary array.

    Returns
    -------
    (y_min, y_max, x_min, x_max)
        Inclusive limits of the rectangle.
    """
    h, w = mask2d.shape
    heights = np.zeros(w, dtype=np.int64)

    best_area = 0
    best_box = None

    for y in range(h):
        heights = heights + mask2d[y].astype(np.int64)
        heights[~mask2d[y]] = 0

        stack = []
        for i in range(w + 1):
            curr_h = heights[i] if i < w else 0

            while stack and heights[stack[-1]] > curr_h:
                top = stack.pop()
                height = heights[top]

                left = stack[-1] + 1 if stack else 0
                right = i - 1
                width = right - left + 1
                area = height * width

                if area > best_area:
                    y_max = y
                    y_min = y - height + 1
                    x_min = left
                    x_max = right

                    best_area = area
                    best_box = (y_min, y_max, x_min, x_max)

            stack.append(i)

    if best_box is None:
        raise ValueError("No rectangle of foreground voxels found.")

    return best_box


def largest_box_inside_cylinder(mask):
    """
    Given a 3D binary mask containing a cylinder aligned with z,
    return the largest axis-aligned rectangular prism fully inside it.

    Parameters
    ----------
    mask : np.ndarray
        3D binary array of shape (Z, Y, X), with cylinder voxels = 1.

    Returns
    -------
    dict
        {
            'z': (z_min, z_max),
            'y': (y_min, y_max),
            'x': (x_min, x_max)
        }
        All limits are inclusive.
    """
    if mask.ndim != 3:
        raise ValueError("Input mask must be 3D")

    mask = mask.astype(bool)

    idx = np.where(mask)
    if idx[0].size == 0:
        raise ValueError("Mask contains no foreground (1) voxels")

    # Full z extent of the cylinder
    z_min, z_max = idx[0].min(), idx[0].max()

    # 2D footprint in (Y, X)
    # Using any foreground along z
    footprint = np.any(mask[z_min:z_max + 1], axis=0)

    y_min, y_max, x_min, x_max = _largest_rectangle_in_binary(footprint)

    return {
        "z": (int(z_min), int(z_max)),
        "y": (int(y_min), int(y_max)),
        "x": (int(x_min), int(x_max)),
    }

def process_slice_detection(
    basename: str,
    slice_data: np.ndarray,
    slice_idx: int,
    sample_resolution: float,
    radius_mm: float,
    region_idx: int,
    det_params: 'DetectionParams',
    debug: bool = True
) -> dict:
    """
    Performs Canny edge detection and Hough circle transform on a single slice.
    """
    # Normalize
    slice_data_normalized = normalize(slice_data)
    if debug:
        print(basename, slice_data.shape, slice_idx, sample_resolution, radius_mm, region_idx, flush = True)
        print(slice_data_normalized.shape, flush = True)

    # Edge Detection
    edges = canny(
        slice_data_normalized,
        sigma = det_params.canny_sigma,
        low_threshold = det_params.canny_low_threshold, high_threshold = det_params.canny_high_threshold,
        use_quantiles = True
    )
    if debug:
        print(edges.shape, flush = True)
    
    # Hough Transform
    low_radii = int(det_params.hough_low_multiplier  * radius_mm / sample_resolution)
    hgh_radii = int(det_params.hough_high_multiplier * radius_mm / sample_resolution)
    radii_range = np.arange(low_radii, hgh_radii, 1)
    if debug:
        print(sample_resolution, low_radii, hgh_radii, det_params.hough_low_multiplier, det_params.hough_high_multiplier, flush = True)
    
    hough_res = hough_circle(edges, radii_range)
    _, cx, cy, radii = hough_circle_peaks(hough_res, radii_range, total_num_peaks = 1)

    return dict(
        filename = basename,
        region = region_idx,
        slice = slice_idx,
        initial_radius_guess = radius_mm,
        center_y = cy[0],
        center_x = cx[0],
        radii = radii[0]
    )

def zero_out_region_pairs(df: pd.DataFrame) -> pd.DataFrame:
    try:
        df_indexed = df.set_index(['slice', 'region'])
    except KeyError:
        print("Error: DataFrame must contain 'slice' and 'region' columns.")
        return df

    radii_wide = df_indexed['radii'].unstack(fill_value=-1)      
    region_pairs = [(1, 2), (3, 4), (5, 6)]
    radii_wide_updated = radii_wide.copy()

    for r1, r2 in region_pairs:
        if r1 in radii_wide.columns and r2 in radii_wide.columns:
            mask = (radii_wide[r1] == 0) | (radii_wide[r2] == 0)
            radii_wide_updated.loc[mask, r1] = 0
            radii_wide_updated.loc[mask, r2] = 0 
            
    radii_long_updated = radii_wide_updated.stack()
    df_indexed.update(radii_long_updated.rename('radii'))
    return df_indexed.reset_index()

def interpolate_regions_linear(
    regions_info: pd.DataFrame, 
    interpolation_xs: np.ndarray
) -> pd.DataFrame:
    """
    Interpolates centers and radii across slices using linear regression.
    """
    regions_info = zero_out_region_pairs(regions_info)
    results = []
    
    for region_idx, group in regions_info.groupby('region'):
        region_dict = {'region': region_idx, 'slice': interpolation_xs}
        fit_data = group[group['radii'] > 0]

        if len(fit_data) >= 2:
            fit_min_slice = fit_data['slice'].min()
            fit_max_slice = fit_data['slice'].max()
            can_fit = True
        else:
            can_fit = False

        for column_to_interpolate in ['center_y', 'center_x', 'radii']:
            if can_fit:
                slope, intercept, _, _, _ = linregress(
                    fit_data['slice'], 
                    fit_data[column_to_interpolate]
                )
                interpolation_ys = slope * interpolation_xs + intercept
                
                # Zero out extrapolation beyond original data bounds
                interpolation_ys[(interpolation_xs < fit_min_slice) | (interpolation_xs > fit_max_slice)] = 0
            else:
                interpolation_ys = np.zeros_like(interpolation_xs)
            region_dict.update({column_to_interpolate: interpolation_ys})
        region_frame = pd.DataFrame(region_dict)
        results.append(region_frame)
    return pd.concat(results, ignore_index=True)

def apply_safety_margin(region_frame: pd.DataFrame, safety_margin: int) -> pd.DataFrame:
    df = region_frame.copy()
    
    # Rock (Region 0) contracts
    df.loc[df['region'] == 0, 'radii'] -= safety_margin
    
    # Rings: Inner expands, Outer contracts
    for inner_region, outer_region in zip([1,3,5], [2,4,6]):
        df.loc[df['region'] == inner_region, 'radii'] += safety_margin
        df.loc[df['region'] == outer_region, 'radii'] -= safety_margin
    return df

def create_circular_mask(yy: np.ndarray, xx: np.ndarray, cy: float, cx: float, r: float) -> np.ndarray:
    """
    Creates a circular mask of radius r centered at (cx, cy) in a 2D grid defined by yy and xx.
    """
    return (yy - float(cy))**2 + (xx - float(cx))**2 <= float(r)**2
