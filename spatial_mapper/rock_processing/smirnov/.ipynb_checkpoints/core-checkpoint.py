import numpy as np
from typing import Tuple, Callable, List, Union
from scipy import ndimage
from scipy.stats import wasserstein_distance
from scipy.interpolate import PchipInterpolator

# package imports
import spatial_mapper.utils.enums as EnumConfig
import spatial_mapper.rock_processing.smirnov.io as io

def _get_bins(bins_param: int) -> Tuple[np.ndarray, np.ndarray]:
    if not isinstance(bins_param, int):
        raise AttributeError('Bins should be an integer.')
    rock_bins = np.linspace(-1e-5, 2**16 - 1, bins_param + 1)
    maps_bins = np.linspace(-1e-5, 1, bins_param + 1)
    return rock_bins, maps_bins

def _least_square_interpolation(x: np.ndarray, y: np.ndarray) -> Callable:
    A = np.vstack([x, np.ones_like(x)]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    f = lambda d: m*d + c
    print(f'Least squares found parameters: {m} {c}')
    return f

def _piecewise_linear_interpolation(x: np.ndarray, y: np.ndarray) -> Callable:
    """
    Creates a piecewise linear interpolation function with linear extrapolation.
    """    
    # Ensure inputs are sorted and unique for interpolation
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]

    if np.any(np.diff(xs) == 0):
        raise ValueError("x values must be strictly increasing (no duplicates).")

    # Calculate slopes for extrapolation
    l_slope = (ys[+1] - ys[+0]) / (xs[+1] - xs[+0])
    r_slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])

    def f(d):
        d = np.asarray(d, float)
        # 1. Interpolate for values inside the range
        out = np.interp(d, xs, ys)
        
        # 2. Extrapolate for values outside the range
        mL = d < xs[+0]
        mR = d > xs[-1]
        if mL.any(): 
            out[mL] = ys[+0] + (d[mL] - xs[+0]) * l_slope
        if mR.any(): 
            out[mR] = ys[-1] + (d[mR] - xs[-1]) * r_slope
        return out
        
    return f

def _quadratic_interpolation(x: np.ndarray, y: np.ndarray) -> Callable:
    """
    Fits a curve. Best for CT/X-Ray data to correct beam hardening.
        Requires at least 3 points.
    """
    # Fit a 2nd degree polynomial
    # This captures the non-linear attenuation of X-rays
    coeffs = np.polyfit(x, y, 2)
    
    def model(val):
        # np.polyval evaluates the polynomial at points 'val'
        return np.polyval(coeffs, val)      
    return model

def interpolate_standards(x: np.ndarray, y: np.ndarray, mode: str = 'spline') -> Callable:
    """
    Creates a calibration function based on standard values.
    """
    if mode == 'least_squares':
        print('Applying least square calibration')
        return _least_square_interpolation(x, y)

    elif mode == 'spline':
        print('Applying spline calibration')
        return _piecewise_linear_interpolation(x, y)
    
    elif mode == 'quadratic':
        print('Applying quadratic calibration')
        return _quadratic_interpolation(x, y)

    else:
        raise NotImplementedError(f'{mode} should be either "spline" or "least_squares"')

def enforce_calibration_info(
    stats: dict,
    reference_standard_values: List[int],
    estimation_method: str
):
    to_be_estimated = set(reference_standard_values).difference(stats.keys())
    print(f'To be estimated: {to_be_estimated}')
    if len(to_be_estimated) == 0:
        print('Nothing to estimate... returning')
    if any(needed_estimate not in [EnumConfig.RegionCode.CALCITE, EnumConfig.RegionCode.POROUS] for needed_estimate in to_be_estimated):
        raise AttributeError('Currently we are only estimating calcite/porous.')
    
    if EnumConfig.RegionCode.CALCITE in to_be_estimated:
        print('Estimating calcite value...')
        x = io.get_calibration_standards(stats, [EnumConfig.RegionCode.TEFLON, EnumConfig.RegionCode.ALUMINIUM])
        if estimation_method == 'least_squares':
            print('Using least squares')
            coeffs = np.array([-0.32206626,  1.31394818])
            intercept = 519.991422843168
            estimate = x @ coeffs + intercept
        else:
            raise NotImplementedError()
        print(f'Calcite estimated as : {estimate}')
        stats[EnumConfig.RegionCode.CALCITE] = {'mode':estimate}

    if EnumConfig.RegionCode.POROUS in to_be_estimated:
        print('Estimating porous value...')
        x = io.get_calibration_standards(stats, [EnumConfig.RegionCode.TEFLON, EnumConfig.RegionCode.QUARTZ, EnumConfig.RegionCode.ALUMINIUM])
        if estimation_method == "least_squares":
            print('Using least squares')
            coeffs = np.array([0.84634117, 1.35642614, -1.19401072])
            intercept = 330.07251174934936
            estimate = x @ coeffs + intercept
        else:
            raise NotImplementedError()
        print(f'Porous estimated as : {estimate}')
        stats[EnumConfig.RegionCode.POROUS] = {'mode':estimate}
    return stats

def compute_cdf(hist: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    diff = np.diff(edges)
    cdf = np.cumsum(hist * diff).astype(float)
    if cdf[-1] > 0: 
        cdf /= cdf[-1]
    cdf_final = np.concatenate(([0.0], cdf))
    return cdf_final, edges

def generate_smirnov_data(
    source_hist: np.ndarray,
    target_hist: np.ndarray, 
    source_edges: np.ndarray,
    target_edges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cdf_source, source_locs = compute_cdf(source_hist, source_edges)
    cdf_target, target_locs = compute_cdf(target_hist, target_edges)
    
    # Remove duplicates for interpolation stability
    cdf_target_unique, keep_idx = np.unique(cdf_target, return_index=True)
    target_locs_unique = target_locs[keep_idx]
    return source_locs, cdf_source, cdf_target_unique, target_locs_unique

def apply_aggregated_transform(val: Union[float, np.ndarray], transform_data: dict) -> np.ndarray:
    dry_edges, cdf_dry = transform_data['dry']
    cdf_map_u, map_edges_u = transform_data['map']
    p_func = PchipInterpolator(dry_edges, cdf_dry, extrapolate=True)
    p_val = p_func(val)
    p_val = np.clip(p_val, 0.0, 1.0)
    p_inverted = 1 - p_val
    final_func = PchipInterpolator(cdf_map_u, map_edges_u, extrapolate=True)
    final_val = final_func(p_inverted)
    return final_val

def apply_averaged_transform(val: np.ndarray, transform_data: dict) -> np.ndarray:
    mapper = transform_data['mapper']
    mapper_indices = np.arange(len(mapper))
    return np.interp(val, mapper_indices, mapper)

def apply_multiple_transform(val: np.ndarray, transform_data: dict, bins: int = 65536, sigma_spatial: float = 0., knn: int = 3) -> np.ndarray:
    transform_data = transform_data['mapper']
    val_flat = val.ravel()
    rock_bins, _ = _get_bins(bins)
    hist_val, bin_edges = np.histogram(val_flat, bins = rock_bins)
    hist_val_norm = hist_val / hist_val.sum()
    bin_centers_val = (bin_edges[1:] + bin_edges[:-1]) / 2
    distances = []
    for hist_ref, _, _ in transform_data:
        hist_ref_norm = hist_ref / hist_ref.sum()
        d = wasserstein_distance(
            u_values = bin_centers_val,
            v_values = bin_centers_val,
            u_weights = hist_val_norm,
            v_weights = hist_ref_norm,
        )
        distances.append(d)

    best_indices = np.argsort(distances)[:knn]
    weights = 1.0 / (np.array([distances[i] for i in best_indices]) + 1e-5)
    weights = weights / np.sum(weights)
    print(f'Weights used in interpolation: {weights}')
    final_val = np.zeros_like(val, dtype = np.float64)
    x_grid = np.arange(len(transform_data[0][1]))
    for idx, w in zip(best_indices, weights):
        _, mapper_func, _ = transform_data[idx]
        pred = np.interp(val, x_grid, mapper_func)
        final_val += w * pred
    return final_val

def measure_unconnected_porosity_continuous(porosity_map_3d: np.ndarray) -> dict:
    """
    Measures total, connected, and unconnected porosity from a 3D
    continuous porosity map (values 0-1).
    
    This function correctly uses the 0-1 values for volume calculations.
    
    Args:
        porosity_map_3d: A 3D NumPy array where:
                         -1 = Non-rock (or outside mask)
                          0 = 100% Solid rock
                         >0 = Pore space (value is fractional porosity)
    """
    
    # 1. Define Rock vs. Non-Rock
    # Rock mask includes all voxels >= 0 (solid and pores)
    rock_mask = (porosity_map_3d >= 0)
    
    # 2. Define Pore Geometry (Percolation)
    # Any voxel with *any* porosity (value > 0) is part of the pore network.
    pore_geometry_mask = (porosity_map_3d > 0).astype(int)
    
    # 3. Calculate Total Porosity
    # This is the sum of all porosity fractions within the rock volume.
    total_porosity_volume = np.sum(porosity_map_3d[rock_mask])
    
    # This is the total number of voxels considered "rock"
    total_rock_voxels = np.sum(rock_mask)
    
    if total_rock_voxels == 0:
        raise ValueError("Porosity map contains no rock voxels (all values are -1).")
        
    if total_porosity_volume == 0:
        print("No porosity found.")
        return {
            'total_porosity_pct': 0.0,
            'unconnected_porosity_pct': 0.0,
            'unconnected_fraction': 0.0
        }

    # 4. Find Connectivity (using the binary geometry)
    # Find all separate pore clusters.
    structure = ndimage.generate_binary_structure(3, 3)
    labeled_pores, num_clusters = ndimage.label(pore_geometry_mask, structure=structure)
    
    # 5. Identify Connected Clusters
    # Find clusters touching the top (Z=0) or bottom (Z=-1) faces.
    top_face_labels = labeled_pores[0, :, :]
    bottom_face_labels = labeled_pores[-1, :, :]
    
    connected_labels = np.unique(np.concatenate([top_face_labels, bottom_face_labels]))
    connected_labels = connected_labels[connected_labels > 0] # Remove background label 0

    # 6. Create Masks for Connected vs. Unconnected *Geometry*
    # Binary mask of all voxels belonging to a "connected" cluster
    connected_geometry_mask = np.isin(labeled_pores, connected_labels)
    
    # Binary mask of all pore voxels that are NOT in a connected cluster
    # This is the mask for *unconnected* pores.
    unconnected_geometry_mask = (pore_geometry_mask == 1) & ~connected_geometry_mask

    # 7. Calculate Unconnected Porosity *Volume*
    # Use the *binary unconnected mask* to select values from the
    # *original continuous porosity map*.
    unconnected_porosity_volume = np.sum(porosity_map_3d[unconnected_geometry_mask])

    # 8. Quantify Results
    
    # Total porosity as a % of the rock volum
    total_porosity_pct = (total_porosity_volume / total_rock_voxels) * 100
    
    # Unconnected porosity as a % of the rock volume
    unconnected_porosity_pct = (unconnected_porosity_volume / total_rock_voxels) * 100
    
    # Unconnected fraction (as % of total porosity volume)
    unconnected_fraction = (unconnected_porosity_volume / total_porosity_volume) * 100

    return {
        'total_porosity_pct': total_porosity_pct,
        'unconnected_porosity_pct': unconnected_porosity_pct,
        'unconnected_fraction': unconnected_fraction,
        'total_pore_clusters': num_clusters,
        'connected_clusters': len(connected_labels)
    }
