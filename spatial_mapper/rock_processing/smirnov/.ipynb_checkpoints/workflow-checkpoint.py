import logging
import gc
import numpy as np
import joblib
from pathlib import Path
from typing import List, Tuple
from joblib import Parallel, delayed
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

# Internal Modules
import spatial_mapper.rock_processing.smirnov.core as core
import spatial_mapper.rock_processing.smirnov.io as io
import spatial_mapper.utils.enums as EnumConfig
from spatial_mapper.utils.normalization import normalize
from spatial_mapper.rock_processing.smirnov.config import SmirnovConfig
from spatial_mapper.rock_processing.models.sno import bounding_box_3d, inference, model_loader, SnoConfig
from spatial_mapper.rock_processing.models.config import MODEL_PATH


def _process_single_sample(args):
    """
    Worker function to process a single sample in a separate process.
    Returns the necessary data for aggregation or None if skipped/failed.
    """
    (dry_f, map_f, mask_f, cfg, stats_info, regions_info, rock_bins, map_bins) = args
    
    code = Path(dry_f).name.partition('.')[0]
    
    # --- Check Exclusions ---
    if cfg.params.excluded_codes and any(ex in code for ex in cfg.params.excluded_codes):
        print(f'Skipping excluded code: {code}')
        return None

    # --- Check Metadata Existence ---
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return None

    try:
        print(f'Processing: {code}')
        
        # --- 2a. Create Calibration Function ---
        print('Enforcing calibration information availability')
        curr_stats = core.enforce_calibration_info(
            stats_info[code],
            cfg.params.reference_standard_values,
            cfg.params.estimation_method
        )

        print('Getting standards')
        current_sample_standards = io.get_calibration_standards(
            curr_stats,
            cfg.params.reference_standard_values
        )

        print('Interpolating standards')
        print(f'Interpolating from {current_sample_standards} to {io.get_reference_values(cfg.params.reference_standard_values)} using {cfg.params.interpolation_mode}')
        calibration_func = core.interpolate_standards(
            current_sample_standards,
            io.get_reference_values(cfg.params.reference_standard_values),
            mode=cfg.params.interpolation_mode
        )

        # --- 2b. Load Data ---
        print('Loading data')
        dry_data = io.load_and_mask_volume(dry_f, mask_f, regions_info[code])
        map_data = io.load_and_mask_volume(map_f, mask_f, regions_info[code])

        # --- 2c. Apply Calibration ---
        print('Applying calibration')
        calibrated_dry = calibration_func(dry_data)

        # --- 2d. Normalizing Data ---
        print('Normalizing data')
        baseline = EnumConfig.StandardMaterials.POROUS
        upper_limit = EnumConfig.StandardMaterials.CALCITE
        calibrated_dry = np.clip(((calibrated_dry - baseline) / (upper_limit - baseline)) * (2**16-1), 0, (2**16-1))

        # --- 2e. Histogramming ---
        dry_h, dry_e = np.histogram(calibrated_dry, bins=rock_bins)
        map_h, map_e = np.histogram(map_data, bins=map_bins)
        # dry_h = gaussian_filter1d(dry_h.astype(np.float64), sigma=2.0)
        # map_h = gaussian_filter1d(map_h.astype(np.float64), sigma=2.0)

        del dry_data, map_data, calibrated_dry
        gc.collect()

        # --- Return Result based on Aggregation Type ---
        if cfg.params.aggregation_type == 'aggregated':
            # Return histograms and edges
            return ('aggregated', dry_h, map_h, dry_e, map_e)

        elif cfg.params.aggregation_type in ['averaged', 'multiple']:
            _, dry_cdf, map_cdf, map_c = core.generate_smirnov_data(dry_h, map_h, dry_e, map_e)
            inverse_mapper = PchipInterpolator(map_cdf, map_c, extrapolate=True)
            smirnov_mapping = inverse_mapper(1 - dry_cdf)
            
            if cfg.params.aggregation_type == 'averaged':
                return ('averaged', smirnov_mapping)
            else:
                return ('multiple', [dry_h, smirnov_mapping, code])

    except Exception as e:
        print(f"Error processing {code}: {e}")
        return None

def compute_smirnov_transform(config_path: str):
    """
    Generates the transform model (training phase).
    """
    cfg = SmirnovConfig.from_json(config_path)
    
    # 1. Load Global Metadata (Main Process)
    regions_info, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)
    rock_bins, map_bins = core._get_bins(cfg.params.bins)

    # Validate bins for averaged/multiple modes early
    if cfg.params.aggregation_type in ['averaged', 'multiple'] and cfg.params.bins != 65536:
        raise NotImplementedError(f"{cfg.params.aggregation_type} mode requires 65536 bins")

    # Handle Masks list
    mask_files = cfg.files.mask_filenames if cfg.files.mask_filenames else [None] * len(cfg.files.dry_filenames)

    # Prepare arguments for parallel execution
    tasks = []
    for dry_f, map_f, mask_f in zip(cfg.files.dry_filenames, cfg.files.map_filenames, mask_files):
        task_args = (dry_f, map_f, mask_f, cfg, stats_info, regions_info, rock_bins, map_bins)
        tasks.append(task_args)

    # Containers for results
    dry_hists, map_hists = [], []
    mapping_functions = []
    dry_edges_ref, map_edges_ref = None, None

    print(f"Starting parallel processing of {len(tasks)} samples...")
    
    # 2. Iterate Samples (Parallel Execution)
    results = Parallel(n_jobs=-1, backend='loky')(
        delayed(_process_single_sample)(task) for task in tasks
    )

    # 3. Collect Results
    for res in results:
        if res is None:
            continue
            
        mode = res[0]
        
        if mode == 'aggregated':
            _, d_h, m_h, d_e, m_e = res
            dry_hists.append(d_h)
            map_hists.append(m_h)
            # Store edges from the first valid result we see
            if dry_edges_ref is None:
                dry_edges_ref, map_edges_ref = d_e, m_e
                
        elif mode == 'averaged':
            mapping_functions.append(res[1])
            
        elif mode == 'multiple':
            mapping_functions.append(res[1])

    # 4. Finalize and Save
    output_path = Path(cfg.files.output_folder) / f'{cfg.files.transform_filename}_{cfg.params.aggregation_type}_{cfg.params.interpolation_mode}_{cfg.params.estimation_method}.p'

    if cfg.params.aggregation_type == 'aggregated':
        print("Finalizing Aggregated Transform...")
        if not dry_hists:
            print("No valid samples processed.")
            return -1

        sum_dry_hist = np.sum(dry_hists, axis=0)
        sum_map_hist = np.sum(map_hists, axis=0)
        
        d_c, d_cdf, m_cdf, m_c = core.generate_smirnov_data(
            sum_dry_hist, sum_map_hist, dry_edges_ref, map_edges_ref
        )
        
        data_to_save = {'dry': (d_c, d_cdf), 'map': (m_cdf, m_c)}
        io.save_pickle(data_to_save, str(output_path))

    elif cfg.params.aggregation_type == 'averaged':
        print("Finalizing Averaged Transform...")
        if not mapping_functions:
            print("No valid samples processed.")
            return -1
            
        avg_mapping = np.mean(mapping_functions, axis=0)
        io.save_pickle({'mapper': avg_mapping}, str(output_path))

    elif cfg.params.aggregation_type == 'multiple':
        print("Finalizing Multiple Transforms...")
        if not mapping_functions:
            print("No valid samples processed.")
            return -1
            
        io.save_pickle({'mapper': mapping_functions}, str(output_path))

    else:
        raise NotImplementedError("Not implemented yet.")
        
    print(f"Saved to: {output_path}")    

def _get_transform_data(cfg):
    transform_path = Path(cfg.files.output_folder) / f'{cfg.files.transform_filename}_{cfg.params.aggregation_type}_{cfg.params.interpolation_mode}_{cfg.params.estimation_method}.p'
    transform_data = io.load_pickle(str(transform_path))
    return transform_data

def _inference_per_smirnov(cfg):
    # 1. Load Metadata & Transform
    code = Path(cfg.inference.target_sample_filename).name.partition('.')[0]
    regions_info, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)
    transform_data = _get_transform_data(cfg)

    # 2. Build Calibration for 
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return -1
    curr_stats = stats_info[code]
    curr_stats = core.enforce_calibration_info(
        stats_info[code],
        cfg.params.reference_standard_values,
        cfg.params.estimation_method
    )
    current_sample_standards = io.get_calibration_standards(
        curr_stats,
        cfg.params.reference_standard_values
    )

    calibration_func = core.interpolate_standards(
        current_sample_standards,
        io.get_reference_values(cfg.params.reference_standard_values),
        mode=cfg.params.interpolation_mode
    )

    # 3. Load Target Data
    volume_data = io.load_and_mask_volume(
        cfg.inference.target_sample_filename,
        cfg.inference.target_mask_filename,
        regions_info[code],
        safety_margin=cfg.params.safety_margin,
        should_return_mask=False
    )

    # 4. Calibrate
    calibrated_data = calibration_func(volume_data)
    baseline = EnumConfig.StandardMaterials.POROUS
    upper_limit = EnumConfig.StandardMaterials.CALCITE
    calibrated_data = np.clip(((calibrated_data - baseline) / (upper_limit - baseline)) * (2**16-1), 0, (2**16-1))

    # 5. Apply Transform
    if cfg.params.aggregation_type == 'aggregated':
        porosity_map = core.apply_aggregated_transform(calibrated_data, transform_data)
    elif cfg.params.aggregation_type == 'averaged':
        porosity_map = core.apply_averaged_transform(calibrated_data, transform_data)
    elif cfg.params.aggregation_type == 'multiple':
        porosity_map = core.apply_multiple_transform(calibrated_data, transform_data, bins = cfg.params.bins)
    else:
        raise ValueError(f"Unknown aggregation type: {cfg.params.aggregation_type}")

    # 6. Result
    porosity = 100 * np.mean(porosity_map)
    print(f"Computed Porosity for {code}: {porosity:.4f}%")
    return porosity

def _inference_per_linear_interpolation(cfg):
    print('Computing porosity through linear interpolation')
    # 1. Load Metadata & Transform
    code = Path(cfg.inference.target_sample_filename).name.partition('.')[0]
    _, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)

    # 2. Build Calibration for Target
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return -1
    curr_stats = stats_info[code]
    print('Estimating necessary constants')
    curr_stats = core.enforce_calibration_info(
        curr_stats,
        [EnumConfig.RegionCode.POROUS, EnumConfig.RegionCode.CALCITE],
        cfg.params.estimation_method
    )

    # 3. Build interpolation function
    print('Building linear interpolation')
    f = core._least_square_interpolation(
        [curr_stats[EnumConfig.RegionCode.CALCITE]['mode'], curr_stats[EnumConfig.RegionCode.POROUS]['mode']],
        [0,1]
    )
    rock_info = curr_stats[EnumConfig.RegionCode.ROCK]
    rock_hist, rock_bins = rock_info['hist'], rock_info['bins']
    rock_bins = f(rock_bins)
    rock_bins = np.clip(rock_bins, 0, 1)
    bins_centers = (rock_bins[:-1]+rock_bins[1:])/2
    estimated_porosity = np.sum(bins_centers * rock_hist) / np.sum(rock_hist)
    return 100 * estimated_porosity

def _inference_per_calibrated_linear_interpolation(cfg):
    # 1. Load Metadata & Transform
    code = Path(cfg.inference.target_sample_filename).name.partition('.')[0]
    _, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)

    # 2. Build Calibration for Target
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return -1
    curr_stats = stats_info[code]
    curr_stats = core.enforce_calibration_info(
        stats_info[code],
        cfg.params.reference_standard_values,
        cfg.params.estimation_method
    )
    current_sample_standards = io.get_calibration_standards(
        curr_stats,
        cfg.params.reference_standard_values
    )

    calibration_func = core.interpolate_standards(
        current_sample_standards,
        io.get_reference_values(cfg.params.reference_standard_values),
        mode=cfg.params.interpolation_mode
    )

    # 3. Computing porosity
    f = core._least_square_interpolation(
        [EnumConfig.StandardMaterials.CALCITE, EnumConfig.StandardMaterials.POROUS],
        [0,1]
    )
    rock_info = curr_stats[EnumConfig.RegionCode.ROCK]
    rock_hist, rock_bins = rock_info['hist'], rock_info['bins']
    rock_bins = f(calibration_func(rock_bins))
    rock_bins = np.clip(rock_bins, 0, 1)
    bins_centers = (rock_bins[:-1]+rock_bins[1:])/2
    estimated_porosity = np.sum(bins_centers * rock_hist) / np.sum(rock_hist)
    return 100 * estimated_porosity

def _compute_dense_features_2d(image_2d: np.ndarray) -> np.ndarray:
    img = image_2d.astype(np.float32, copy=False)
    f1 = img
    f2 = ndimage.gaussian_filter(img, sigma=1.0)
    f3 = ndimage.gaussian_filter(img, sigma=2.0)
    f4 = ndimage.gaussian_filter(img, sigma=4.0)
    f5 = ndimage.generic_gradient_magnitude(img, ndimage.sobel)
    mean_sq = ndimage.gaussian_filter(img**2, sigma=2.0)
    sq_mean = f3**2
    f6 = np.sqrt(np.maximum(0, mean_sq - sq_mean))
    return np.stack([f1, f2, f3, f4, f5, f6], axis=-1)

def _compute_chunk_features(image_3d_chunk: np.ndarray) -> np.ndarray:
    features = []
    for slice_idx in range(image_3d_chunk.shape[0]):
        features.append(_compute_dense_features_2d(image_3d_chunk[slice_idx]))
    return np.stack(features).reshape(-1,6)

def _worker_predict_chunk(volume_chunk, model):
    depth, h, w = volume_chunk.shape    
    if depth == 0:
        return np.array([], dtype=np.float32)

    X_chunk = _compute_chunk_features(volume_chunk)
    y_pred_flat = model.predict(X_chunk)
    return y_pred_flat.reshape(depth, h, w)

def predict_volume_and_mask(
    volume: np.ndarray, 
    mask: np.ndarray, 
    model_path: Path = None,
    n_jobs: int = -1,
    background_value: float = 0.0
) -> np.ndarray:
    # 1. Load Model
    if model_path is None:
        if hasattr(EnumConfig.ModelPath, 'FINAL_RF_MODEL'):
            model_path = EnumConfig.ModelPath.FINAL_RF_MODEL.path
        else:
            raise ValueError("Model path not provided and FINAL_RF_MODEL not found in Enums.")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    print('Loading model', flush = True)
    model = joblib.load(model_path)
    model.n_jobs = 1
    depth = volume.shape[0]

    # 2. Determine Chunking Strategy
    if n_jobs == -1:
        n_jobs = joblib.cpu_count()
    
    optimal_chunks = n_jobs
    chunk_size = max(10, depth // optimal_chunks)
    
    chunks = []
    for z in range(0, depth, chunk_size):
        z_end = min(z + chunk_size, depth)
        chunks.append(volume[z:z_end])

    print(f"Predicting {depth} slices using {len(chunks)} chunks (Size ~{chunk_size}) on {n_jobs} threads...", flush = True)

    # 3. Parallel Prediction
    predicted_chunks = Parallel(n_jobs=n_jobs, backend='threading', verbose=1)(
        delayed(_worker_predict_chunk)(
            chunk, 
            model
        ) for chunk in chunks
    )
    
    # 4. Stitch Results
    full_prediction_vol = np.concatenate(predicted_chunks, axis=0)
    
    # 5. Apply Mask
    final_masked_volume = np.where(mask, full_prediction_vol, background_value)
    return final_masked_volume

def _inference_per_random_forest(cfg):
    # 1. Load Metadata & Transform
    code = Path(cfg.inference.target_sample_filename).name.partition('.')[0]
    regions_info, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)

    # 2. Build Calibration for 
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return -1
    curr_stats = stats_info[code]
    curr_stats = core.enforce_calibration_info(
        stats_info[code],
        cfg.params.reference_standard_values,
        cfg.params.estimation_method
    )
    current_sample_standards = io.get_calibration_standards(
        curr_stats,
        cfg.params.reference_standard_values
    )

    calibration_func = core.interpolate_standards(
        current_sample_standards,
        io.get_reference_values(cfg.params.reference_standard_values),
        mode=cfg.params.interpolation_mode
    )

    # 3. Load Target Data
    volume_data, mask_data = io.load_and_mask_volume(
        cfg.inference.target_sample_filename,
        cfg.inference.target_mask_filename,
        regions_info[code],
        safety_margin=cfg.params.safety_margin,
        should_return_mask=True
    )

    # 4. Calibrate
    calibrated_data = calibration_func(volume_data)
    calibrated_data = np.clip(calibrated_data, 0, 65535).astype(np.float32)
    prediction = predict_volume_and_mask(calibrated_data, mask_data)
    return 100 * np.mean(prediction[mask_data])

def _inference_per_neural_network(cfg):
    # 1. Load Metadata & Transform
    code = Path(cfg.inference.target_sample_filename).name.partition('.')[0]
    regions_info, stats_info = io.load_metadata(cfg.files.regions_filename, cfg.files.stats_filename)

    # 2. Build Calibration for 
    if code not in stats_info:
        print(f'Sample not found: {code}')
        return -1
    curr_stats = core.enforce_calibration_info(
        stats_info[code],
        cfg.params.reference_standard_values,
        cfg.params.estimation_method
    )
    current_sample_standards = io.get_calibration_standards(
        curr_stats,
        cfg.params.reference_standard_values
    )

    calibration_func = core.interpolate_standards(
        current_sample_standards,
        io.get_reference_values(cfg.params.reference_standard_values),
        mode=cfg.params.interpolation_mode
    )

    # 3. Load Target Data
    volume_data, mask_data = io.load_and_mask_volume(
        cfg.inference.target_sample_filename,
        cfg.inference.target_mask_filename,
        regions_info[code],
        safety_margin=cfg.params.safety_margin,
        should_return_mask=True
    )
    limits = bounding_box_3d(mask_data)
    mask_limited = mask_data[limits['z'][0]:limits['z'][1],limits['y'][0]:limits['y'][1],limits['x'][0]:limits['x'][1]]
    volume_data = calibration_func(
        volume_data[limits['z'][0]:limits['z'][1],limits['y'][0]:limits['y'][1],limits['x'][0]:limits['x'][1]]
    )
    volume_data = np.clip(volume_data, 0, 2*EnumConfig.StandardMaterials.CALCITE)
    avg, std = np.mean(volume_data), np.std(volume_data, ddof = 1)
    volume_data = np.clip(volume_data, 0, avg + 3*std)
    volume_data = normalize(volume_data)
    model = model_loader(MODEL_PATH, SnoConfig())
    prediction = np.clip(inference(model.model, volume_data),0,1)
    return 100*np.mean(prediction[mask_limited])

def compute_porosity(config_path: str) -> float:
    """
    Applies the transform to a target sample (Inference phase).
    """
    cfg = SmirnovConfig.from_json(config_path)
    
    if not cfg.inference.target_sample_filename:
        raise ValueError("target_sample_filename is required for porosity computation.")
    if cfg.inference.inference_mode == 'smirnov':
        results = _inference_per_smirnov(cfg)
    elif cfg.inference.inference_mode == 'linear_interpolation':
        results = _inference_per_linear_interpolation(cfg)
    elif cfg.inference.inference_mode == 'calibrated':
        results = _inference_per_calibrated_linear_interpolation(cfg)
    elif cfg.inference.inference_mode == 'random_forest':
        results = _inference_per_random_forest(cfg)
    elif cfg.inference.inference_mode == 'neural_network':
        results = _inference_per_neural_network(cfg)
    else:
        raise NotImplementedError()
    return results
    
