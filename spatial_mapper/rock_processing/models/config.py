import json
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from spatial_mapper.utils import enums
from importlib.resources import files

MODEL_PATH = files("spatial_mapper").joinpath("rock_processing/models/sno_model_trained_all_samples.ckpt")

@dataclass
class FileConfig:
    processed_dir: str = None
    manifest_filename: str = None
    
    # Explicit lists of file paths
    src_paths: List[str] = None
    tgt_paths: List[str] = None
    msk_paths: List[str] = None
    stats_path: str = None
    results_dir: str = None

    @property
    def manifest_path(self) -> str:
        return str(Path(self.processed_dir) / self.manifest_filename)

@dataclass
class CalibrationConfig:
    reference_standard_values: List[int] = None
    estimation_method: str = 'least_squares'
    interpolation_mode: str = 'least_squares'

@dataclass
class TrainingConfig:
    common_shape: Tuple[int, int] = (1024, 1024) # (Y, X)
    batch_size: int = 1024
    epochs: int = 1000
    learning_rate: float = 1e-4
    num_workers: int = 8
    device: str = "cuda"
    image_interpolation_order: int = 3
    is_classification: bool = False
    transform_path: str = None
    aggregation_type: str = None

@dataclass
class ModelConfig:
    files: FileConfig
    calibration: CalibrationConfig
    training: TrainingConfig

    @classmethod
    def from_json(cls, json_path: str):
        if json_path is not None:
            with open(json_path, 'r') as f:
                data = json.load(f)
        else:
            data = {}
        
        files_cfg = FileConfig(**data.get('files', {}))        
        calib_data = data.get('calibration', {})
        calib_cfg = CalibrationConfig(
            reference_standard_values=calib_data.get(
                'reference_values',
                [enums.RegionCode.TEFLON, enums.RegionCode.ALUMINIUM]
            ),
            estimation_method=calib_data.get('estimation_method', 'least_squares'),
            interpolation_mode=calib_data.get('interpolation_mode', 'least_squares')
        )
        
        train_data = data.get('training', {})
        if 'common_shape' in train_data:
            train_data['common_shape'] = tuple(train_data['common_shape'])
            
        train_cfg = TrainingConfig(**train_data)
        Path(files_cfg.processed_dir).mkdir(parents=True, exist_ok=True)
        Path(files_cfg.results_dir).mkdir(parents=True, exist_ok=True)

        return cls(
            files=files_cfg,
            calibration=calib_cfg,
            training=train_cfg
        )