import json
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path

# package import
from spatial_mapper.utils.enums import Config as EnumConfig

@dataclass
class FilePaths:
    dry_filenames: Optional[List[str]] = None
    map_filenames: Optional[List[str]] = None
    mask_filenames: Optional[List[str]] = None
    regions_filename: Optional[str] = None
    stats_filename: Optional[str] = None
    output_folder: Optional[str] = None
    transform_filename: Optional[str] = None

@dataclass
class Parameters:
    bins: int = EnumConfig.DEFAULT_NUMBER_OF_BINS
    aggregation_type: str = 'aggregated'  # 'aggregated' or 'averaged'
    interpolation_mode: str = 'spline'    # 'spline', 'least_squares'
    safety_margin: int = 0
    excluded_codes: List[str] = field(default_factory=list)
    reference_standard_values: List[int] = None
    estimation_method: str = 'least_squares'
    should_infer_mask_from_sample: bool = True
    clip: bool = False
    clip_physically: bool = False
    clip_multiplier: int = 4
    should_normalize: bool = True
    interpolate: bool = True

@dataclass
class InferenceConfig:
    target_sample_filename: Optional[str] = None
    target_mask_filename: Optional[str] = None
    output_folder: Optional[str] = None
    should_account_for_unconnected_porosity: bool = False
    inference_mode: str = 'linear_interpolation'
    masked_volume_path: str = None

@dataclass
class SmirnovConfig:
    files: FilePaths
    params: Parameters
    inference: InferenceConfig

    @classmethod
    def from_json(cls, json_path: str):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Create output directory if it doesn't exist
        output_folder = data.get('files', {}).get('output_folder') or './'
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        
        # Handle defaults for standard values
        params = data['parameters']
        if params.get('reference_standard_values') is None:
            raise AttributeError('The config reference_standard_values must be provided.')
        elif len(params['reference_standard_values']) < 2:
            raise AttributeError('At least two references should be provided in reference_standard_values.')

        return cls(
            files=FilePaths(**data['files']),
            params=Parameters(**data['parameters']),
            inference=InferenceConfig(**data.get('inference', {}))
        )