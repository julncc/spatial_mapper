import json
from dataclasses import dataclass, field
from typing import List, Optional, Union
from pathlib import Path
from spatial_mapper.utils.enums import Config as EnumConfig

@dataclass
class FilePaths:
    nc_filename: str
    output_folder: dict
    cuts_filename: Optional[str] = None
    field_name: str = EnumConfig.DEFAULT_FIELD_NAME

@dataclass
class DetectionParams:
    possible_radii_mm: List[float] = field(default_factory=lambda: [
        38.0/2, 39.8/2, 42.7/2, 44.2/2, 47.6/2, 50.0/2, 52.8/2
    ])
    canny_sigma: int = 5
    canny_low_threshold: float = 0.2
    canny_high_threshold: float = 0.35
    hough_low_multiplier: float = 0.98
    hough_high_multiplier: float = 1.02

@dataclass
class ExecutionParams:
    n_jobs: int = 10
    n_slices: Optional[int] = None
    resolution_idx: int = -1
    suffix_pos_idx: int = -2
    hard_z_cut: Optional[Union[List[int], float]] = None
    safety_margin: int = 0
    debug: bool = False
    bins: int = 65536
    plot_debug: bool = True
    remake: bool = False

@dataclass
class RegionsConfig:
    files: FilePaths
    detection: DetectionParams
    execution: ExecutionParams

    @classmethod
    def from_json(cls, json_path: str):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        Path(data['files']['output_folder']['base_folder']).mkdir(parents=True, exist_ok=True)
        
        return cls(
            files=FilePaths(**data['files']),
            detection=DetectionParams(**data.get('detection', {})),
            execution=ExecutionParams(**data.get('execution', {}))
        )