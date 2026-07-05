import numpy as np
from enum import Enum, IntEnum
from typing import List, Tuple, Final, Dict
from importlib.resources import files
from pathlib import Path

# -----------------------------------------------------------------------------
# 0. Making neural networks models available 
# -----------------------------------------------------------------------------
RESOURCES_PATH = files('spatial_mapper')

class ModelPath(Enum):
    """Enumeration for model file paths."""
    DEFAULT_MODEL = RESOURCES_PATH / "rock_processing" / "models" / "default_model.pt"

    @property
    def path(self) -> Path:
        """Returns the absolute Path object for the model file."""
        return self.value

    @property
    def exists(self) -> bool:
        """Checks if the file actually exists."""
        return self.path.exists()

# -----------------------------------------------------------------------------
# 1. Core enumerations (Top-level for cleaner access)
# -----------------------------------------------------------------------------

class RegionCode(IntEnum):
    """Integer codes representing distinct regions in the sample."""
    ROCK = 0
    TEFLON = 1
    QUARTZ = 2
    ALUMINIUM = 3
    AIR = 4
    LIQUID = 5
    CALCITE = 6

class SampleCode(IntEnum):
    """Codes distinguishing raw grayscale data from processed maps."""
    GRAYSCALE = 0
    POROSITY_MAP = 1

class StandardMaterials(float, Enum):
    """
    Physical standard values (e.g. CT numbers or Density).
        Inheriting from float allows direct arithmetic operations.
    """
    TEFLON = 8343.5 
    QUARTZ = 9588.5
    ALUMINIUM = 11593.5
    CALCITE = 13154.5

# -----------------------------------------------------------------------------
# 2. Logic Mapping
# -----------------------------------------------------------------------------

# Explicitly map the Region ID to the Standard Value. 
REGION_TO_MATERIAL_MAP: Final[Dict[RegionCode, StandardMaterials]] = {
    RegionCode.TEFLON: StandardMaterials.TEFLON,
    RegionCode.QUARTZ: StandardMaterials.QUARTZ,
    RegionCode.ALUMINIUM: StandardMaterials.ALUMINIUM,
    RegionCode.CALCITE: StandardMaterials.CALCITE
}

# -----------------------------------------------------------------------------
# 3. Configuration Container
# -----------------------------------------------------------------------------

class Config:
    """
    Central configuration namespace. 
    Includes backward-compatible aliases for Enums.
    """
    
    # --- Aliases for backward compatibility ---
    RegionCode = RegionCode
    SampleCode = SampleCode
    StandardMaterials = StandardMaterials
    RegionMap = REGION_TO_MATERIAL_MAP

    # --- File I/O Defaults ---
    DEFAULT_FIELD_NAME: Final[str] = 'microtom'
    
    DEFAULT_REGIONS_NAMES: Final[List[str]] = [
        'rock',
        'teflon',
        'quartz',
        'aluminium',
    ]

    DEFAULT_COLUMNS_NAMES: Final[List[str]] = [
        'region',
        'slice',
        'center_y',
        'center_x',
        'radii'
    ]

    DEFAULT_COLUMNS_NAMES_CUT_FILES: Final[List[str]] = [
        'full_name',
        'name',
        'x_ini', 'x_fin',
        'y_ini', 'y_fin',
        'z_ini', 'z_fin',
    ]

    # --- Geometry & Expectations (Calculated Dynamically) ---
    # We derive these from the actual list to prevent sync errors
    EXPECTED_NUMBER_OF_REGIONS: Final[int] = len(DEFAULT_REGIONS_NAMES)
    
    # Logic: 1 center rock + 2 circles (inner/outer) for every other region
    EXPECTED_NUMBER_OF_CIRCLES: Final[int] = 1 + 2 * (EXPECTED_NUMBER_OF_REGIONS - 1)

    # --- Numeric & Algorithm Defaults ---
    DEFAULT_NUMERIC_RESOLUTION: Final[type] = np.uint16
    DEFAULT_MINIMUM_PRECISION: Final[float] = 1e-5
    DEFAULT_NUMBER_OF_BINS: Final[int] = 65536

    # Reference value for normalization/clipping
    DEFAULT_MAXIMUM_VALUE_TO_BE_CONSIDERED: Final[float] = StandardMaterials.ALUMINIUM.value

    # --- Visualization ---
    # RGBA or RGB tuples
    DEFAULT_COLORS: Final[List[Tuple[float, float, float]]] = [
        (1.0, 0.0, 1.0), # Magenta
        (1.0, 0.0, 0.0), # Red
        (0.0, 1.0, 0.0), # Green
        (0.0, 0.0, 1.0), # Blue
        (0.5, 0.5, 0.0), # Olive
        (0.5, 0.0, 0.5)  # Purple
    ]
    DEFAULT_PLOT_SIZE: Final[int] = 5