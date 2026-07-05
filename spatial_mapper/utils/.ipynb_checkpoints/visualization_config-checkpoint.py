import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

# Style Configuration
PUB_STYLE: Dict = {
    'figure.dpi': 300,
    'figure.titlesize': 16,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'image.cmap': 'gray',
    'image.interpolation': 'nearest',
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
}

DEFAULT_FIGSIZE = (12, 4)
DEFAULT_N_STD = 3

# Labels for specific axes
AXIS_LABELS = {
    0: 'Axial (XY)',
    1: 'Coronal (XZ)',
    2: 'Sagittal (YZ)'
}

REGION_COLORS: List[Tuple[float, float, float]] = [
    (1.0, 0.0, 1.0), # Magenta
    (0.9, 0.1, 0.1), # Red
    (0.1, 0.8, 0.1), # Green
    (0.1, 0.4, 0.9), # Blue
    (0.8, 0.8, 0.0), # Yellow
    (0.5, 0.0, 0.5)  # Purple
]