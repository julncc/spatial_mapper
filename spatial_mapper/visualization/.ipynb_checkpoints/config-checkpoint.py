from typing import List, Tuple, Dict

# Style Configuration
from typing import Dict, Any
import matplotlib as mpl
import matplotlib.pyplot as plt

SCI_ML_COLORS_LIGHT = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#ff7f0e",  # orange
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
]

SCI_ML_COLORS_DARK = [
    "#6baed6",
    "#ff6b6b",
    "#74c476",
    "#b39ddb",
    "#fdae61",
    "#c49c94",
    "#f781bf",
    "#c7c7c7",
]

SCI_ML_BASE_LIGHT: Dict[str, Any] = {
    # Export
    "figure.dpi": 160,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "savefig.transparent": False,

    # Geometry
    "figure.figsize": (6.4, 4.2),
    "figure.constrained_layout.use": True,
    "figure.autolayout": False,

    # Fonts
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",

    # Axes
    "axes.linewidth": 0.8,
    "axes.titleweight": "semibold",
    "axes.labelweight": "regular",
    "axes.labelpad": 4.0,
    "axes.titlepad": 6.0,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "axes.titlecolor": "black",
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "axes.formatter.useoffset": False,

    # Ticks
    "xtick.color": "black",
    "ytick.color": "black",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,

    # Lines / patches
    "lines.linewidth": 1.8,
    "lines.markersize": 4.5,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.8,

    # Legend
    "legend.frameon": False,
    "legend.borderpad": 0.25,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.3,

    # Grid
    "grid.linewidth": 0.5,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",

    # Images
    "image.interpolation": "none",
    "image.aspect": "auto",
    "image.cmap": "viridis",

    # Other
    "boxplot.patchartist": True,
    "hist.bins": 40,
    "text.color": "black",

    # Vector exports
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

SCI_ML_BASE_DARK: Dict[str, Any] = {
    # Export
    "figure.dpi": 160,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "savefig.transparent": False,

    # Geometry
    "figure.figsize": (6.4, 4.2),
    "figure.constrained_layout.use": True,
    "figure.autolayout": False,

    # Fonts
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",

    # Figure / axes colors
    "figure.facecolor": "#111111",
    "savefig.facecolor": "#111111",
    "axes.facecolor": "#111111",
    "axes.edgecolor": "#DDDDDD",
    "axes.labelcolor": "#F2F2F2",
    "axes.titlecolor": "#FFFFFF",

    # Axes
    "axes.linewidth": 0.8,
    "axes.titleweight": "semibold",
    "axes.labelweight": "regular",
    "axes.labelpad": 4.0,
    "axes.titlepad": 6.0,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 4),
    "axes.formatter.useoffset": False,

    # Ticks
    "xtick.color": "#E6E6E6",
    "ytick.color": "#E6E6E6",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,

    # Lines / patches
    "lines.linewidth": 1.8,
    "lines.markersize": 4.5,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.8,

    # Legend
    "legend.frameon": False,
    "legend.borderpad": 0.25,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.3,
    "legend.facecolor": "#111111",
    "legend.edgecolor": "#111111",
    "legend.labelcolor": "#F0F0F0",

    # Grid
    "grid.color": "#888888",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.18,
    "grid.linestyle": "--",

    # Images
    "image.interpolation": "none",
    "image.aspect": "auto",
    "image.cmap": "magma",

    # Other
    "boxplot.patchartist": True,
    "hist.bins": 40,
    "text.color": "#F2F2F2",

    # Vector exports
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

SCI_ML_PAPER_LIGHT_COMPACT: Dict[str, Any] = {
    **SCI_ML_BASE_LIGHT,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "lines.linewidth": 1.5,
    "axes.linewidth": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "figure.figsize": (6.0, 3.8),
}

SCI_ML_PAPER_LIGHT_BALANCED: Dict[str, Any] = {
    **SCI_ML_BASE_LIGHT,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 13,
    "lines.linewidth": 1.8,
    "axes.linewidth": 0.8,
    "figure.figsize": (6.4, 4.2),
}

SCI_ML_PRESENTATION_DARK: Dict[str, Any] = {
    **SCI_ML_BASE_DARK,
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.titlesize": 18,
    "lines.linewidth": 2.2,
    "lines.markersize": 6.0,
    "axes.linewidth": 1.0,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "figure.figsize": (8.0, 5.0),
}

SCI_ML_STYLES = {
    "paper_light_compact": SCI_ML_PAPER_LIGHT_COMPACT,
    "paper_light_balanced": SCI_ML_PAPER_LIGHT_BALANCED,
    "presentation_dark": SCI_ML_PRESENTATION_DARK,
}

def use_sciml_style(name: str = "paper_light_balanced") -> None:
    if name not in SCI_ML_STYLES:
        valid = ", ".join(SCI_ML_STYLES.keys())
        raise ValueError(f"Unknown style '{name}'. Valid styles are: {valid}")

    style = SCI_ML_STYLES[name]
    plt.rcParams.update(style)

    if name == "presentation_dark":
        mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=SCI_ML_COLORS_DARK)
    else:
        mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=SCI_ML_COLORS_LIGHT)

def reset_matplotlib_defaults() -> None:
    mpl.rcParams.update(mpl.rcParamsDefault)

DEFAULT_SAVE_SUFFIX = '.png'
DEFAULT_FIGSIZE = (12, 4)
DEFAULT_N_STD = 3

# Labels for specific axes
AXIS_LABELS = {
    0: 'Axial (XY)',
    1: 'Coronal (XZ)',
    2: 'Sagittal (YZ)'
}

COLORMAPS: Dict[str, str] = {
    'default': 'gray',
    'basins': 'turbo',
    'porosity': 'jet'
}

REGION_COLORS: List[Tuple[float, float, float]] = [
    (1.0, 0.0, 1.0), # Magenta
    (0.9, 0.1, 0.1), # Red
    (0.1, 0.8, 0.1), # Green
    (0.1, 0.4, 0.9), # Blue
    (0.8, 0.8, 0.0), # Yellow
    (0.5, 0.0, 0.5)  # Purple
]