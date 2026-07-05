import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

# Internal modules
import spatial_mapper.visualization.config as cfg
import spatial_mapper.visualization.core as core

# Package imports
from spatial_mapper.io.nc import read_nc
from spatial_mapper.utils import enums

def _resolve_colormap(name: str) -> str:
    """
    Determines the colormap based on keywords in the name.
    Prioritizes specific keys in cfg.COLORMAPS over the default.
    """
    name_lower = name.lower()
    # Check for specific keys (skipping 'default')
    for key, cmap in cfg.COLORMAPS.items():
        if key == 'default':
            continue
        if key in name_lower:
            return cmap
    return cfg.COLORMAPS['default']

def _setup_axis(ax, data, cmap, overlays=None, title=None, plot_range=None):
    """Helper to style a single axis with data and optional overlays."""
    if plot_range:
        ax.imshow(data, cmap=cmap, aspect='auto', vmin=plot_range[0], vmax=plot_range[1])
    else:
        ax.imshow(data, cmap=cmap, aspect='auto')
    ax.imshow(data, cmap=cmap, aspect='auto')
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    
    if overlays:
        for mask_rgba in overlays:
            if mask_rgba is not None:
                ax.imshow(mask_rgba, alpha=0.3, aspect='auto')

def plot_sample_views(
    nc_filename: str = None,
    regions_info: Optional[pd.DataFrame] = None,
    field_name: str = enums.Config.DEFAULT_FIELD_NAME,
    save_path: Optional[str] = None,
    cmap: str = 'gray',
    n_std: int = cfg.DEFAULT_N_STD,
    volume: np.ndarray = None,
    plot_range: Tuple[float, float] = None,
    style: str = 'presentation_dark',
    should_adjust_contrast = False
) -> None:
    """Plots 3 orthogonal views for a single sample."""
    if nc_filename is None and volume is None:
        raise AttributeError('At least one of nc_filename and volume must be not None.')
    
    cfg.use_sciml_style(style)
    if volume is None:
        volume = read_nc(nc_filename, field_name=field_name)

    if should_adjust_contrast:
        clean_vol = core.adjust_contrast(volume, n_std)
    else:
        clean_vol = volume
        
    overlays = None
    if regions_info is not None:
        overlays = core.generate_region_overlays(volume.shape, regions_info)

    fig, axs = plt.subplots(1, 3, figsize=cfg.DEFAULT_FIGSIZE, constrained_layout=True)
    slices = core.get_center_slices(clean_vol)
    titles = list(cfg.AXIS_LABELS.values())

    for i, ax in enumerate(axs):
        view_overlays = overlays[i] if overlays else None
        _setup_axis(ax, slices[i], cmap, view_overlays, titles[i], plot_range=plot_range)
    
    # only get title if a filename was passed
    if nc_filename is not None:
        fig.suptitle(Path(nc_filename).name)
    
    if save_path:
        save_folderpath = Path(save_path)
        filepath = save_folderpath.joinpath(
            Path(nc_filename).stem
        ).with_suffix(cfg.DEFAULT_SAVE_SUFFIX)
        plt.savefig(str(filepath))
    else:
        plt.show()
    cfg.reset_matplotlib_defaults()

def plot_grouped_samples(
    groups: pd.DataFrame, 
    view_axis: Optional[int] = None,
    figsize: Optional[Tuple[int, int]] = None,
    save_folder: Optional[str] = None,
    n_std: int = cfg.DEFAULT_N_STD,
    style: str = 'presentation_dark',
    transpose: bool = False,
    omit_header: bool = True
) -> None:
    """
    Plots grouped sample data.
    
    Args:
        groups: DataFrame where index=Groups, columns=Samples (or values are filepaths).
        view_axis: If set (0, 1, 2), plots a Matrix (Rows=Groups, Cols=Samples) of that specific view.
                   If None, generates separate figures per Group with 3 views per sample.
    """           
    cfg.use_sciml_style(style)
    
    # --- MODE 1: Matrix Plot (All Groups x All Samples) ---
    if view_axis is not None:
        group_names = list(groups.T.columns)
        # Calculate dimensions
        n_groups = len(group_names)
        
        # Find max samples in any group to define grid width
        max_samples = max(len(groups.T[g]) for g in group_names)
        
        if figsize is None:
            figsize = (3 * max_samples, 3 * n_groups)

        fig, axs = plt.subplots(n_groups, max_samples, figsize=figsize, constrained_layout=True, squeeze=False)
        
        for row_idx, group_name in enumerate(group_names):
            sample_paths = groups.T[group_name]
            
            # Label the Row (Group Name)
            axs[row_idx, 0].set_ylabel(group_name, rotation=90)

            for col_idx in range(max_samples):
                ax = axs[row_idx, col_idx]
                
                # Check if sample exists for this group
                if col_idx < len(sample_paths):
                    filepath = sample_paths.iloc[col_idx]
                    if filepath and str(filepath) != 'nan':
                        # Determine Colormap
                        current_cmap = _resolve_colormap(filepath)
                        
                        # Load & Process
                        vol = read_nc(filepath)
                        slc = core.get_specific_slice(core.adjust_contrast(vol, n_std), view_axis)
                        
                        # Plot
                        _setup_axis(ax, slc, current_cmap)
                        
                        # Title for top row only
                        if row_idx == 0:
                            ax.set_title(f"Sample {col_idx+1}")
                    else:
                        ax.axis('off')
                else:
                    ax.axis('off')

        fig.suptitle(f"Comparison: {cfg.AXIS_LABELS[view_axis]}")
        
        if save_folder:
            Path(save_folder).mkdir(exist_ok=True, parents=True)
            save_path = Path(save_folder) / f"matrix_view_axis_{view_axis}.png"
            plt.savefig(save_path)
            print(f"Matrix plot saved to {save_path}")
            plt.close()
        else:
            plt.show()

    # --- MODE 2: Detailed Per-Group Plot (3 Views per Sample) ---
    else:
        for group_name in groups.T.columns:
            sample_paths = groups.T[group_name]
            n_samples = len(sample_paths)
            
            if figsize is None:
                current_figsize = (4 * n_samples, 10)
            else:
                current_figsize = figsize

            fig, axs = plt.subplots(3, n_samples, figsize=current_figsize, constrained_layout=True, squeeze=False)

            for i, filepath in enumerate(sample_paths):
                if filepath is None or str(filepath) == 'nan':
                    for ax in axs[:, i]: ax.axis('off')
                    continue

                current_cmap = _resolve_colormap(filepath)
                vol = read_nc(filepath)
                clean_vol = core.adjust_contrast(vol, n_std)
                slices = core.get_center_slices(clean_vol)
                del vol, clean_vol
                
                # Plot Axial, Coronal, Sagittal vertically for this sample
                titles = list(cfg.AXIS_LABELS.values())
                for view_idx in range(3):
                    slice_data = slices[view_idx]
                    if transpose:
                        slice_data = slice_data.T
                        print('Here')
                    ax = axs[view_idx, i]
                    _setup_axis(ax, slice_data, current_cmap)
                    
                    # Label Sample on top row
                    if view_idx == 0:
                        ax.set_title(f"Sample {i+1}", fontweight='bold')
                    
                    # Label View on left column
                    if i == 0:
                        ax.set_ylabel(titles[view_idx])

            if not omit_header:
                fig.suptitle(f"Group: {group_name}")

            if save_folder:
                Path(save_folder).mkdir(exist_ok=True, parents=True)
                save_path = Path(save_folder) / f"{group_name}_detailed.png"
                plt.savefig(save_path)
                print(f"Group detailed plot saved to {save_path}")
                plt.close()
            else:
                plt.show()
    cfg.reset_matplotlib_defaults()
