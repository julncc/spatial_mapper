import os
import glob
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# path handling
from pathlib import Path

# for better documentation
from typing import Optional, List, Tuple

# package imports
from spatial_mapper.utils import enums
from spatial_mapper.io.nc import read_nc
from spatial_mapper.rock_processing.regions import generate_regions_of_interest

def plot_2d_views_from_nc(nc_filename: str, save_path: str = None, cmap: str = 'gray', cut_histogram: bool = True, n_std: int = 3) -> None:
    data = read_nc(nc_filename)
    if data.ndim != 3:
        raise ValueError("Data must be a 3D array.")    
    regions = list(map(lambda x: x//2, data.shape))

    if cut_histogram:
        data_avg, data_std = np.mean(data), np.std(data, ddof = 1)
        data = np.clip(data, data_avg - n_std*data_std, data_avg + n_std*data_std)
    
    _, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(data[regions[0], :, :], cmap=cmap, aspect = 'auto')
    axs[1].imshow(data[:, regions[1], :], cmap=cmap, aspect = 'auto')
    axs[2].imshow(data[:, :, regions[2]], cmap=cmap, aspect = 'auto')
    axs[0].set_title('Slice at z=z//2')
    axs[1].set_title('Slice at x=x//2')
    axs[2].set_title('Slice at y=y//2')
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.suptitle(os.path.basename(nc_filename), y = 0)

    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

def plot_2d_views_grouped_data(groups: pd.DataFrame, figsize : Optional[Tuple[int, int]] = (20,10), save_path: str = None) -> None:
    for group in groups.T.columns:
        group_data = groups.T[group]
        fig, axs = plt.subplots(3, len(group_data), figsize=figsize)
        for i, (key, value) in enumerate(group_data.items()):
            cmap = 'jet' if key in ['basins'] else 'gray'
            for ax in axs[:,i]:
                ax.axis('off')
            axs[0,i].set_title(f'Type: {key}')

            if value is None:
                continue
            data = read_nc(value)
            cm0 = axs[0,i].imshow(data[data.shape[0]//2,:,:], cmap=cmap, aspect='auto') 
            cm1 = axs[1,i].imshow(data[:,data.shape[1]//2,:], cmap=cmap, aspect='auto')
            cm2 = axs[2,i].imshow(data[:,:,data.shape[2]//2], cmap=cmap, aspect='auto')
            for cm_ix, cm in enumerate([cm0, cm1, cm2]):
                plt.colorbar(cm, ax=axs[cm_ix,i])
        plt.suptitle(f'Data for sample: {group}')
        plt.tight_layout()
        if save_path:
            plt.savefig(f"{save_path}/{group}.png")
            print(f"Plot saved to {save_path}/{group}.png")
        plt.show()

def plot_views_with_regions(
    nc_filename: str, 
    frame_regions_info: Optional[pd.DataFrame] = None,
    field_name: str = enums.Config.DEFAULT_FIELD_NAME,
    save_folder: Optional[str] = None,
):
    volume = read_nc(nc_filename, field_name = field_name)

    # Adjusting image contrast
    avg, std = np.mean(volume), np.std(volume)
    volume = np.clip(volume, avg - 3*std, avg + 3*std)
    volume[volume < 0] = 0

    _, axs = plt.subplots(1,3,figsize=(30,10))
    axs[0].imshow(volume[volume.shape[0]//2,:,:], aspect='auto', cmap='gray')
    axs[1].imshow(volume[:,volume.shape[1]//2,:], aspect='auto', cmap='gray')
    axs[2].imshow(volume[:,:,volume.shape[2]//2], aspect='auto', cmap='gray')
    
    save_suffix = '.png'
    if frame_regions_info is not None:
        # Definint regions for the circular views
        regions = generate_regions_of_interest(volume.shape, frame_regions_info)
        slice_map = {
            0: lambda arr: arr[mid_point],
            1: lambda arr: arr[:, mid_point],
            2: lambda arr: arr[:, :, mid_point],
        }
        
        for axs_idx in range(3):
            mid_point = int(volume.shape[axs_idx]//2)
            mid_slice = slice_map[axs_idx](regions)

            for i, region in enumerate(range(enums.Config.EXPECTED_NUMBER_OF_REGIONS)):
                region = np.where(mid_slice == i + 1, True, False)
                color =  enums.Config.DEFAULT_COLORS[i]
                color_overlay = np.zeros((*region.shape, 3))
                for c in range(3):
                    color_overlay[:, :, c] = region * color[c]
                axs[axs_idx].imshow(color_overlay, aspect = 'auto', alpha = .3)

    plt.tight_layout()
    if save_folder is not None:
        save_folderpath = Path(save_folder)
        filepath = save_folderpath.joinpath(
            Path(nc_filename).stem
        ).with_suffix(save_suffix) # type: ignore
        plt.savefig(str(filepath))
    else:
        plt.show()
