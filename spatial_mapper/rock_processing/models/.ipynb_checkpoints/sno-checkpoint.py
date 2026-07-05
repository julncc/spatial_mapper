import sys
import math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Optional, Sequence

def bounding_box_3d(mask):
    if mask.ndim != 3:
        raise ValueError("Input mask must be 3D")

    idx = np.where(mask)

    if idx[0].size == 0:
        raise ValueError("Mask contains no foreground (1) voxels")

    z_min, z_max = idx[0].min(), idx[0].max()
    y_min, y_max = idx[1].min(), idx[1].max()
    x_min, x_max = idx[2].min(), idx[2].max()

    return {
        'z': (z_min, z_max),
        'y': (y_min, y_max),
        'x': (x_min, x_max),
    }

class SnoConfig:    
    COMMON = {
        'width': 16,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'batch_size': 128,
        'epochs': 15,
        'patience': 10,
        'grad_clip': 1.0,
        'dropout_rate': 0.0,
        'activation': 'gelu',
    }
    
    SNO = {
        'n_scales': 8,
        'n_shears': 16,
        'n_spectral_layers': 4,
        'use_scale_gating': True,
        'use_residual': True,
    }
    
    DATA = {
        'grid_size': 256, 'normalize': True,
    }
    
    METRICS = ['mse', 'rmse', 'mae', 'relative_l2', 'max_error', 'ssim']

# hack
main_module = sys.modules["__main__"]
main_module.Config = SnoConfig

def fftn(x, dims=(-2, -1)):
    return torch.fft.rfftn(x, dim=dims)

def ifftn(X, s, dims=(-2, -1)):
    return torch.fft.irfftn(X, s=s, dim=dims)

class ShearletWindowFactory2D(nn.Module):
    def __init__(self, nx, ny, n_scales=4, n_shears=8):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.n_scales = n_scales
        self.n_shears = n_shears

        # Build grids in numpy (CPU)
        kx = np.fft.fftfreq(nx) * 2.0 * np.pi
        ky = np.fft.rfftfreq(ny) * 2.0 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        R = np.sqrt(KX**2 + KY**2)
        R = np.maximum(R, 1e-12)

        # IMPORTANT: register as buffers so Lightning/DDP moves them to the right GPU automatically
        self.register_buffer("R",  torch.tensor(R,  dtype=torch.float32), persistent=False)
        self.register_buffer("KX", torch.tensor(KX, dtype=torch.float32), persistent=False)
        self.register_buffer("KY", torch.tensor(KY, dtype=torch.float32), persistent=False)

        # Build windows once on CPU (will be moved with the module)
        windows, scale_ids = self._build_windows()
        self.register_buffer("windows", windows, persistent=True)                 # saved in state_dict
        self.register_buffer("window_scale_ids", scale_ids, persistent=True)     # saved in state_dict
        self.n_windows = int(windows.shape[0])

    def _meyer_window(self, x):
        x = torch.clamp(x, 0.0, 1.0)
        w = torch.zeros_like(x)
        mask1 = x <= 1.0 / 3.0
        mask2 = (x > 1.0 / 3.0) & (x < 2.0 / 3.0)
        w[mask1] = 1.0
        xm = (x[mask2] - 1.0 / 3.0) * 3.0
        w[mask2] = 0.5 * (1.0 + torch.cos(math.pi * xm))
        return w

    def _meyer_lowpass(self, t):
        return self._meyer_window(t)

    def _bump(self, z):
        return 0.5 * (1.0 + torch.cos(math.pi * z)) * (z < 1.0)

    def _build_windows(self):
        windows_list = []
        window_scale_list = []

        # Use registered buffers (CPU at init, later moved to GPU by Lightning)
        r = self.R / self.R.max()

        # Low-pass
        lp_cut = 2.0 ** (-self.n_scales)
        low_pass = self._meyer_lowpass(r / lp_cut)
        windows_list.append(low_pass.unsqueeze(0).unsqueeze(0))  # (1,1,nx,nyf)
        window_scale_list.append(0)

        absKX = torch.abs(self.KX)
        absKY = torch.abs(self.KY)
        cone_H = (absKX >= absKY).to(self.R.dtype)
        cone_V = (absKY > absKX).to(self.R.dtype)
        sH = self.KY / (self.KX + 1e-12)
        sV = self.KX / (self.KY + 1e-12)

        for j in range(self.n_scales):
            r1 = 2.0 ** (-(j + 1))
            r2 = 2.0 ** (-j)
            radial = self._meyer_lowpass(r / r2) - self._meyer_lowpass(r / r1)

            Kj = int(min(self.n_shears // 2, math.ceil(2.0 ** (0.5 * j))))
            Kj = max(1, Kj)
            step = 2.0 ** (-0.5 * j)
            width = 1.0 * step

            for k in range(-Kj, Kj + 1):
                s0 = k * step
                angH = self._bump(torch.abs(sH - s0) / width) * cone_H
                angV = self._bump(torch.abs(sV - s0) / width) * cone_V
                win = radial * (angH + angV)
                windows_list.append(win.unsqueeze(0).unsqueeze(0))
                window_scale_list.append(j + 1)

        all_windows = torch.cat(windows_list, dim=0)  # (n_windows,1,nx,ny//2+1)

        # Tight-frame-ish normalization
        window_sum_sq = torch.sum(all_windows ** 2, dim=0)
        all_windows = all_windows / torch.sqrt(window_sum_sq + 1e-12)

        final_sum_sq = torch.sum(all_windows ** 2, dim=0)
        max_dev = torch.max(torch.abs(final_sum_sq[window_sum_sq > 1e-6] - 1.0)).item()
        if max_dev > 0.1:
            print(f"Warning: tight-frame approximate deviation = {max_dev:.4e}")

        scale_ids = torch.tensor(window_scale_list, dtype=torch.long)
        return all_windows, scale_ids

    def get_windows(self):
        return self.windows, self.window_scale_ids

class ShearletSpectralConv2D(nn.Module):
    def __init__(self, in_ch, out_ch, nx, ny, n_scales=4, n_shears=8):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.factory = ShearletWindowFactory2D(nx, ny, n_scales=n_scales, n_shears=n_shears)
        self.n_windows = int(self.factory.windows.shape[0])
        std = 1.0 / math.sqrt(in_ch * max(1, self.n_windows))
        self.weight = nn.Parameter(
            std * torch.randn(self.n_windows, in_ch, out_ch, dtype=torch.cfloat)
        )
        self.scale_gate = nn.Parameter(torch.zeros(n_scales + 1))

    def forward(self, x, chunk=4):
        B, C, nx, ny = x.shape
        if nx != self.nx or ny != self.ny:
            raise AssertionError("input spatial dims mismatch")

        Xf = fftn(x, dims=(-2, -1))
        if Xf.ndim != 4:
            raise RuntimeError(f"Xf has wrong ndim: {Xf.shape}")
        windows = self.factory.windows
        scale_ids = self.factory.window_scale_ids
        if windows.ndim != 4:
            raise RuntimeError(f"windows has wrong ndim: {windows.shape}")
        if windows.dtype != Xf.real.dtype:
            windows = windows.to(dtype=Xf.real.dtype)

        gates = torch.sigmoid(self.scale_gate[scale_ids]).to(dtype=windows.dtype)  # (n_windows,)
        out = torch.zeros(B, self.out_ch, nx, ny // 2 + 1, dtype=Xf.dtype, device=Xf.device)

        for a in range(0, self.n_windows, chunk):
            b = min(a + chunk, self.n_windows)
            wg = windows[a:b].squeeze(1)  # expected (w,1,nx,nyf)
            wg = wg * gates[a:b].view(-1, 1, 1)  # (w,nx,nyf)
            out = out + torch.einsum("bcij,wij,wco->boij", Xf, wg, self.weight[a:b])
        y = ifftn(out, s=(nx, ny), dims=(-2, -1))
        return y.real
        
class DepthwiseLocalMix(nn.Module):
    def __init__(self, width, k=3):
        super().__init__()
        pad = k // 2
        self.dw = nn.Conv2d(width, width, kernel_size=k, padding=pad, groups=width, bias=False)
        self.pw = nn.Conv2d(width, width, kernel_size=1, bias=True)

    def forward(self, x):
        return self.pw(self.dw(x))

class SNOBlock2D(nn.Module):
    def __init__(self, width, nx, ny, n_scales=4, n_shears=8, gn_groups=4, local_k=3):
        super().__init__()
        # Pre-norm
        self.norm = nn.GroupNorm(num_groups=min(gn_groups, width), num_channels=width)

        # Branches
        self.spec = ShearletSpectralConv2D(width, width, nx, ny, n_scales=n_scales, n_shears=n_shears)
        self.local = DepthwiseLocalMix(width, k=local_k)
        self.pw = nn.Conv2d(width, width, kernel_size=1)

        self.logit_spec = nn.Parameter(torch.tensor(0.0))   # sigmoid ~ 0.5
        self.logit_loc  = nn.Parameter(torch.tensor(0.0))   # sigmoid ~ 0.5
        self.logit_pw   = nn.Parameter(torch.tensor(0.0))   # sigmoid ~ 0.5

        self.act = nn.GELU()

    def forward(self, x):
        x0 = x
        x = self.norm(x)

        xs = self.spec(x)
        xl = self.local(x)
        xp = self.pw(x)

        a_s = torch.sigmoid(self.logit_spec)
        a_l = torch.sigmoid(self.logit_loc)
        a_p = torch.sigmoid(self.logit_pw)

        mix = a_s * xs + a_l * xl + a_p * xp
        return x0 + self.act(mix)

class SNO2D(nn.Module):
    def __init__(self, in_ch, out_ch, nx, ny, width=16, n_scales=4, n_shears=8, n_layers=3, gn_groups=4, local_k=3):
        super().__init__()
        self.nx = nx
        self.ny = ny

        self.lift = nn.Conv2d(in_ch, width, kernel_size=1)
        self.blocks = nn.ModuleList([
            SNOBlock2D(width, nx, ny, n_scales=n_scales, n_shears=n_shears, gn_groups=gn_groups, local_k=local_k)
                for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, out_ch, kernel_size=1),
        )

    def forward(self, x):
        x = self.lift(x)
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)

class LightiningModel(pl.LightningModule):
    def __init__(self, model: torch.nn.Module, config):
        super().__init__()
        self.model = model
        self.config = config
        self.save_hyperparameters(ignore=["model"])
        
    def forward(self, x):
        return self.model(x)

def model_loader(ckpt_path: str, ckpt_config: str, input_channels: int = 5, output_channels: int = 1, device = 'cpu'):
    base_model = SNO2D(
        in_ch=input_channels,
        out_ch=output_channels,
        nx=ckpt_config.DATA["grid_size"],
        ny=ckpt_config.DATA["grid_size"],
        width=ckpt_config.COMMON["width"],
        n_scales=ckpt_config.SNO["n_scales"],
        n_shears=ckpt_config.SNO["n_shears"],
        n_layers=ckpt_config.SNO["n_spectral_layers"],
    ) 
    lit = LightiningModel.load_from_checkpoint(ckpt_path, model = base_model, config = ckpt_config, map_location = device).to(device)
    lit.eval()
    return lit

def inference(
    model,
    volume_np,
    crop_size=256,
    stride=128,
    batch_size=128,
    padding_mode="reflect",
    use_amp=True,
    gpu_ids=None,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DataParallel inference.")

    if volume_np.ndim not in (3, 4):
        raise ValueError(
            f"volume_np must have shape [D,H,W] or [D,C,H,W], got {volume_np.shape}"
        )

    if crop_size <= 0 or stride <= 0 or batch_size <= 0:
        raise ValueError("crop_size, stride and batch_size must be > 0.")

    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count()))
    else:
        gpu_ids = list(gpu_ids)

    if len(gpu_ids) == 0:
        raise RuntimeError("No GPU ids available.")

    volume_np = volume_np.astype(np.float32, copy=False)

    has_channels = (volume_np.ndim == 4)
    D, H, W = volume_np.shape[0], volume_np.shape[-2], volume_np.shape[-1]

    pad_h = (crop_size - (H % crop_size)) % crop_size
    pad_w = (crop_size - (W % crop_size)) % crop_size

    if has_channels:
        volume_padded = np.pad(
            volume_np,
            ((2, 2), (0, 0), (0, pad_h), (0, pad_w)),
            mode=padding_mode,
        )
    else:
        volume_padded = np.pad(
            volume_np,
            ((2, 2), (0, pad_h), (0, pad_w)),
            mode=padding_mode,
        )

    H_pad = volume_padded.shape[-2]
    W_pad = volume_padded.shape[-1]

    # tile over padded size
    y_starts = list(range(0, H_pad - crop_size + 1, stride))
    x_starts = list(range(0, W_pad - crop_size + 1, stride))

    main_device = torch.device(f"cuda:{gpu_ids[0]}")
    model = model.eval().to(main_device)

#    if len(gpu_ids) > 1:
#        model = nn.DataParallel(model, device_ids=gpu_ids, output_device=gpu_ids[0])

    pred = np.zeros((D, H_pad, W_pad), dtype=np.float32)
    weight = np.zeros((D, H_pad, W_pad), dtype=np.float32)

    inputs = []
    meta = []

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_amp
            else torch.autocast(device_type="cuda", enabled=False)
    )

    def flush():
        nonlocal inputs, meta, pred, weight

        if not inputs:
            return

        batch_np = np.stack(inputs, axis=0)
        batch = torch.from_numpy(batch_np).to(main_device, non_blocking=True)

        with torch.no_grad(), autocast_ctx:
            preds = model(batch)

        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        elif isinstance(preds, dict):
            # adjust this key if your forward returns a dict with another name
            preds = preds["pred"] if "pred" in preds else next(iter(preds.values()))

        if preds.ndim == 4:
            preds = preds[:, 0]
        elif preds.ndim != 3:
            raise ValueError(
                f"Expected output [B,1,H,W] or [B,H,W], got {tuple(preds.shape)}"
            )

        preds = preds.detach().float().cpu().numpy()

        for p, (dd, yy, xx) in zip(preds, meta):
            pred[dd, yy:yy + crop_size, xx:xx + crop_size] += p
            weight[dd, yy:yy + crop_size, xx:xx + crop_size] += 1.0

        inputs.clear()
        meta.clear()

    for d in range(D):
        window = volume_padded[d:d + 5]

        for y0 in y_starts:
            for x0 in x_starts:
                if has_channels:
                    crop = window[:, :, y0:y0 + crop_size, x0:x0 + crop_size]
                else:
                    crop = window[:, y0:y0 + crop_size, x0:x0 + crop_size]

                inputs.append(crop)
                meta.append((d, y0, x0))

                if len(inputs) >= batch_size:
                    flush()

    flush()

    pred /= np.maximum(weight, 1e-6)
    pred = pred[:, :H, :W]
    return pred