#!/usr/bin/env python3
"""Run the EE513 RAW ISP and display intermediate before/after stages.

For inline notebook figures, run this script with IPython's %run magic, e.g.:

    %matplotlib inline
    %run scripts/run_pipeline_visual.py "path/to/image.dng"

Do not launch it with !python if you want figures embedded in the notebook:
a subprocess cannot send Matplotlib figures to the notebook output area.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import convolve


def parse_args():
    p = argparse.ArgumentParser(
        description="Process one RGGB DNG through classical-NLM and U-Net ISP paths."
    )
    p.add_argument("input", type=Path, help="Input RAW .dng file")
    p.add_argument("--defect-map", type=Path, default=Path("defect_map.npz"))
    p.add_argument("--lsc-gain", type=Path, default=Path("lsc_gain.npz"))
    p.add_argument("--checkpoint", type=Path, default=Path("ISP/small_unet_best.pth"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--tile-size", type=int, default=256,
                   help="U-Net tile size in packed-Bayer pixels")
    p.add_argument("--overlap", type=int, default=32,
                   help="U-Net tile overlap in packed-Bayer pixels")
    p.add_argument("--no-display", action="store_true",
                   help="Save results without displaying figures")
    return p.parse_args()


# Same architecture as the Part B / Part C notebooks.
class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(4, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(32, 16)
        self.output = nn.Conv2d(16, 4, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.output(d1)


# Part C calibration and processing parameters.
SATURATION_LEVEL = 3567.0
RGB_SCALE = 4095.0
WB_GAINS = np.array([1.309, 1.0, 3.1633], dtype=np.float32)
CAMERA_TO_XYZ = np.array([
    [1.32354858,  0.69974474, 0.41090646],
    [0.05335418,  2.45325158, 0.05206440],
    [0.02680820, -1.49825369, 3.57362769],
], dtype=np.float64)
NLM_CONFIG = {
    "R": {"sigma": 0.00505367641233, "h": 0.0101073528247,
          "patch_size": 11, "search_window": 11},
    "G": {"sigma": 0.003512, "h": 0.014048,
          "patch_size": 7, "search_window": 7},
    "B": {"sigma": 0.00293508844839, "h": 0.00880526534518,
          "patch_size": 9, "search_window": 11},
}


def save_rgb(rgb: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb8 = np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(rgb8, mode="RGB").save(path)


def display_figure(fig, no_display=False):
    """Display inline in a notebook, or open normally in a Python session."""
    import matplotlib.pyplot as plt

    if no_display:
        plt.close(fig)
        return

    try:
        from IPython import get_ipython
        from IPython.display import display

        shell = get_ipython()
        if shell is not None and getattr(shell, "kernel", None) is not None:
            display(fig)
            plt.close(fig)
            return
    except Exception:
        # Fall back to ordinary Matplotlib display outside IPython.
        pass

    plt.show()
    plt.close(fig)


def show_before_after(before, after, title, save_path, no_display=False):
    """Create, save, and display a full-frame plus detail before/after figure."""
    import matplotlib.pyplot as plt

    h, w = before.shape[:2]
    crop_h = min(512, h)
    crop_w = min(512, w)
    y0 = max(0, (h - crop_h) // 2)
    x0 = max(0, (w - crop_w) // 2)

    before_crop = before[y0:y0 + crop_h, x0:x0 + crop_w]
    after_crop = after[y0:y0 + crop_h, x0:x0 + crop_w]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes[0, 0].imshow(np.clip(before, 0, 1))
    axes[0, 0].set_title("Before")
    axes[0, 1].imshow(np.clip(after, 0, 1))
    axes[0, 1].set_title("After")
    axes[1, 0].imshow(np.clip(before_crop, 0, 1))
    axes[1, 0].set_title("Before — center detail")
    axes[1, 1].imshow(np.clip(after_crop, 0, 1))
    axes[1, 1].set_title("After — center detail")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    display_figure(fig, no_display=no_display)
    return save_path


def pack_bayer(mosaic: np.ndarray) -> np.ndarray:
    return np.stack([
        mosaic[0::2, 0::2], mosaic[0::2, 1::2],
        mosaic[1::2, 0::2], mosaic[1::2, 1::2],
    ], axis=0).astype(np.float32, copy=False)


def unpack_bayer(packed: np.ndarray) -> np.ndarray:
    if packed.shape[0] != 4:
        raise ValueError(f"Expected four packed Bayer planes; got {packed.shape}")
    _, h, w = packed.shape
    mosaic = np.empty((2 * h, 2 * w), dtype=np.float32)
    mosaic[0::2, 0::2] = packed[0]
    mosaic[0::2, 1::2] = packed[1]
    mosaic[1::2, 0::2] = packed[2]
    mosaic[1::2, 1::2] = packed[3]
    return mosaic


def unet_denoise_tiled(mosaic, model, device, tile_size=256, overlap=32):
    h0, w0 = mosaic.shape
    packed = pack_bayer(mosaic)
    _, h, w = packed.shape
    pad_h, pad_w = (-h) % 4, (-w) % 4
    if pad_h or pad_w:
        packed = np.pad(packed, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    _, hp, wp = packed.shape
    output = np.empty_like(packed, dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        for y0 in range(0, hp, tile_size):
            for x0 in range(0, wp, tile_size):
                y1, x1 = min(y0 + tile_size, hp), min(x0 + tile_size, wp)
                iy0, ix0 = max(0, y0 - overlap), max(0, x0 - overlap)
                iy1, ix1 = min(hp, y1 + overlap), min(wp, x1 + overlap)
                tile = np.ascontiguousarray(packed[:, iy0:iy1, ix0:ix1])
                th, tw = tile.shape[-2:]
                ph, pw = (-th) % 4, (-tw) % 4
                if ph or pw:
                    tile = np.pad(tile, ((0, 0), (0, ph), (0, pw)), mode="reflect")
                pred = model(torch.from_numpy(tile).unsqueeze(0).to(device))[0].cpu().numpy()
                cy0, cx0 = y0 - iy0, x0 - ix0
                cy1, cx1 = cy0 + (y1 - y0), cx0 + (x1 - x0)
                output[:, y0:y1, x0:x1] = pred[:, cy0:cy1, cx0:cx1]

    return unpack_bayer(output[:, :h, :w])[:h0, :w0]


def denoise_nlm_bayer(mosaic, black_levels, pattern, cp):
    h, w = mosaic.shape
    black_pattern = np.asarray(black_levels, dtype=np.float32).reshape(2, 2)
    black_map = np.tile(black_pattern, ((h + 1) // 2, (w + 1) // 2))[:h, :w]
    full_scale = SATURATION_LEVEL - black_map
    if np.any(full_scale <= 0):
        raise ValueError("Non-positive RAW full scale; check black/saturation calibration.")
    normalized = np.clip((mosaic.astype(np.float32) - black_map) / full_scale, 0.0, 1.0)
    denoised = np.empty_like(normalized)
    for dy in range(2):
        for dx in range(2):
            color = pattern[dy, dx]
            params = NLM_CONFIG[color]
            denoised[dy::2, dx::2] = cp.nlm_denoise(
                normalized[dy::2, dx::2], **params
            )
    return (denoised * full_scale + black_map).astype(np.float32)


def preview_mosaic(
    mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
    apply_defect, apply_lsc, apply_wb
):
    """Render an intermediate mosaic as RGB, applying only selected stages."""
    pattern = np.array(list(dng["pattern"])).reshape(2, 2)
    black_levels = np.asarray(dng["black"], dtype=np.float32)
    current = np.asarray(mosaic, dtype=np.float32)

    if apply_defect:
        current = cp.correct_defective_pixels(current, defect_mask)

    if apply_lsc:
        current = cp.apply_lens_shading(
            current, lsc_gain, black_levels, dng["white"], keep_black_level=False
        )

    if apply_wb:
        current = cp.apply_white_balance_mosaic(current, WB_GAINS)

    rgb_camera = cp.mhc_demosaic(current, pattern, with_correction=True)
    rgb_srgb, _ = cp.apply_color_correction(
        rgb_camera / RGB_SCALE, CAMERA_TO_XYZ, source_illuminant, exposure_scale=1.0
    )
    return np.clip(rgb_srgb, 0.0, 1.0).astype(np.float32)


def render_after_denoising(
    mosaic_denoised, dng, defect_mask, lsc_gain, source_illuminant, cp
):
    """Run the complete post-denoising ISP sequence."""
    return preview_mosaic(
        mosaic_denoised, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=True, apply_wb=True
    )


def visualize_classical_stages(
    mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
    stages_dir, stem, no_display
):
    """Display before/after views for defect correction, LSC, and white balance."""
    print("\nStage visualization 1/3: defective-pixel correction")
    before = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=False, apply_lsc=False, apply_wb=False
    )
    after = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=False, apply_wb=False
    )
    show_before_after(
        before, after, "Defective-pixel correction",
        stages_dir / f"{stem}_01_defect_correction.png", no_display
    )

    print("Stage visualization 2/3: lens-shading correction")
    before = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=False, apply_wb=False
    )
    after = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=True, apply_wb=False
    )
    show_before_after(
        before, after, "Lens-shading correction",
        stages_dir / f"{stem}_02_lens_shading.png", no_display
    )

    print("Stage visualization 3/3: white balance")
    before = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=True, apply_wb=False
    )
    after = preview_mosaic(
        mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp,
        apply_defect=True, apply_lsc=True, apply_wb=True
    )
    show_before_after(
        before, after, "White balance",
        stages_dir / f"{stem}_03_white_balance.png", no_display
    )


def main():
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input DNG not found: {input_path}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    import ISP.ClassicPipeline as cp
    cp.convolve = convolve

    resolved_paths = []
    for p in (args.defect_map, args.lsc_gain, args.checkpoint):
        resolved = p if p.is_absolute() else project_root / p
        if not resolved.is_file():
            raise FileNotFoundError(f"Required file not found: {resolved}")
        resolved_paths.append(resolved)
    defect_path, lsc_path, checkpoint_path = resolved_paths

    args.output_dir = (
        args.output_dir if args.output_dir.is_absolute()
        else project_root / args.output_dir
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stages_dir = args.output_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    defect_mask = np.load(defect_path)["mask"]
    lsc_gain = np.load(lsc_path)["gain"]
    _, _, source_illuminant = cp.load_reference()

    device = torch.device(args.device)
    model = SmallUNet().to(device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()

    print(f"Input: {input_path}")
    t0 = time.perf_counter()
    dng = cp.load_dng_mosaic(str(input_path))
    cp.check_rggb(dng["pattern"])
    raw_mosaic = dng["mosaic"].astype(np.float32)
    print(f"Decoded RAW: {raw_mosaic.shape}, CFA={dng['pattern']}, white={dng['white']}")

    stem = input_path.stem

    # Run the classical denoiser.
    print("\nRunning classical Bayer NLM...")
    t_nlm = time.perf_counter()
    classical_raw = denoise_nlm_bayer(
        raw_mosaic,
        dng["black"],
        np.array(list(dng["pattern"])).reshape(2, 2),
        cp
    )
    classical_time_denoise = time.perf_counter() - t_nlm

    # Show selected ISP stages using the NLM output as their common input.
    # Each before/after pair differs only by the named operation.
    visualize_classical_stages(
        classical_raw, dng, defect_mask, lsc_gain, source_illuminant,
        cp, stages_dir, stem, args.no_display
    )

    print("\nRendering final classical NLM output...")
    t_render = time.perf_counter()
    classical_rgb = render_after_denoising(
        classical_raw, dng, defect_mask, lsc_gain, source_illuminant, cp
    )
    classical_time_render = time.perf_counter() - t_render
    classical_time = classical_time_denoise + classical_time_render

    # NLM before/after comparison: both images receive identical downstream ISP.
    print("Rendering NLM before/after comparison...")
    before_nlm_rgb = render_after_denoising(
        raw_mosaic, dng, defect_mask, lsc_gain, source_illuminant, cp
    )
    show_before_after(
        before_nlm_rgb,
        classical_rgb,
        "Effect of classical Bayer NLM (same downstream ISP)",
        stages_dir / f"{stem}_04_nlm_before_after.png",
        args.no_display
    )

    # Run the learned denoiser.
    print("\nRunning tiled SmallUNet...")
    t_unet = time.perf_counter()
    unet_raw = unet_denoise_tiled(
        raw_mosaic, model, device, args.tile_size, args.overlap
    )
    unet_rgb = render_after_denoising(
        unet_raw, dng, defect_mask, lsc_gain, source_illuminant, cp
    )
    unet_time = time.perf_counter() - t_unet

    classical_path = args.output_dir / f"{stem}_classical_nlm.png"
    unet_path = args.output_dir / f"{stem}_unet.png"
    comparison_path = args.output_dir / f"{stem}_comparison.png"
    save_rgb(classical_rgb, classical_path)
    save_rgb(unet_rgb, unet_path)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].imshow(classical_rgb)
    axes[0].set_title("Classical ISP (NLM)")
    axes[1].imshow(unet_rgb)
    axes[1].set_title("Learned ISP (U-Net)")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(input_path.name)
    fig.tight_layout()
    fig.savefig(comparison_path, dpi=160, bbox_inches="tight")
    display_figure(fig, no_display=args.no_display)

    print("\nSaved outputs:")
    print(f"  Classical NLM: {classical_path}")
    print(f"  U-Net:         {unet_path}")
    print(f"  Final comparison: {comparison_path}")
    print(f"  Intermediate stage figures: {stages_dir}")
    print(f"\nNLM denoising time: {classical_time_denoise:.2f} s")
    print(f"NLM downstream rendering time: {classical_time_render:.2f} s")
    print(f"NLM total path time: {classical_time:.2f} s")
    print(f"U-Net path time (denoising + downstream ISP): {unet_time:.2f} s")
    print(f"RAW decode + processing + visualizations: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
