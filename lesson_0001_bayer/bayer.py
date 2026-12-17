"""Save the Bayer mosaic and a simple 2x2-block RGB reconstruction.

Install: python3 -m pip install rawpy numpy matplotlib
Run:     python3 bayer.py [path/to/image.NEF]

Each non-overlapping 2x2 Bayer block becomes one RGB pixel: copy R and B,
and average the two greens. Output height and width are each halved.
Channel-specific black/white normalization is followed by block demosaicing,
white balance, then linear sRGB conversion. Step 0 visualizes the Bayer input
as a mosaic; steps 1–3 show the result of each named action in linear light.
Step 4 adjusts brightness using one shared minimum/maximum scale.
Step 5 gently lifts the brightness curve midpoint from 0.5 to 0.7.
This creative curve is not the standard sRGB display transfer function.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rawpy


def orient_image(image, flip):
    """Apply LibRaw's orientation flags only when displaying/exporting."""
    # Reverse sensor rows/columns before transposing: 6 means 90° CW,
    # while 5 means 90° CCW (LibRaw's orientation convention).
    if flip & 2:
        image = image[::-1, :, :]
    if flip & 1:
        image = image[:, ::-1, :]
    if flip & 4:
        image = image.transpose(1, 0, 2)
    return image


def camera_to_linear_srgb_matrix(rgb_xyz, labels):
    """Build LibRaw's neutral-preserving transform for white-balanced RGB.

    Despite rawpy's name, LibRaw's cam_xyz coefficients map XYZ to camera
    responses. Follow cam_xyz_coeff: compose with sRGB-to-XYZ, normalize
    each camera response to neutral, then invert. This is a basic fixed
    camera calibration, not an illuminant-interpolated color profile.
    """
    srgb_to_xyz = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    rows = []
    for label in "RGB":
        candidates = [i for i, name in enumerate(labels)
                      if name == label and np.any(rgb_xyz[i])]
        if not candidates:
            raise ValueError(f"Missing camera calibration for {label}")
        rows.append(rgb_xyz[candidates[0]])
    srgb_to_camera = np.array(rows, dtype=np.float64) @ srgb_to_xyz
    neutral = srgb_to_camera.sum(axis=1)
    if not np.all(np.isfinite(srgb_to_camera)) or np.any(neutral <= 0):
        raise ValueError("Invalid camera color calibration")
    srgb_to_camera /= neutral[:, None]
    if np.linalg.matrix_rank(srgb_to_camera) != 3:
        raise ValueError("Camera color calibration is singular")
    return np.linalg.inv(srgb_to_camera).astype(np.float32)


def demosaic_2x2(values, pattern):
    """Copy R/B and average G within each non-overlapping Bayer block."""
    height, width = (size // 2 * 2 for size in values.shape)
    # Ignore any trailing odd row/column that cannot form a complete block.
    rgb = np.zeros((height // 2, width // 2, 3), dtype=np.float32)
    for row in range(2):
        for col in range(2):
            label = pattern[row, col]
            channel = "RGB".index(label)
            weight = 0.5 if label == "G" else 1.0
            rgb[..., channel] += weight * values[row:height:2, col:width:2]
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        default=Path(__file__).with_name("DSC_1225.NEF"))
    args = parser.parse_args()

    with rawpy.imread(str(args.input)) as raw:
        data = raw.raw_image_visible.copy()
        # Use the visible area's pattern: the sensor margins can shift its phase.
        colors = raw.raw_colors_visible.copy()
        labels = np.array(list(raw.color_desc.decode("ascii")))
        white = float(raw.white_level)
        black_levels = np.array(raw.black_level_per_channel, dtype=np.float32)
        channel_whites = raw.camera_white_level_per_channel
        white_levels = np.full(black_levels.shape, white, dtype=np.float32)
        if channel_whites is not None:
            for index, level in enumerate(channel_whites):
                if level is not None and level > black_levels[index]:
                    white_levels[index] = level
        gains = np.array(raw.camera_whitebalance, dtype=np.float32)
        rgb_xyz = raw.rgb_xyz_matrix.copy()
        orientation = raw.sizes.flip

    if data.ndim != 2:
        raise ValueError("Expected a 2D Bayer sensor array")
    pattern = labels[colors[:2, :2]]
    if sorted(pattern.ravel()) != ["B", "G", "G", "R"]:
        raise ValueError(f"Expected a 2x2 RGB Bayer pattern, got {pattern}")

    # 1. Remove the baseline and normalize by the calibrated sensor range.
    # Convert to float first to avoid unsigned integer subtraction underflow.
    black = black_levels[colors]
    if np.any(white_levels <= black_levels):
        raise ValueError("White level must exceed channel black levels")
    white_map = white_levels[colors]
    values = np.clip((data.astype(np.float32) - black) / (white_map - black), 0, 1)

    output_dir = args.input.parent
    jpeg_options = {"quality": 100, "subsampling": 0}
    def save_step(name, image):
        plt.imsave(output_dir / name, orient_image(image, orientation),
                   pil_kwargs=jpeg_options)
    # Step 0: visualize the normalized Bayer samples as a mosaic.
    mosaic = np.zeros((*data.shape, 3), dtype=np.float32)
    for channel, label in enumerate("RGB"):
        mask = labels[colors] == label
        mosaic[..., channel][mask] = values[mask]
    save_step("step_0_mosaic.jpg", mosaic)

    rgb = demosaic_2x2(values, pattern)
    # Step 1: half-resolution RGB reconstructed from 2x2 blocks.
    before_wb_preview = np.clip(rgb, 0, 1)
    save_step("step_1_demosaic_2x2.jpg", before_wb_preview)

    # Choose the brightest complete 128x128 sensor tile by mean brightness.
    # Search in demosaiced coordinates, where each pixel represents 2x2 sites.
    patch_size = min(64, rgb.shape[0], rgb.shape[1])
    if patch_size < 1:
        raise ValueError("Image is too small for a demosaiced patch")
    brightness = rgb.mean(axis=2)
    best_score, best_y, best_x = -np.inf, 0, 0
    for y in range(0, rgb.shape[0] - patch_size + 1, patch_size):
        for x in range(0, rgb.shape[1] - patch_size + 1, patch_size):
            score = float(brightness[y:y + patch_size, x:x + patch_size].mean())
            if score > best_score:
                best_score, best_y, best_x = score, y, x
    y, x = best_y, best_x
    mosaic_patch = mosaic[2*y:2*(y + patch_size), 2*x:2*(x + patch_size)]
    rgb_patch = before_wb_preview[y:y + patch_size, x:x + patch_size]
    # Nearest-neighbor enlargement exposes cells without smoothing; both
    # exports cover exactly the same scene area and have equal dimensions.
    save_step("step_0_mosaic_zoom.jpg", mosaic_patch.repeat(4, axis=0).repeat(4, axis=1))
    save_step("step_1_demosaic_zoom.jpg", rgb_patch.repeat(8, axis=0).repeat(8, axis=1))
    print(f"Zoom sensor patch: row={2*y}, col={2*x}, size={2*patch_size}x{2*patch_size}")

    # Camera WB entries use channel IDs, not Bayer block positions.
    # Some files omit the second green gain; use the other green's gain.
    used_channels = np.unique(colors)
    valid_green = [i for i in used_channels
                   if labels[i] == "G" and np.isfinite(gains[i]) and gains[i] > 0]
    if not valid_green:
        raise ValueError("Camera white balance has no valid green gain")
    green_gain = float(np.mean(gains[valid_green]))
    for i in used_channels:
        if labels[i] == "G" and (not np.isfinite(gains[i]) or gains[i] <= 0):
            gains[i] = green_gain
    if np.any(~np.isfinite(gains[used_channels])) or np.any(gains[used_channels] <= 0):
        raise ValueError("Camera white balance is missing valid channel gains")
    gains /= green_gain
    # The demosaiced image has one G channel; combine the two green gains.
    rgb_gains = np.array([np.mean(gains[[i for i in used_channels
                                        if labels[i] == label]])
                          for label in "RGB"], dtype=np.float32)
    rgb *= rgb_gains
    # Step 2: white-balanced camera RGB, with no intermediate clipping.
    before_srgb_preview = np.clip(rgb, 0, 1)
    save_step("step_2_white_balance.jpg", before_srgb_preview)

    camera_to_srgb = camera_to_linear_srgb_matrix(rgb_xyz, labels)
    linear_srgb = rgb @ camera_to_srgb.T
    srgb_preview = np.clip(linear_srgb, 0, 1)
    save_step("step_3_to_sRGB.jpg", srgb_preview)

    # One shared stretch maps the smallest channel sample to black and
    # the largest to white; use float data before preview clipping.
    low, high = float(linear_srgb.min()), float(linear_srgb.max())
    adjusted = ((linear_srgb - low) / (high - low) if high > low
                else np.zeros_like(linear_srgb))
    adjusted = np.clip(adjusted, 0, 1)
    save_step("step_4_adjust_brightness.jpg", adjusted)

    # Smooth curve through black (0, 0), midpoint (0.5, 0.7), and white (1, 1).
    # Scale RGB together using the pixel's peak channel to preserve ratios.
    # A lift of 0 leaves the image unchanged; keep it within [0, 0.25]
    # so the curve remains monotonic and stays within the output range.
    midpoint_lift = 0.3
    peak = adjusted.max(axis=2, keepdims=True)
    lift_gain = 1 + 4 * midpoint_lift * (1 - peak)
    lifted = np.clip(adjusted * lift_gain, 0, 1)
    save_step("step_5_lift_midtones.jpg", lifted)

    print(f"Visible RAW: {data.shape}, {data.dtype}; pattern:\n{pattern}")
    print(f"Channel order: {''.join(labels)}; normalized WB gains: {gains}")
    print(f"Camera to linear sRGB matrix:\n{camera_to_srgb}")
    print(f"Brightness stretch: [{low:.6f}, {high:.6f}] -> [0, 1]")
    print(f"Saved step_0 through step_5 JPEGs in {output_dir}")



if __name__ == "__main__":
    main()
