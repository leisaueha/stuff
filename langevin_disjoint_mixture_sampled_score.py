#!/usr/bin/env python3
"""
Visualize the disconnected-mixture problem for Langevin sampling.

The script creates:

1. disjoint_mixture.mp4
   Two hard-support truncated Gaussian components. Their supports do not overlap.
   The score inside either component is independent of the mixture weight.
   Walkers cannot cross the zero-density gap, so their final proportions are
   determined by initialization rather than by lambda.

2. smoothed_sigma_<sigma>.mp4
   The same target after convolution with Gaussian noise of standard deviation
   sigma. Smoothing creates overlap. The score is estimated from samples of the
   two original components using a Monte Carlo Gaussian KDE, so the sampler
   never reads the score from the visualization grid.

The Langevin update follows the convention used in the earlier videos:

    x_{k+1} = x_k + (epsilon / 2) * score(x_k)
                    + sqrt(epsilon) * Normal(0, I)

Dependencies:
    python -m pip install numpy scipy matplotlib

FFmpeg must also be installed:
    macOS:  brew install ffmpeg
    Ubuntu: sudo apt-get install ffmpeg
"""

from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Grid:
    xs: np.ndarray
    ys: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float
    xmin: float
    xmax: float
    ymin: float
    ymax: float


@dataclass
class DensityFields:
    component_a: np.ndarray
    component_b: np.ndarray
    mixture: np.ndarray


@dataclass
class Simulation:
    snapshots: np.ndarray
    snapshot_steps: np.ndarray
    current_a_mass: np.ndarray
    running_a_mass: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate Langevin sampling for a disconnected mixture before and after Gaussian smoothing."
    )
    parser.add_argument(
        "-N",
        "--steps",
        type=int,
        default=1000,
        help="Number of Langevin steps. Default: 1000.",
    )
    parser.add_argument(
        "--num-walkers",
        type=int,
        default=300,
        help="Number of parallel Langevin walkers. Default: 300.",
    )
    parser.add_argument(
        "--lambda-a",
        type=float,
        default=0.80,
        help="True probability mass of component A. Default: 0.80.",
    )
    parser.add_argument(
        "--init-frac-a",
        type=float,
        default=0.50,
        help="Initial fraction of walkers in component A. Default: 0.50.",
    )
    parser.add_argument(
        "--sigmas",
        type=float,
        nargs="+",
        default=[0.25, 0.75, 1.50],
        help="Gaussian smoothing noise levels. Default: 0.25 0.75 1.50.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.03,
        help="Langevin epsilon. Default: 0.03.",
    )
    parser.add_argument(
        "--burn-in",
        type=int,
        default=200,
        help="Do not add samples to the right panel before this step. Default: 200.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="Record one animation frame every this many steps. Default: 5.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Output video frame rate. Default: 30.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=120,
        help="Output video resolution multiplier. Default: 120.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed. Default: 7.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("langevin_mixture_sampled_score_videos"),
        help=(
            "Output directory. Default: "
            "langevin_mixture_sampled_score_videos."
        ),
    )
    parser.add_argument(
        "--grid-nx",
        type=int,
        default=401,
        help="Number of horizontal density-grid points. Default: 401.",
    )
    parser.add_argument(
        "--grid-ny",
        type=int,
        default=301,
        help="Number of vertical density-grid points. Default: 301.",
    )
    parser.add_argument(
        "--max-accumulated",
        type=int,
        default=30000,
        help="Maximum number of accumulated points drawn on the right. Default: 30000.",
    )
    parser.add_argument(
        "--kde-reference-samples",
        type=int,
        default=1000,
        help=(
            "Reference samples drawn from each component for the Monte Carlo "
            "KDE score. Default: 1000."
        ),
    )
    parser.add_argument(
        "--kde-batch-size",
        type=int,
        default=50,
        help="Number of walkers scored per KDE batch. Default: 50.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.steps <= 0:
        raise ValueError("--steps must be positive.")
    if args.num_walkers <= 1:
        raise ValueError("--num-walkers must be greater than 1.")
    if not 0.0 < args.lambda_a < 1.0:
        raise ValueError("--lambda-a must be strictly between 0 and 1.")
    if not 0.0 <= args.init_frac_a <= 1.0:
        raise ValueError("--init-frac-a must be between 0 and 1.")
    if any(sigma <= 0.0 for sigma in args.sigmas):
        raise ValueError("Every value passed to --sigmas must be positive.")
    if args.step_size <= 0.0:
        raise ValueError("--step-size must be positive.")
    if args.frame_stride <= 0:
        raise ValueError("--frame-stride must be positive.")
    if args.burn_in < 0:
        raise ValueError("--burn-in cannot be negative.")
    if args.grid_nx < 101 or args.grid_ny < 101:
        raise ValueError("Use at least 101 grid points along each dimension.")
    if args.kde_reference_samples <= 0:
        raise ValueError("--kde-reference-samples must be positive.")
    if args.kde_batch_size <= 0:
        raise ValueError("--kde-batch-size must be positive.")


def make_grid(nx: int, ny: int) -> Grid:
    xmin, xmax = -6.5, 6.5
    ymin, ymax = -4.0, 4.0

    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    X, Y = np.meshgrid(xs, ys)

    return Grid(
        xs=xs,
        ys=ys,
        X=X,
        Y=Y,
        dx=float(xs[1] - xs[0]),
        dy=float(ys[1] - ys[0]),
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
    )


def normalize_density(density: np.ndarray, grid: Grid) -> np.ndarray:
    mass = float(np.sum(density) * grid.dx * grid.dy)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("Density has invalid numerical mass.")
    return density / mass


def make_disjoint_components(
    grid: Grid,
    centers: np.ndarray,
    component_std: float,
    support_radius: float,
    lambda_a: float,
) -> DensityFields:
    components: list[np.ndarray] = []

    for center in centers:
        radius_sq = (grid.X - center[0]) ** 2 + (grid.Y - center[1]) ** 2

        # Truncated Gaussian: positive only within a disk of support_radius.
        density = np.exp(-radius_sq / (2.0 * component_std**2))
        density *= radius_sq <= support_radius**2
        components.append(normalize_density(density, grid))

    component_a, component_b = components
    mixture = lambda_a * component_a + (1.0 - lambda_a) * component_b

    return DensityFields(
        component_a=component_a,
        component_b=component_b,
        mixture=mixture,
    )


def smooth_components(
    disjoint: DensityFields,
    grid: Grid,
    sigma: float,
    lambda_a: float,
) -> DensityFields:
    # scipy.ndimage arrays are indexed [y, x], hence sigma=(sigma_y, sigma_x).
    sigma_pixels = (sigma / grid.dy, sigma / grid.dx)

    component_a = gaussian_filter(
        disjoint.component_a,
        sigma=sigma_pixels,
        mode="constant",
        cval=0.0,
        truncate=5.0,
    )
    component_b = gaussian_filter(
        disjoint.component_b,
        sigma=sigma_pixels,
        mode="constant",
        cval=0.0,
        truncate=5.0,
    )

    component_a = normalize_density(component_a, grid)
    component_b = normalize_density(component_b, grid)
    mixture = lambda_a * component_a + (1.0 - lambda_a) * component_b
    mixture = normalize_density(mixture, grid)

    return DensityFields(
        component_a=component_a,
        component_b=component_b,
        mixture=mixture,
    )


def interpolate_grid(field: np.ndarray, points: np.ndarray, grid: Grid) -> np.ndarray:
    cols = (points[:, 0] - grid.xmin) / grid.dx
    rows = (points[:, 1] - grid.ymin) / grid.dy

    return map_coordinates(
        field,
        [rows, cols],
        order=1,
        mode="nearest",
    )


def sample_truncated_gaussian(
    center: np.ndarray,
    count: int,
    component_std: float,
    support_radius: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if count == 0:
        return np.empty((0, 2), dtype=float)

    accepted: list[np.ndarray] = []
    accepted_count = 0

    while accepted_count < count:
        remaining = count - accepted_count
        proposal_count = max(2 * remaining, 32)
        proposals = center + rng.normal(
            loc=0.0,
            scale=component_std,
            size=(proposal_count, 2),
        )
        keep = np.linalg.norm(proposals - center, axis=1) <= support_radius
        kept = proposals[keep]
        if len(kept):
            accepted.append(kept)
            accepted_count += len(kept)

    return np.concatenate(accepted, axis=0)[:count]


def mixture_score_kde(
    points: np.ndarray,
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    lambda_a: float,
    sigma: float,
    batch_size: int,
) -> np.ndarray:
    """Estimate grad(log p_sigma) from component samples with a Gaussian KDE."""
    if sigma <= 0.0:
        raise ValueError("The sampled KDE score requires sigma > 0.")

    scores = np.empty_like(points)
    sigma_sq = sigma * sigma
    log_scale_a = math.log(lambda_a / len(samples_a))
    log_scale_b = math.log((1.0 - lambda_a) / len(samples_b))

    for start in range(0, len(points), batch_size):
        stop = min(start + batch_size, len(points))
        batch = points[start:stop]

        # diff has shape [walkers in batch, reference samples, dimensions].
        diff_a = samples_a[None, :, :] - batch[:, None, :]
        diff_b = samples_b[None, :, :] - batch[:, None, :]

        logw_a = (
            log_scale_a
            - np.sum(diff_a * diff_a, axis=2) / (2.0 * sigma_sq)
        )
        logw_b = (
            log_scale_b
            - np.sum(diff_b * diff_b, axis=2) / (2.0 * sigma_sq)
        )

        # A shared shift per walker prevents underflow without changing the
        # numerator/denominator ratio.
        shift = np.maximum(
            np.max(logw_a, axis=1),
            np.max(logw_b, axis=1),
        )
        w_a = np.exp(logw_a - shift[:, None])
        w_b = np.exp(logw_b - shift[:, None])

        denominator = np.sum(w_a, axis=1) + np.sum(w_b, axis=1)
        numerator = (
            np.sum(w_a[:, :, None] * diff_a, axis=1)
            + np.sum(w_b[:, :, None] * diff_b, axis=1)
        )
        scores[start:stop] = numerator / (
            sigma_sq * denominator[:, None]
        )

    return scores


def initialize_walkers(
    num_walkers: int,
    init_frac_a: float,
    centers: np.ndarray,
    component_std: float,
    support_radius: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    num_a = int(round(num_walkers * init_frac_a))
    num_b = num_walkers - num_a

    points_a = sample_truncated_gaussian(
        centers[0], num_a, component_std, support_radius, rng
    )
    points_b = sample_truncated_gaussian(
        centers[1], num_b, component_std, support_radius, rng
    )

    points = np.concatenate([points_a, points_b], axis=0)
    labels = np.concatenate(
        [
            np.zeros(num_a, dtype=np.int64),
            np.ones(num_b, dtype=np.int64),
        ]
    )

    permutation = rng.permutation(num_walkers)
    return points[permutation], labels[permutation]


def snapshot_indices(steps: int, frame_stride: int) -> np.ndarray:
    indices = np.arange(0, steps + 1, frame_stride, dtype=int)
    if indices[-1] != steps:
        indices = np.append(indices, steps)
    return indices


def simulate_disjoint(
    *,
    steps: int,
    num_walkers: int,
    init_frac_a: float,
    step_size: float,
    frame_stride: int,
    centers: np.ndarray,
    component_std: float,
    support_radius: float,
    seed: int,
) -> Simulation:
    rng = np.random.default_rng(seed)
    points, labels = initialize_walkers(
        num_walkers,
        init_frac_a,
        centers,
        component_std,
        support_radius,
        rng,
    )

    saved_steps = snapshot_indices(steps, frame_stride)
    snapshots = np.empty((len(saved_steps), num_walkers, 2), dtype=float)
    current_a_mass = np.empty(len(saved_steps), dtype=float)
    running_a_mass = np.empty(len(saved_steps), dtype=float)

    # labels: 0 means A, 1 means B.
    fixed_a_fraction = float(np.mean(labels == 0))

    snapshots[0] = points
    current_a_mass[0] = fixed_a_fraction
    running_a_mass[0] = fixed_a_fraction

    next_snapshot = 1
    print_every = max(1, steps // 10)

    for step in range(1, steps + 1):
        own_centers = centers[labels]

        # Inside either disconnected component:
        #
        # log(lambda * p_A(x)) = log(lambda) + log p_A(x)
        #
        # and gradient_x log(lambda) = 0. Therefore lambda never appears.
        score = -(points - own_centers) / component_std**2

        proposals = (
            points
            + 0.5 * step_size * score
            + math.sqrt(step_size) * rng.normal(size=points.shape)
        )

        # Outside both supports, the target density is zero. Reject proposals
        # that cross the hard boundary. This numerical constraint prevents a
        # discrete Euler step from jumping across a region of zero density.
        remains_inside = (
            np.linalg.norm(proposals - own_centers, axis=1) <= support_radius
        )
        points[remains_inside] = proposals[remains_inside]

        if step % print_every == 0 or step == steps:
            print(
                f"[disjoint] step {step:>5}/{steps}: "
                f"estimated A mass={fixed_a_fraction:.3f}"
            )

        if next_snapshot < len(saved_steps) and step == saved_steps[next_snapshot]:
            snapshots[next_snapshot] = points
            current_a_mass[next_snapshot] = fixed_a_fraction
            running_a_mass[next_snapshot] = fixed_a_fraction
            next_snapshot += 1

    return Simulation(
        snapshots=snapshots,
        snapshot_steps=saved_steps,
        current_a_mass=current_a_mass,
        running_a_mass=running_a_mass,
    )


def posterior_a_responsibility(
    points: np.ndarray,
    fields: DensityFields,
    grid: Grid,
    lambda_a: float,
) -> np.ndarray:
    density_a = interpolate_grid(fields.component_a, points, grid)
    density_b = interpolate_grid(fields.component_b, points, grid)

    weighted_a = lambda_a * density_a
    weighted_b = (1.0 - lambda_a) * density_b

    return weighted_a / np.maximum(weighted_a + weighted_b, 1e-300)


def simulate_smoothed(
    *,
    fields: DensityFields,
    grid: Grid,
    sigma: float,
    steps: int,
    num_walkers: int,
    init_frac_a: float,
    lambda_a: float,
    step_size: float,
    frame_stride: int,
    burn_in: int,
    centers: np.ndarray,
    component_std: float,
    support_radius: float,
    reference_samples_a: np.ndarray,
    reference_samples_b: np.ndarray,
    kde_batch_size: int,
    seed: int,
) -> Simulation:
    rng = np.random.default_rng(seed)
    points, _ = initialize_walkers(
        num_walkers,
        init_frac_a,
        centers,
        component_std,
        support_radius,
        rng,
    )

    saved_steps = snapshot_indices(steps, frame_stride)
    snapshots = np.empty((len(saved_steps), num_walkers, 2), dtype=float)
    current_a_mass = np.empty(len(saved_steps), dtype=float)
    running_a_mass = np.empty(len(saved_steps), dtype=float)

    initial_responsibility = posterior_a_responsibility(
        points, fields, grid, lambda_a
    )
    initial_mass = float(np.mean(initial_responsibility))

    snapshots[0] = points
    current_a_mass[0] = initial_mass
    running_a_mass[0] = initial_mass

    responsibility_sum = 0.0
    responsibility_count = 0
    next_snapshot = 1
    print_every = max(1, steps // 10)

    for step in range(1, steps + 1):
        score = mixture_score_kde(
            points=points,
            samples_a=reference_samples_a,
            samples_b=reference_samples_b,
            lambda_a=lambda_a,
            sigma=sigma,
            batch_size=kde_batch_size,
        )

        # Grid-tail gradients can be very large because q is numerically tiny.
        # This cap only protects against numerical explosions at the plot edge.
        score_norm = np.linalg.norm(score, axis=1)
        clip_mask = score_norm > 50.0
        if np.any(clip_mask):
            score[clip_mask] *= (50.0 / score_norm[clip_mask])[:, None]

        points += (
            0.5 * step_size * score
            + math.sqrt(step_size) * rng.normal(size=points.shape)
        )

        # Keep interpolation inside the finite plotting grid.
        points[:, 0] = np.clip(
            points[:, 0], grid.xmin + grid.dx, grid.xmax - grid.dx
        )
        points[:, 1] = np.clip(
            points[:, 1], grid.ymin + grid.dy, grid.ymax - grid.dy
        )

        responsibilities = posterior_a_responsibility(
            points, fields, grid, lambda_a
        )
        instantaneous_mass = float(np.mean(responsibilities))

        if step >= burn_in:
            responsibility_sum += float(np.sum(responsibilities))
            responsibility_count += len(responsibilities)

        if responsibility_count:
            running_mass = responsibility_sum / responsibility_count
        else:
            running_mass = instantaneous_mass

        if step % print_every == 0 or step == steps:
            print(
                f"[sigma={sigma:g}] step {step:>5}/{steps}: "
                f"current A mass={instantaneous_mass:.3f}, "
                f"running A mass={running_mass:.3f}, "
                f"target={lambda_a:.3f}"
            )

        if next_snapshot < len(saved_steps) and step == saved_steps[next_snapshot]:
            snapshots[next_snapshot] = points
            current_a_mass[next_snapshot] = instantaneous_mass
            running_a_mass[next_snapshot] = running_mass
            next_snapshot += 1

    return Simulation(
        snapshots=snapshots,
        snapshot_steps=saved_steps,
        current_a_mass=current_a_mass,
        running_a_mass=running_a_mass,
    )


def safe_sigma_string(sigma: float) -> str:
    return f"{sigma:g}".replace("-", "m").replace(".", "p")


def make_video(
    *,
    output_path: Path,
    title: str,
    fields: DensityFields,
    grid: Grid,
    simulation: Simulation,
    lambda_a: float,
    init_frac_a: float,
    burn_in: int,
    fps: int,
    dpi: int,
    max_accumulated: int,
    seed: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), constrained_layout=True)
    left_ax, right_ax = axes

    positive_density = fields.mixture[fields.mixture > 0.0]
    vmax = float(np.percentile(positive_density, 99.5))

    image_kwargs = dict(
        origin="lower",
        extent=[grid.xmin, grid.xmax, grid.ymin, grid.ymax],
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )

    left_ax.imshow(fields.mixture, **image_kwargs)
    right_ax.imshow(fields.mixture, alpha=0.32, **image_kwargs)

    # A few density contours make the overlap change easy to see.
    max_density = float(np.max(fields.mixture))
    contour_levels = np.linspace(0.08 * max_density, 0.92 * max_density, 7)
    left_ax.contour(
        grid.X,
        grid.Y,
        fields.mixture,
        levels=contour_levels,
        linewidths=0.7,
        colors="white",
        alpha=0.55,
    )
    right_ax.contour(
        grid.X,
        grid.Y,
        fields.mixture,
        levels=contour_levels,
        linewidths=0.6,
        colors="black",
        alpha=0.30,
    )

    left_ax.axvline(0.0, linewidth=0.8, linestyle="--", alpha=0.55)
    right_ax.axvline(0.0, linewidth=0.8, linestyle="--", alpha=0.40)

    current_scatter = left_ax.scatter(
        simulation.snapshots[0, :, 0],
        simulation.snapshots[0, :, 1],
        s=15,
        marker="o",
        facecolors="none",
        edgecolors="white",
        linewidths=0.7,
    )
    accumulated_scatter = right_ax.scatter(
        [],
        [],
        s=7,
        marker="x",
        linewidths=0.45,
        alpha=0.42,
    )

    left_ax.set_title("Current parallel Langevin walkers")
    right_ax.set_title("Accumulated samples after burn-in")

    for ax in axes:
        ax.set_xlim(grid.xmin, grid.xmax)
        ax.set_ylim(grid.ymin, grid.ymax)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")

    status_text = fig.suptitle("", fontsize=12)
    fig.text(
        0.5,
        0.01,
        (
            f"Target component-A mass λ={lambda_a:.2f}; "
            f"initial A fraction={init_frac_a:.2f}"
        ),
        ha="center",
        fontsize=10,
    )

    accumulated_chunks: list[np.ndarray] = []
    accumulated_count = 0
    rng = np.random.default_rng(seed + 10_000)

    def update(frame_index: int):
        nonlocal accumulated_count

        step = int(simulation.snapshot_steps[frame_index])
        current_points = simulation.snapshots[frame_index]
        current_scatter.set_offsets(current_points)

        if step >= burn_in:
            accumulated_chunks.append(current_points.copy())
            accumulated_count += len(current_points)

        if accumulated_chunks:
            accumulated = np.concatenate(accumulated_chunks, axis=0)

            if len(accumulated) > max_accumulated:
                keep = rng.choice(
                    len(accumulated),
                    size=max_accumulated,
                    replace=False,
                )
                accumulated = accumulated[keep]

            accumulated_scatter.set_offsets(accumulated)
        else:
            accumulated_scatter.set_offsets(np.empty((0, 2)))

        status_text.set_text(
            f"{title}\n"
            f"step {step}/{simulation.snapshot_steps[-1]}  |  "
            f"current estimated A mass={simulation.current_a_mass[frame_index]:.3f}  |  "
            f"running estimate={simulation.running_a_mass[frame_index]:.3f}"
        )

        return current_scatter, accumulated_scatter, status_text

    writer = animation.FFMpegWriter(
        fps=fps,
        metadata={
            "title": title,
            "artist": "Langevin mixture simulation",
        },
        bitrate=2400,
    )

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(simulation.snapshot_steps),
        interval=1000.0 / fps,
        blit=False,
        repeat=False,
    )

    print(f"Writing video: {output_path}")
    anim.save(output_path, writer=writer, dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found. Install it first, for example with "
            "`brew install ffmpeg` on macOS."
        )

    args.outdir.mkdir(parents=True, exist_ok=True)

    # The disks are disjoint:
    # center separation = 4.0 and 2 * support_radius = 2.5.
    centers = np.array([[-2.0, 0.0], [2.0, 0.0]], dtype=float)
    component_std = 0.55
    support_radius = 1.25

    reference_rng = np.random.default_rng(args.seed + 50_000)
    reference_samples_a = sample_truncated_gaussian(
        centers[0],
        args.kde_reference_samples,
        component_std,
        support_radius,
        reference_rng,
    )
    reference_samples_b = sample_truncated_gaussian(
        centers[1],
        args.kde_reference_samples,
        component_std,
        support_radius,
        reference_rng,
    )
    print(
        f"Using {args.kde_reference_samples} reference samples per component "
        "for the Monte Carlo KDE score."
    )

    grid = make_grid(args.grid_nx, args.grid_ny)
    disjoint_fields = make_disjoint_components(
        grid=grid,
        centers=centers,
        component_std=component_std,
        support_radius=support_radius,
        lambda_a=args.lambda_a,
    )

    print()
    print("=" * 72)
    print("DISJOINT TARGET")
    print(
        "The true A mass is "
        f"{args.lambda_a:.3f}, but the score cannot see lambda inside either "
        "disconnected support."
    )
    print("=" * 72)

    disjoint_simulation = simulate_disjoint(
        steps=args.steps,
        num_walkers=args.num_walkers,
        init_frac_a=args.init_frac_a,
        step_size=args.step_size,
        frame_stride=args.frame_stride,
        centers=centers,
        component_std=component_std,
        support_radius=support_radius,
        seed=args.seed,
    )

    disjoint_path = args.outdir / "disjoint_mixture.mp4"
    make_video(
        output_path=disjoint_path,
        title="Disconnected mixture: score loses the mixture weight",
        fields=disjoint_fields,
        grid=grid,
        simulation=disjoint_simulation,
        lambda_a=args.lambda_a,
        init_frac_a=args.init_frac_a,
        burn_in=args.burn_in,
        fps=args.fps,
        dpi=args.dpi,
        max_accumulated=args.max_accumulated,
        seed=args.seed,
    )

    for sigma_index, sigma in enumerate(args.sigmas):
        print()
        print("=" * 72)
        print(f"GAUSSIAN-SMOOTHED TARGET: sigma={sigma:g}")
        print(
            "Both smoothed components are now nonzero throughout the grid. "
            "What changes in practice is how substantial their overlap is."
        )
        print("=" * 72)

        smoothed_fields = smooth_components(
            disjoint=disjoint_fields,
            grid=grid,
            sigma=sigma,
            lambda_a=args.lambda_a,
        )

        smoothed_simulation = simulate_smoothed(
            fields=smoothed_fields,
            grid=grid,
            sigma=sigma,
            steps=args.steps,
            num_walkers=args.num_walkers,
            init_frac_a=args.init_frac_a,
            lambda_a=args.lambda_a,
            step_size=args.step_size,
            frame_stride=args.frame_stride,
            burn_in=args.burn_in,
            centers=centers,
            component_std=component_std,
            support_radius=support_radius,
            reference_samples_a=reference_samples_a,
            reference_samples_b=reference_samples_b,
            kde_batch_size=args.kde_batch_size,
            seed=args.seed + 100 * (sigma_index + 1),
        )

        sigma_name = safe_sigma_string(sigma)
        output_path = args.outdir / f"smoothed_sigma_{sigma_name}.mp4"

        make_video(
            output_path=output_path,
            title=(
                f"Gaussian-smoothed mixture: sigma={sigma:g} "
                "(sample-estimated KDE score)"
            ),
            fields=smoothed_fields,
            grid=grid,
            simulation=smoothed_simulation,
            lambda_a=args.lambda_a,
            init_frac_a=args.init_frac_a,
            burn_in=args.burn_in,
            fps=args.fps,
            dpi=args.dpi,
            max_accumulated=args.max_accumulated,
            seed=args.seed + 100 * (sigma_index + 1),
        )

    print()
    print("Finished. Videos:")
    for path in sorted(args.outdir.glob("*.mp4")):
        print(f"  {path}")


if __name__ == "__main__":
    main()
