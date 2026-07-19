#!/usr/bin/env python3
"""
Create MP4 animations of 2D Langevin sampling for:
1. A single Gaussian
2. A three-component Gaussian mixture
3. A donut-shaped ring distribution

Update rule:
    X_{k+1} = X_k + (epsilon / 2) * grad(log p(X_k))
                    + sqrt(epsilon) * Z_k
    where Z_k ~ N(0, I).

Example:
    python langevin_2d_video.py --n 500

Requirements:
    pip install numpy matplotlib
    ffmpeg must be installed and available on PATH.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np


Array = np.ndarray


@dataclass
class Distribution2D:
    name: str
    score: Callable[[Array], Array]
    density: Callable[[Array], Array]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    initial: Array
    default_epsilon: float


def gaussian_pdf(points: Array, mean: Array, covariance: Array) -> Array:
    delta = points - mean
    inv_cov = np.linalg.inv(covariance)
    det_cov = np.linalg.det(covariance)
    exponent = -0.5 * np.einsum("...i,ij,...j->...", delta, inv_cov, delta)
    return np.exp(exponent) / (2.0 * np.pi * np.sqrt(det_cov))


def make_single_gaussian() -> Distribution2D:
    mean = np.array([1.0, -0.5])
    covariance = np.array([[1.4, 0.75], [0.75, 0.9]])
    inv_covariance = np.linalg.inv(covariance)

    # p(x) = N(x; mu, Sigma)
    #
    # log p(x)
    #   = constant - 1/2 (x - mu)^T Sigma^{-1} (x - mu)
    #
    # Therefore:
    #   grad_x log p(x) = -Sigma^{-1}(x - mu)
    def score(x: Array) -> Array:
        return -inv_covariance @ (x - mean)

    def density(points: Array) -> Array:
        return gaussian_pdf(points, mean, covariance)

    return Distribution2D(
        name="single_gaussian",
        score=score,
        density=density,
        xlim=(-4.5, 5.5),
        ylim=(-4.5, 4.5),
        initial=np.array([-4.0, 3.5]),
        default_epsilon=0.08,
    )


def make_three_gaussian_mixture() -> Distribution2D:
    means = np.array([
        [-2.5, -1.5],
        [2.4, -1.0],
        [0.0, 2.6],
    ])
    covariances = np.array([
        [[0.65, 0.15], [0.15, 0.55]],
        [[0.75, -0.20], [-0.20, 0.55]],
        [[0.55, 0.00], [0.00, 0.75]],
    ])
    inverse_covariances = np.linalg.inv(covariances)
    weights = np.array([0.34, 0.33, 0.33])

    # p(x) = sum_j pi_j N_j(x)
    #
    # For component j:
    #   grad_x log N_j(x) = -Sigma_j^{-1}(x - mu_j)
    #
    # For the mixture:
    #   grad_x log p(x)
    #     = sum_j r_j(x) [-Sigma_j^{-1}(x - mu_j)]
    #
    # where:
    #   r_j(x) = pi_j N_j(x) / sum_l pi_l N_l(x)
    #
    # These r_j(x) are the position-dependent responsibilities.
    def score(x: Array) -> Array:
        component_densities = np.array([
            gaussian_pdf(x, means[j], covariances[j])
            for j in range(len(weights))
        ])
        numerators = weights * component_densities
        denominator = max(float(np.sum(numerators)), 1e-300)
        responsibilities = numerators / denominator

        component_scores = np.array([
            -inverse_covariances[j] @ (x - means[j])
            for j in range(len(weights))
        ])
        return np.sum(responsibilities[:, None] * component_scores, axis=0)

    def density(points: Array) -> Array:
        result = np.zeros(points.shape[:-1], dtype=float)
        for weight, mean, covariance in zip(weights, means, covariances):
            result += weight * gaussian_pdf(points, mean, covariance)
        return result

    return Distribution2D(
        name="three_mode_gaussian_mixture",
        score=score,
        density=density,
        xlim=(-5.5, 5.5),
        ylim=(-4.5, 5.5),
        initial=np.array([-4.8, 4.4]),
        default_epsilon=0.035,
    )


def make_ring_distribution() -> Distribution2D:
    target_radius = 2.7
    radial_std = 0.38

    # p(x) proportional to
    #   exp[-(||x|| - R)^2 / (2 sigma_r^2)]
    #
    # Let r = ||x||. Then:
    #   log p(x) = constant - (r - R)^2 / (2 sigma_r^2)
    #
    # Since:
    #   grad_x r = x / r,
    #
    # we get:
    #   grad_x log p(x)
    #     = -(r - R) / sigma_r^2 * x / r
    #
    # At r = 0, x/r is undefined, so the code uses a tiny safe radius.
    def score(x: Array) -> Array:
        radius = float(np.linalg.norm(x))
        safe_radius = max(radius, 1e-12)
        return (
            -(radius - target_radius)
            / (radial_std**2)
            * (x / safe_radius)
        )

    def density(points: Array) -> Array:
        radii = np.linalg.norm(points, axis=-1)
        return np.exp(-0.5 * ((radii - target_radius) / radial_std) ** 2)

    return Distribution2D(
        name="donut_ring",
        score=score,
        density=density,
        xlim=(-4.5, 4.5),
        ylim=(-4.5, 4.5),
        initial=np.array([0.25, 0.15]),
        default_epsilon=0.025,
    )


def simulate_langevin(
    distribution: Distribution2D,
    n_steps: int,
    epsilon: float,
    rng: np.random.Generator,
) -> Array:
    path = np.empty((n_steps + 1, 2), dtype=float)
    path[0] = distribution.initial

    for k in range(n_steps):
        x_k = path[k]
        z_k = rng.normal(size=2)
        path[k + 1] = (
            x_k
            + 0.5 * epsilon * distribution.score(x_k)
            + np.sqrt(epsilon) * z_k
        )

    return path


def make_density_grid(
    distribution: Distribution2D,
    grid_size: int = 220,
) -> tuple[Array, Array, Array]:
    xs = np.linspace(*distribution.xlim, grid_size)
    ys = np.linspace(*distribution.ylim, grid_size)
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx, yy], axis=-1)
    zz = distribution.density(points)
    return xx, yy, zz


def create_animation(
    distribution: Distribution2D,
    path: Array,
    epsilon: float,
    fps: int,
    output_path: Path,
) -> None:
    xx, yy, zz = make_density_grid(distribution)

    # Keep the canvas geometry fixed for every video frame.  Matplotlib's
    # constrained-layout engine runs again on every draw; because the suptitle
    # changes during the animation, that can make the axes drift vertically.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.subplots_adjust(
        left=0.07,
        right=0.96,
        bottom=0.11,
        top=0.84,
        wspace=0.30,
    )
    ax_left, ax_right = axes

    # Left panel: target density and connected trajectory.
    contour_left = ax_left.contourf(xx, yy, zz, levels=35)
    fig.colorbar(
        contour_left,
        ax=ax_left,
        shrink=0.82,
        label="Unnormalized density",
    )
    trajectory_color = "#ff4d6d"
    trajectory_line, = ax_left.plot(
        [],
        [],
        color=trajectory_color,
        linewidth=1.8,
        alpha=0.62,
    )
    current_point, = ax_left.plot(
        [],
        [],
        color=trajectory_color,
        marker="o",
        markeredgecolor="white",
        markeredgewidth=0.9,
        markersize=7,
        linestyle="None",
    )
    ax_left.plot(
        [path[0, 0]],
        [path[0, 1]],
        marker="s",
        markersize=7,
        linestyle="None",
        label="Initial point",
    )
    ax_left.set_title("Target density + connected trajectory")
    ax_left.set_xlabel("$x_1$")
    ax_left.set_ylabel("$x_2$")
    ax_left.set_xlim(distribution.xlim)
    ax_left.set_ylim(distribution.ylim)
    ax_left.set_aspect("equal", adjustable="box")
    ax_left.legend(loc="upper right")

    # Right panel: accumulated samples marked X.
    ax_right.contourf(xx, yy, zz, levels=35, alpha=0.35)
    sample_scatter = ax_right.scatter([], [], marker="x", s=28, linewidths=1.2)
    ax_right.set_title("Accumulated Langevin samples")
    ax_right.set_xlabel("$x_1$")
    ax_right.set_ylabel("$x_2$")
    ax_right.set_xlim(distribution.xlim)
    ax_right.set_ylim(distribution.ylim)
    ax_right.set_aspect("equal", adjustable="box")

    # Use a fixed position so changing title text cannot affect the panels.
    title = fig.suptitle("", x=0.5, y=0.95)

    def update(k: int) -> None:
        trajectory_line.set_data(path[: k + 1, 0], path[: k + 1, 1])
        current_point.set_data([path[k, 0]], [path[k, 1]])

        # path[0] is the chosen initial point, not a produced sample.
        sample_scatter.set_offsets(path[1 : k + 1])

        title.set_text(
            f"{distribution.name.replace('_', ' ').title()}  |  "
            f"step {k}/{len(path) - 1}  |  epsilon={epsilon:g}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Render ordinary, identically sized PNG files first.  This keeps frame
    # generation separate from video encoding and avoids animation layout
    # machinery entirely.
    try:
        with tempfile.TemporaryDirectory(prefix="langevin_frames_") as temp_dir:
            frame_dir = Path(temp_dir)

            for k in range(1, len(path)):
                update(k)
                fig.canvas.draw()
                fig.savefig(
                    frame_dir / f"frame_{k:06d}.png",
                    dpi=130,
                    facecolor=fig.get_facecolor(),
                )

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-start_number",
                    "1",
                    "-i",
                    str(frame_dir / "frame_%06d.png"),
                    "-c:v",
                    "libx264",
                    "-b:v",
                    "2400k",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-pix_fmt",
                    "yuv420p",
                    "-metadata",
                    f"title=Langevin sampling: {distribution.name}",
                    str(output_path),
                ],
                check=True,
            )
    finally:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create 2D Langevin sampling MP4 animations."
    )
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="Number of Langevin updates and video frames.",
    )
    parser.add_argument(
        "--distribution",
        choices=("all", "single", "mixture", "ring"),
        default="all",
        help="Which distribution to animate. Default: all.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=None,
        help="Step size. If omitted, a distribution-specific default is used.",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("langevin_videos"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.n <= 0:
        raise ValueError("--n must be positive.")
    if args.epsilon is not None and args.epsilon <= 0:
        raise ValueError("--epsilon must be positive.")
    if args.fps <= 0:
        raise ValueError("--fps must be positive.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install ffmpeg before creating MP4 files."
        )

    available = {
        "single": make_single_gaussian(),
        "mixture": make_three_gaussian_mixture(),
        "ring": make_ring_distribution(),
    }

    selected_keys = (
        list(available)
        if args.distribution == "all"
        else [args.distribution]
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_sequence = np.random.SeedSequence(args.seed)
    child_sequences = seed_sequence.spawn(len(selected_keys))

    for key, child_sequence in zip(selected_keys, child_sequences):
        distribution = available[key]
        epsilon = (
            args.epsilon
            if args.epsilon is not None
            else distribution.default_epsilon
        )
        rng = np.random.default_rng(child_sequence)

        print(
            f"Simulating {distribution.name}: "
            f"N={args.n}, epsilon={epsilon:g}"
        )
        path = simulate_langevin(distribution, args.n, epsilon, rng)

        output_path = (
            args.output_dir
            / f"{distribution.name}_epsilon_{epsilon:g}.mp4"
        )
        print(f"Writing {output_path} ...")
        create_animation(
            distribution=distribution,
            path=path,
            epsilon=epsilon,
            fps=args.fps,
            output_path=output_path,
        )

    print("Done.")


if __name__ == "__main__":
    main()
