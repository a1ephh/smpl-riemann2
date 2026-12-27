import os

from importlib_metadata import files
os.environ["GEOMSTATS_BACKEND"] = "pytorch"

import sys
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood
import glob


sys.path.append("riemann2")

from manifolds.hypersphere_vectorized import HypersphereVectorized
from manifolds.product_manifold_vectorized import ProductManifoldVectorized
from riemannsquared.models.wrapped_gplvm import WrappedGPLVM
from riemann2.riemannsquared.training.gplvm import train_wrapped_gplvm
from amass_data_loader import load_amass_clips


def compute_riemannian_geodesic(
    model,
    z_start: torch.Tensor,
    z_end: torch.Tensor,
    num_steps: int,
    num_iters: int = 30,
    lr: float = 0.05,
    var_weight: float = 1.0,
) -> torch.Tensor:
    alphas = torch.linspace(
        1.0 / (num_steps + 1),
        num_steps / (num_steps + 1),
        num_steps,
        dtype=torch.float64,
    ).unsqueeze(1)
    z_mid = ((1.0 - alphas) * z_start + alphas * z_end).detach().requires_grad_(True)
    optimizer = torch.optim.Adam([z_mid], lr=lr)

    z0 = z_start.unsqueeze(0).detach()
    z1 = z_end.unsqueeze(0).detach()

    for i in range(num_iters):
        optimizer.zero_grad()
        z_path = torch.cat([z0, z_mid, z1], dim=0)
        pred = model(z_path)
        mean = pred.mean
        var = pred.variance

        poses = mean.reshape(-1, 23, 4)
        dots = torch.clamp(torch.abs(torch.sum(poses[:-1] * poses[1:], dim=-1)), -1.0, 1.0)
        energy = torch.sum(4.0 * torch.acos(dots) ** 2)
        uncertainty = torch.mean(var)
        loss = energy + var_weight * uncertainty

        loss.backward()
        optimizer.step()

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Geodesic iter {i + 1:02d}/{num_iters} | loss: {loss.item():.4f}", flush=True)

    with torch.no_grad():
        return z_mid.detach()


def main():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Load data and cut gap [50:65]
    files = sorted(glob.glob("data/amass/*.npz"))[:3]
    full_data, _ = load_amass_clips(files, max_frames_per_clip=40, stride=4)
    gap_start, gap_end = 50, 65
    num_gap = gap_end - gap_start
    train_data = torch.cat([full_data[:gap_start], full_data[gap_end:]], dim=0)
    trajectory_indexes = [40, 50, 105]
    idx_start = gap_start - 1  # frame 49
    idx_end = gap_start        # frame 65 (shifted to index 50)

    # 2. Build & train WrappedGPLVM
    num_joints = 23
    product_manifold_smpl = ProductManifoldVectorized([HypersphereVectorized(3) for _ in range(num_joints)])
    tangent_space_dim = product_manifold_smpl.metric.tangent_space_dim

    basepoint = torch.tensor([1.0, 0.0, 0.0, 0.0] * num_joints, dtype=torch.float64)
    basepoint_function = lambda x: basepoint.unsqueeze(0).expand(
        x.shape[0], -1
    ).to(device=x.device, dtype=x.dtype)

    latent_dim = 2
    likelihood = MultitaskGaussianLikelihood(
        num_tasks=tangent_space_dim,
        noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
    )
    base_kernel = ScaleKernel(RBFKernel(ard_num_dims=latent_dim))
    tangent_kernel = MultitaskKernel(base_kernel, num_tasks=tangent_space_dim, rank=tangent_space_dim)

    model = WrappedGPLVM(
        latent_dim,
        product_manifold_smpl,
        basepoint_function,
        train_data,
        likelihood,
        tangent_kernel=tangent_kernel,
        trajectory_indexes=trajectory_indexes,
        initialization="pca",
    )

    print("Training WrappedGPLVM on 105 visible frames...")
    model = train_wrapped_gplvm(
        wgplvm=model,
        max_iterations=100,
        learning_rate=0.05,
        verbose=False,
    )

    model.eval()
    likelihood.eval()
    if hasattr(model, "latent_variable"):
        Z = model.latent_variable().detach()
    elif hasattr(model, "train_inputs") and model.train_inputs is not None:
        Z = model.train_inputs[0].detach()
    else:
        raise AttributeError("Could not locate latent coordinates on model.")

    z_start = Z[idx_start]
    z_end = Z[idx_end]

    # 3. Compute Linear & Geodesic paths
    alphas = torch.linspace(
        1.0 / (num_gap + 1),
        num_gap / (num_gap + 1),
        num_gap,
        dtype=torch.float64,
    ).unsqueeze(1)
    z_linear = ((1.0 - alphas) * z_start + alphas * z_end).detach().numpy()

    print("Optimizing Riemannian geodesic path...")
    z_geo = compute_riemannian_geodesic(
        model, z_start, z_end, num_steps=num_gap, num_iters=30, lr=0.05, var_weight=1.0
    ).numpy()

    # 4. Evaluate uncertainty heatmap on a 2D grid
    Z_np = Z.numpy()
    pad = 0.6
    x_min, x_max = Z_np[:, 0].min() - pad, Z_np[:, 0].max() + pad
    y_min, y_max = Z_np[:, 1].min() - pad, Z_np[:, 1].max() + pad
    grid_res = 25
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_res), np.linspace(y_min, y_max, grid_res))
    grid_pts = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float64)

    print("Evaluating uncertainty heatmap on 25x25 grid...")
    with torch.no_grad():
        grid_var = model(grid_pts).variance.mean(dim=-1).numpy().reshape(grid_res, grid_res)

    # 5. Plot
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.contourf(xx, yy, grid_var, levels=20, cmap="magma", alpha=0.85)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean Predictive Variance (Uncertainty)")

    # Plot training clips
    ax.scatter(Z_np[:40, 0], Z_np[:40, 1], c="#4cc9f0", edgecolors="k", s=45, label="Clip 1 (frames 0–39)")
    ax.scatter(Z_np[40:50, 0], Z_np[40:50, 1], c="#80ed99", edgecolors="k", s=50, label="Clip 2a (frames 40–49)")
    ax.scatter(Z_np[50:65, 0], Z_np[50:65, 1], c="#38a3a5", edgecolors="k", s=50, label="Clip 2b (frames 65–79)")
    ax.scatter(Z_np[65:, 0], Z_np[65:, 1], c="#ffd166", edgecolors="k", s=45, label="Clip 3 (frames 80–119)")

    # Plot Linear and Geodesic paths
    ax.plot(z_linear[:, 0], z_linear[:, 1], "--", color="white", linewidth=2.2, label="Linear Latent Path")
    ax.plot(z_geo[:, 0], z_geo[:, 1], "-", color="#ff4d6d", linewidth=2.5, label="Riemannian Geodesic (var_w=1.0)")

    # Mark gap endpoints
    ax.scatter([z_start[0].item()], [z_start[1].item()], c="white", marker="*", s=220, edgecolors="k", zorder=6, label="Gap Start (frame 49)")
    ax.scatter([z_end[0].item()], [z_end[1].item()], c="#ff4d6d", marker="*", s=220, edgecolors="k", zorder=6, label="Gap End (frame 65)")

    ax.set_title("2D Latent Space: Uncertainty Heatmap & Gap Reconstruction Paths")
    ax.set_xlabel("Latent Dim 1")
    ax.set_ylabel("Latent Dim 2")
    ax.legend(loc="best", fontsize=8.5, framealpha=0.9)
    plt.tight_layout()
    plt.savefig("latent_space_paths.png", dpi=200)
    print("\nSaved plot to latent_space_paths.png")
    plt.show()


if __name__ == "__main__":
    main()