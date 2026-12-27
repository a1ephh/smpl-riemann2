import os
os.environ["GEOMSTATS_BACKEND"] = "pytorch"

import glob
import sys
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.append("riemann2")

from manifolds.hypersphere_vectorized import HypersphereVectorized
from manifolds.product_manifold_vectorized import ProductManifoldVectorized
from riemannsquared.models.wrapped_gplvm import WrappedGPLVM
from riemann2.riemannsquared.training.gplvm import train_wrapped_gplvm
from amass_data_loader import load_amass_clips


def slerp_joints(q_start: np.ndarray, q_end: np.ndarray, num_steps: int) -> np.ndarray:
    num_joints = 23
    alphas = np.linspace(
        1.0 / (num_steps + 1),
        num_steps / (num_steps + 1),
        num_steps,
    )
    out = np.zeros((num_steps, num_joints * 4), dtype=np.float64)

    for j in range(num_joints):
        s = j * 4
        q0_xyzw = np.array([q_start[s + 1], q_start[s + 2], q_start[s + 3], q_start[s]])
        q1_xyzw = np.array([q_end[s + 1], q_end[s + 2], q_end[s + 3], q_end[s]])
        rots = R.from_quat([q0_xyzw, q1_xyzw])
        slerp = Slerp([0.0, 1.0], rots)
        interp_xyzw = slerp(alphas).as_quat()
        out[:, s] = interp_xyzw[:, 3]
        out[:, s + 1 : s + 4] = interp_xyzw[:, :3]

    return out


def geodesic_error_degrees(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred.reshape(-1, 23, 4)
    g = gt.reshape(-1, 23, 4)
    dot = np.clip(np.abs(np.sum(p * g, axis=-1)), -1.0, 1.0)
    return float(np.degrees(np.mean(2.0 * np.arccos(dot))))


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

    for _ in range(num_iters):
        optimizer.zero_grad()
        z_path = torch.cat([z0, z_mid, z1], dim=0)
        pred = model(z_path)
        poses = pred.mean.reshape(-1, 23, 4)
        dots = torch.clamp(torch.abs(torch.sum(poses[:-1] * poses[1:], dim=-1)), -1.0, 1.0)
        energy = torch.sum(4.0 * torch.acos(dots) ** 2)
        loss = energy + var_weight * torch.mean(pred.variance)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        return z_mid.detach()


def run_for_gap(full_data: torch.Tensor, gap_len: int, clip_start: int = 40, clip_len: int = 40):
    # Center the gap inside Clip 2 (frames 40..79)
    margin = (clip_len - gap_len) // 2
    gap_start = clip_start + margin
    gap_end = gap_start + gap_len

    gt_gap = full_data[gap_start:gap_end].detach().numpy()
    train_data = torch.cat([full_data[:gap_start], full_data[gap_end:]], dim=0)
    total_train = train_data.shape[0]
    trajectory_indexes = [clip_start, gap_start, gap_start + (clip_len - gap_len - margin), total_train]

    # Wait: keep trajectory indexes strictly cumulative for the 4 segments:
    # Clip 1: [0 : 40] -> 40
    # Clip 2a: [40 : gap_start] -> gap_start
    # Clip 2b: [gap_start : 80 - gap_len] -> 80 - gap_len
    # Clip 3: [80 - gap_len : 120 - gap_len] -> total_train
    trajectory_indexes = [clip_start, gap_start, clip_start + clip_len - gap_len, total_train]

    idx_start = gap_start - 1
    idx_end = gap_start

    num_joints = 23
    product_manifold_smpl = ProductManifoldVectorized([HypersphereVectorized(3) for _ in range(num_joints)])
    tangent_space_dim = product_manifold_smpl.metric.tangent_space_dim
    basepoint = torch.tensor([1.0, 0.0, 0.0, 0.0] * num_joints, dtype=torch.float64)
    basepoint_function = lambda x: basepoint.unsqueeze(0).expand(
        x.shape[0], -1
    ).to(device=x.device, dtype=x.dtype)

    likelihood = MultitaskGaussianLikelihood(
        num_tasks=tangent_space_dim,
        noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
    )
    tangent_kernel = MultitaskKernel(
        ScaleKernel(RBFKernel(ard_num_dims=2)),
        num_tasks=tangent_space_dim,
        rank=tangent_space_dim,
    )
    model = WrappedGPLVM(
        2, product_manifold_smpl, basepoint_function, train_data, likelihood,
        tangent_kernel=tangent_kernel, trajectory_indexes=trajectory_indexes, initialization="pca",
    )

    model = train_wrapped_gplvm(wgplvm=model, max_iterations=100, learning_rate=0.05, verbose=False)
    model.eval()
    likelihood.eval()

    Z = model.latent_variable().detach() if hasattr(model, "latent_variable") else model.train_inputs[0].detach()
    z_start, z_end = Z[idx_start], Z[idx_end]

    # 1. SLERP
    slerp_pred = slerp_joints(full_data[gap_start - 1].numpy(), full_data[gap_end].numpy(), gap_len)

    # 2. Linear Latent
    with torch.no_grad():
        alphas = torch.linspace(
            1.0 / (gap_len + 1),
            gap_len / (gap_len + 1),
            gap_len,
            dtype=torch.float64,
        ).unsqueeze(1)
        linear_pred = model((1.0 - alphas) * z_start + alphas * z_end).mean.numpy()

    # 3. Riemannian Geodesic
    z_geo = compute_riemannian_geodesic(model, z_start, z_end, num_steps=gap_len, num_iters=30, lr=0.05, var_weight=1.0)
    with torch.no_grad():
        geo_pred = model(z_geo).mean.numpy()

    return (
        geodesic_error_degrees(slerp_pred, gt_gap),
        geodesic_error_degrees(linear_pred, gt_gap),
        geodesic_error_degrees(geo_pred, gt_gap),
    )


def main():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    np.random.seed(42)

    files = sorted(glob.glob("data/amass/*.npz"))[:3]
    full_data, _ = load_amass_clips(files, max_frames_per_clip=40, stride=4)

    gap_widths = [10, 15, 20, 25]
    slerp_errs, linear_errs, geo_errs = [], [], []

    print("=== Running Gap-Width Sweep on Real AMASS Data ===")
    for w in gap_widths:
        print(f"\n-> Testing gap width = {w} frames ({w / 30:.2f} s)...", flush=True)
        e_s, e_l, e_g = run_for_gap(full_data, gap_len=w)
        slerp_errs.append(e_s)
        linear_errs.append(e_l)
        geo_errs.append(e_g)
        print(f"   SLERP: {e_s:.4f}° | Linear: {e_l:.4f}° | Geodesic: {e_g:.4f}° | Gain (Geo vs Lin): {e_g - e_l:+.4f}°")

    # Plot
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(gap_widths, slerp_errs, "o-", color="#4cc9f0", linewidth=2.2, markersize=7, label="SLERP (joint-by-joint)")
    ax.plot(gap_widths, linear_errs, "s--", color="#f77f00", linewidth=2.2, markersize=7, label="Linear Latent GPLVM")
    ax.plot(gap_widths, geo_errs, "^-", color="#ff4d6d", linewidth=2.5, markersize=8, label="Riemannian Geodesic GPLVM")

    ax.set_title("AMASS Gap Reconstruction Error vs. Gap Width", fontweight="bold")
    ax.set_xlabel("Gap Width (frames at 30 fps)")
    ax.set_ylabel("Mean Geodesic Error (degrees)")
    ax.set_xticks(gap_widths)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("gap_width_sweep.png", dpi=200)
    print("\nSaved gap_width_sweep.png")
    plt.show()


if __name__ == "__main__":
    main()