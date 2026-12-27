import os
os.environ["GEOMSTATS_BACKEND"] = "pytorch"

import glob
import sys
import numpy as np
import torch
import gpytorch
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
    """
    Interpolate each of the 23 joints independently via SLERP.
    q_start, q_end: (92,) in (w, x, y, z) order.
    Returns: (num_steps, 92) in (w, x, y, z) order.
    """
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
    """
    Mean geodesic rotation angle error (in degrees) across all frames and 23 joints.
    pred, gt: (N, 92) unit quaternions in (w, x, y, z) order.
    """
    p = pred.reshape(-1, 23, 4)
    g = gt.reshape(-1, 23, 4)
    dot = np.abs(np.sum(p * g, axis=-1))
    dot = np.clip(dot, -1.0, 1.0)
    angles_rad = 2.0 * np.arccos(dot)
    return float(np.degrees(np.mean(angles_rad)))


def compute_riemannian_geodesic(
    model,
    z_start: torch.Tensor,
    z_end: torch.Tensor,
    num_steps: int,
    num_iters: int = 30,
    lr: float = 0.05,
    var_weight: float = 1.0,
) -> torch.Tensor:
    """
    Optimize an interior path in the 2D latent space to minimize
    pullback curve energy (pose speed) + model uncertainty (variance).
    """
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
        dots = torch.abs(torch.sum(poses[:-1] * poses[1:], dim=-1))
        dots = torch.clamp(dots, -1.0, 1.0)
        energy = torch.sum(4.0 * torch.acos(dots) ** 2)
        uncertainty = torch.mean(var)
        loss = energy + var_weight * uncertainty

        loss.backward()
        optimizer.step()

        if (i + 1) % 5 == 0 or i == 0:
            print(
                f"  Geodesic iter {i + 1:02d}/{num_iters} | loss: {loss.item():.4f} "
                f"(energy: {energy.item():.4f}, var: {uncertainty.item():.4f})",
                flush=True,
            )

    with torch.no_grad():
        return z_mid.detach()


def main():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Load real AMASS motion (3 clips x 40 frames = 120 frames)
    files = sorted(glob.glob("data/amass/*.npz"))[:3]
    full_data, _ = load_amass_clips(files, max_frames_per_clip=40, stride=4)

    # 2. Cut a 15-frame gap inside Clip 2: frames [50:65]
    gap_start, gap_end = 50, 65
    gt_gap = full_data[gap_start:gap_end]  # (15, 92) held-out ground truth
    train_data = torch.cat([full_data[:gap_start], full_data[gap_end:]], dim=0)  # (105, 92)
    trajectory_indexes = [40, 50, 105]

    idx_start = gap_start - 1  # frame 49
    idx_end = gap_start        # frame 65 (shifted to index 50)
    print(f"Full data: {tuple(full_data.shape)} | Train: {tuple(train_data.shape)} | Held-out gap: {tuple(gt_gap.shape)}")

    # 3. Build 23 x S^3 manifold and WrappedGPLVM
    num_joints = 23
    smpl_manifolds = [HypersphereVectorized(3) for _ in range(num_joints)]
    product_manifold_smpl = ProductManifoldVectorized(smpl_manifolds)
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
    tangent_kernel = MultitaskKernel(
        base_kernel,
        num_tasks=tangent_space_dim,
        rank=tangent_space_dim,
    )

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

    print("\nTraining WrappedGPLVM on 105 visible frames...")
    model = train_wrapped_gplvm(
        wgplvm=model,
        max_iterations=100,
        learning_rate=0.05,
        verbose=True,
    )

    # 4. Evaluate Method 1: SLERP baseline (no model)
    q_start_np = full_data[gap_start - 1].detach().numpy()
    q_end_np = full_data[gap_end].detach().numpy()
    num_gap = gap_end - gap_start
    slerp_pred = slerp_joints(q_start_np, q_end_np, num_gap)

    # Locate learned 2D latent coordinates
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

    # 5. Evaluate Method 2: Linear Latent GPLVM (straight line)
    with torch.no_grad():
        alphas = torch.linspace(
            1.0 / (num_gap + 1),
            num_gap / (num_gap + 1),
            num_gap,
            dtype=torch.float64,
        ).unsqueeze(1)
        z_linear = (1.0 - alphas) * z_start + alphas * z_end
        linear_pred = model(z_linear).mean.detach().numpy()

    # 6. Evaluate Method 3: Riemannian Geodesic GPLVM (energy + uncertainty minimizing)
    print("\nOptimizing Riemannian geodesic path in 2D latent space...")
    z_geo = compute_riemannian_geodesic(
        model,
        z_start,
        z_end,
        num_steps=num_gap,
        num_iters=30,
        lr=0.05,
        var_weight=1.0,
    )
    with torch.no_grad():
        geo_pred = model(z_geo).mean.detach().numpy()

    # 7. Compare all three against held-out ground truth
    gt_np = gt_gap.detach().numpy()
    err_slerp = geodesic_error_degrees(slerp_pred, gt_np)
    err_linear = geodesic_error_degrees(linear_pred, gt_np)
    err_geo = geodesic_error_degrees(geo_pred, gt_np)

    print("\n=== Gap Reconstruction Error on Real AMASS Data (Mean Geodesic Angle, degrees) ===")
    print(f"  1. SLERP (joint-by-joint):     {err_slerp:.4f} deg")
    print(f"  2. Linear Latent GPLVM:        {err_linear:.4f} deg")
    print(f"  3. Riemannian Geodesic GPLVM:  {err_geo:.4f} deg")


if __name__ == "__main__":
    main()