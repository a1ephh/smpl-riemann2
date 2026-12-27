import os
os.environ["GEOMSTATS_BACKEND"] = "pytorch"

import glob
import sys
import numpy as np
import torch
import gpytorch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from scipy.spatial.transform import Rotation as R, Slerp

sys.path.append("riemann2")

from manifolds.hypersphere_vectorized import HypersphereVectorized
from manifolds.product_manifold_vectorized import ProductManifoldVectorized
from riemannsquared.models.wrapped_gplvm import WrappedGPLVM
from riemann2.riemannsquared.training.gplvm import train_wrapped_gplvm
from amass_data_loader import load_amass_clips


# SMPL 24-joint kinematic tree (parent index for each joint 0..23; -1 = root pelvis)
SMPL_PARENTS = [
    -1,  # 0: Pelvis
    0,   # 1: L_Hip
    0,   # 2: R_Hip
    0,   # 3: Spine1
    1,   # 4: L_Knee
    2,   # 5: R_Knee
    3,   # 6: Spine2
    4,   # 7: L_Ankle
    5,   # 8: R_Ankle
    6,   # 9: Spine3
    7,   # 10: L_Foot
    8,   # 11: R_Foot
    9,   # 12: Neck
    9,   # 13: L_Collar
    9,   # 14: R_Collar
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
    20,  # 22: L_Hand
    21,  # 23: R_Hand
]

# Approximate rest-pose bone offsets (meters, Y-up) from each parent joint
SMPL_REST_OFFSETS = np.array([
    [0.00,  0.00,  0.00],  # 0: Pelvis
    [0.09, -0.09,  0.00],  # 1: L_Hip
    [-0.09, -0.09, 0.00],  # 2: R_Hip
    [0.00,  0.12,  0.00],  # 3: Spine1
    [0.02, -0.40,  0.00],  # 4: L_Knee
    [-0.02, -0.40, 0.00],  # 5: R_Knee
    [0.00,  0.14,  0.00],  # 6: Spine2
    [0.00, -0.40,  0.00],  # 7: L_Ankle
    [0.00, -0.40,  0.00],  # 8: R_Ankle
    [0.00,  0.14,  0.00],  # 9: Spine3
    [0.00, -0.06,  0.13],  # 10: L_Foot
    [0.00, -0.06,  0.13],  # 11: R_Foot
    [0.00,  0.15,  0.00],  # 12: Neck
    [0.08,  0.09,  0.00],  # 13: L_Collar
    [-0.08,  0.09, 0.00],  # 14: R_Collar
    [0.00,  0.14,  0.02],  # 15: Head
    [0.11, -0.02,  0.00],  # 16: L_Shoulder
    [-0.11, -0.02, 0.00],  # 17: R_Shoulder
    [0.26,  0.00,  0.00],  # 18: L_Elbow
    [-0.26,  0.00, 0.00],  # 19: R_Elbow
    [0.24,  0.00,  0.00],  # 20: L_Wrist
    [-0.24,  0.00, 0.00],  # 21: R_Wrist
    [0.08,  0.00,  0.00],  # 22: L_Hand
    [-0.08,  0.00, 0.00],  # 23: R_Hand
], dtype=np.float64)


def fk_from_quats_wxyz(quats_flat: np.ndarray) -> np.ndarray:
    """
    Forward kinematics from (N, 92) body-joint quaternions (w, x, y, z)
    to (N, 24, 3) 3D joint positions.
    """
    num_frames = quats_flat.shape[0]
    q_body = quats_flat.reshape(num_frames, 23, 4)
    positions = np.zeros((num_frames, 24, 3), dtype=np.float64)

    for t in range(num_frames):
        global_rots = [np.eye(3)]
        positions[t, 0] = SMPL_REST_OFFSETS[0]

        for j in range(1, 24):
            p = SMPL_PARENTS[j]
            w, x, y, z = q_body[t, j - 1]
            local_rot = R.from_quat([x, y, z, w]).as_matrix()
            g_rot = global_rots[p] @ local_rot
            global_rots.append(g_rot)
            positions[t, j] = positions[t, p] + g_rot @ SMPL_REST_OFFSETS[j]

    return positions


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
    pred_q = pred.reshape(-1, 23, 4)
    gt_q = gt.reshape(-1, 23, 4)
    dots = np.clip(np.abs(np.sum(pred_q * gt_q, axis=-1)), -1.0, 1.0)
    return float(np.degrees(np.mean(2.0 * np.arccos(dots))))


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
        poses = pred.mean.reshape(-1, 23, 4)
        dots = torch.clamp(torch.abs(torch.sum(poses[:-1] * poses[1:], dim=-1)), -1.0, 1.0)
        energy = torch.sum(4.0 * torch.acos(dots) ** 2)
        loss = energy + var_weight * torch.mean(pred.variance)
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

    # 1. Load real AMASS motion
    files = sorted(glob.glob("data/amass/*.npz"))[:3]
    full_data, _ = load_amass_clips(files, max_frames_per_clip=40, stride=4)

    gap_start, gap_end = 50, 65
    num_gap = gap_end - gap_start
    gt_gap = full_data[gap_start:gap_end].detach().numpy()
    train_data = torch.cat([full_data[:gap_start], full_data[gap_end:]], dim=0)
    trajectory_indexes = [40, 50, 105]
    idx_start, idx_end = gap_start - 1, gap_start

    # 2. Train WrappedGPLVM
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

    print("Training WrappedGPLVM on 105 visible frames...")
    model = train_wrapped_gplvm(wgplvm=model, max_iterations=100, learning_rate=0.05, verbose=False)
    model.eval()
    likelihood.eval()

    Z = model.latent_variable().detach() if hasattr(model, "latent_variable") else model.train_inputs[0].detach()
    z_start, z_end = Z[idx_start], Z[idx_end]

    # 3. Get all 4 sequences (GT + 3 reconstructions)
    slerp_pred = slerp_joints(full_data[gap_start - 1].numpy(), full_data[gap_end].numpy(), num_gap)
    with torch.no_grad():
        alphas = torch.linspace(
            1.0 / (num_gap + 1),
            num_gap / (num_gap + 1),
            num_gap,
            dtype=torch.float64,
        ).unsqueeze(1)
        linear_pred = model((1.0 - alphas) * z_start + alphas * z_end).mean.numpy()

    print("Optimizing Riemannian geodesic path...")
    z_geo = compute_riemannian_geodesic(model, z_start, z_end, num_steps=num_gap, num_iters=30, lr=0.05, var_weight=1.0)
    with torch.no_grad():
        geo_pred = model(z_geo).mean.numpy()

    # 4. Compute 3D joint positions via Forward Kinematics
    errors = {
        "SLERP": geodesic_error_degrees(slerp_pred, gt_gap),
        "Linear Latent": geodesic_error_degrees(linear_pred, gt_gap),
        "Riemannian Geodesic": geodesic_error_degrees(geo_pred, gt_gap),
    }
    sequences = [
        ("Ground Truth", fk_from_quats_wxyz(gt_gap), "#2ec4b6"),
        (f"SLERP ({errors['SLERP']:.2f}°)", fk_from_quats_wxyz(slerp_pred), "#4cc9f0"),
        (f"Linear Latent ({errors['Linear Latent']:.2f}°)", fk_from_quats_wxyz(linear_pred), "#f77f00"),
        (
            f"Riemannian Geodesic ({errors['Riemannian Geodesic']:.2f}°)",
            fk_from_quats_wxyz(geo_pred),
            "#ff4d6d",
        ),
    ]

    # 5. Render 1x4 side-by-side 3D animation
    fig = plt.figure(figsize=(14, 4.2))
    axes = []
    bone_lines = []
    joint_scatters = []

    for i, (title, pts, color) in enumerate(sequences):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(-0.7, 0.7)
        ax.set_zlim(-1.05, 0.75)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.view_init(elev=12, azim=75)
        axes.append(ax)

        lines = []
        for j in range(1, 24):
            (line,) = ax.plot([], [], [], color=color, linewidth=2.4)
            lines.append(line)
        bone_lines.append(lines)
        scat = ax.scatter([], [], [], c="k", s=14)
        joint_scatters.append(scat)

    suptitle = fig.suptitle("", fontsize=12, y=0.98)

    def update(frame):
        suptitle.set_text(f"AMASS Gap Reconstruction — Frame {gap_start + frame} / {gap_end - 1}")
        for i, (_, pts, _) in enumerate(sequences):
            p = pts[frame]
            # Map (X, Y-up, Z-forward) -> matplotlib (X, Z, Y) so the skeleton stands upright
            xs, ys, zs = p[:, 0], p[:, 2], p[:, 1]
            for j in range(1, 24):
                par = SMPL_PARENTS[j]
                bone_lines[i][j - 1].set_data([xs[par], xs[j]], [ys[par], ys[j]])
                bone_lines[i][j - 1].set_3d_properties([zs[par], zs[j]])
            joint_scatters[i]._offsets3d = (xs, ys, zs)
        return []

    anim = FuncAnimation(fig, update, frames=num_gap, interval=120, blit=False)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = "gap_comparison.gif"
    print(f"Saving animation to {out_path}...")
    anim.save(out_path, writer=PillowWriter(fps=8))
    print(f"Done! Saved {out_path}")
    plt.show()

# 6. Mid-gap overlay + per-frame error curve
    fig2 = plt.figure(figsize=(11, 4.5))

    # Left: Overlaid 3D skeletons at mid-gap frame
    mid = num_gap // 2
    ax_ov = fig2.add_subplot(1, 2, 1, projection="3d")
    ax_ov.set_title(f"Mid-Gap Overlay (Frame {gap_start + mid})", fontweight="bold")
    for title, pts, color in [sequences[0], sequences[2], sequences[3]]:  # GT, Linear, Geodesic
        p = pts[mid]
        xs, ys, zs = p[:, 0], p[:, 2], p[:, 1]
        for j in range(1, 24):
            par = SMPL_PARENTS[j]
            lbl = title if j == 1 else None
            ax_ov.plot([xs[par], xs[j]], [ys[par], ys[j]], [zs[par], zs[j]],
                       color=color, linewidth=2.2, alpha=0.85, label=lbl)
    ax_ov.set_xlim(-0.7, 0.7); ax_ov.set_ylim(-0.7, 0.7); ax_ov.set_zlim(-1.05, 0.75)
    ax_ov.set_xticks([]); ax_ov.set_yticks([]); ax_ov.set_zticks([])
    ax_ov.view_init(elev=12, azim=75)
    ax_ov.legend(loc="upper left", fontsize=8)

    # Right: Per-frame mean geodesic error across the gap
    def per_frame_err(pred, gt):
        p, g = pred.reshape(-1, 23, 4), gt.reshape(-1, 23, 4)
        dot = np.clip(np.abs(np.sum(p * g, axis=-1)), -1.0, 1.0)
        return np.degrees(np.mean(2.0 * np.arccos(dot), axis=1))

    frames = np.arange(gap_start, gap_end)
    ax_err = fig2.add_subplot(1, 2, 2)
    ax_err.plot(frames, per_frame_err(slerp_pred, gt_gap), "o-", color="#4cc9f0", label="SLERP")
    ax_err.plot(frames, per_frame_err(linear_pred, gt_gap), "s--", color="#f77f00", label="Linear Latent")
    ax_err.plot(frames, per_frame_err(geo_pred, gt_gap), "^-", color="#ff4d6d", label="Riemannian Geodesic")
    ax_err.set_title("Per-Frame Pose Error Across Gap", fontweight="bold")
    ax_err.set_xlabel("Frame")
    ax_err.set_ylabel("Mean Geodesic Error (deg)")
    ax_err.grid(alpha=0.3)
    ax_err.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("midgap_overlay_and_error.png", dpi=200)
    print("Saved midgap_overlay_and_error.png")

if __name__ == "__main__":
    main()