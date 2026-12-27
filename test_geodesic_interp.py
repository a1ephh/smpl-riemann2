import sys
import numpy as np
import torch

import os
os.environ["GEOMSTATS_BACKEND"] = "pytorch"

import gpytorch
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood

sys.path.append("riemann2")

from manifolds.hypersphere_vectorized import HypersphereVectorized
from manifolds.product_manifold_vectorized import ProductManifoldVectorized
from riemannsquared.models.wrapped_gplvm import WrappedGPLVM
from riemannsquared.training.gplvm import train_wrapped_gplvm
from smpl_data_loader import generate_synthetic_smpl_clips


def main():
    torch.set_default_dtype(torch.float64)

    # 1. Build 23 x S^3 manifold & load synthetic SMPL clips
    num_joints = 23
    product_manifold_smpl = ProductManifoldVectorized(
        [HypersphereVectorized(3) for _ in range(num_joints)]
    )
    tangent_space_dim = product_manifold_smpl.metric.tangent_space_dim

    training_data, trajectory_indexes = generate_synthetic_smpl_clips(
        num_frames_per_clip=40,
        num_clips=3,
        noise_level=0.0,
    )

    # 2. Basepoint & GP setup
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
        2,
        product_manifold_smpl,
        basepoint_function,
        training_data,
        likelihood,
        tangent_kernel=tangent_kernel,
        trajectory_indexes=trajectory_indexes,
        initialization="pca",
    )

    # 3. Quick 50-step train
    model = train_wrapped_gplvm(
        wgplvm=model,
        max_iterations=50,
        learning_rate=0.05,
        verbose=False,
    )
    model.eval()
    likelihood.eval()

    # 4. Grab two latent points (Frame 0 -> Frame 20 of clip 1)
    # Handle whatever attribute name this version of WrappedGPLVM uses
    if hasattr(model, "latent_variable"):
        Z = model.latent_variable().detach()
    elif hasattr(model, "train_inputs") and model.train_inputs is not None:
        Z = model.train_inputs[0].detach()
    else:
        raise AttributeError("Could not locate latent coordinates on model.")

    z_start = Z[0]
    z_end = Z[20]
    print(f"z_start: {z_start.numpy()}  |  z_end: {z_end.numpy()}")

    # 5. Build a 10-step linear path in latent space
    num_steps = 10
    alphas = torch.linspace(0.0, 1.0, num_steps).unsqueeze(1)
    z_path = (1.0 - alphas) * z_start + alphas * z_end

    # 6. Decode back onto the 23 x S^3 manifold
    with torch.no_grad():
        pred_dist = model(z_path)
        decoded_quats = pred_dist.mean  # already (10, 92) in ambient space

    print(f"\nDecoded path shape: {tuple(decoded_quats.shape)}")  # expected: (10, 92)

    # 7. Sanity check: are all 23 joint quaternions unit length (1.0)?
    norms = decoded_quats.view(num_steps, num_joints, 4).norm(dim=-1)
    print(f"Quat norm min/max:  {norms.min().item():.6f} / {norms.max().item():.6f}")

    # 8. Show how the left knee (joint index 3) changes smoothly along the path
    knee_l_idx = 3
    print("\nLeft knee quaternion (w, x, y, z) along the 10 interpolated frames:")
    for i in range(num_steps):
        q = decoded_quats[i, knee_l_idx * 4 : (knee_l_idx + 1) * 4]
        print(f"  Step {i:2d} (alpha={alphas[i].item():.2f}): [{q[0]:+.4f}, {q[1]:+.4f}, {q[2]:+.4f}, {q[3]:+.4f}]")


if __name__ == "__main__":
    main()