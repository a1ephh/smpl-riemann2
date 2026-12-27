import sys
import numpy as np

import os

os.environ["GEOMSTATS_BACKEND"] = "pytorch"
sys.path.insert(0, "riemann2")

from riemann2.riemannsquared.training.gplvm import train_wrapped_gplvm
import torch
import gpytorch
from gpytorch.kernels import RBFKernel, ScaleKernel, MultitaskKernel
from gpytorch.likelihoods import MultitaskGaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

from manifolds.hypersphere_vectorized import HypersphereVectorized
from manifolds.product_manifold_vectorized import ProductManifoldVectorized
from riemannsquared.models.wrapped_gplvm import WrappedGPLVM
from smpl_data_loader import generate_synthetic_smpl_clips


def main():
    torch.set_default_dtype(torch.float64)

    # 1. Build the 23 x S^3 product manifold (tangent_space_dim = 69)
    num_joints = 23
    dim_sphere = 3
    smpl_manifolds = [HypersphereVectorized(dim_sphere) for _ in range(num_joints)]
    product_manifold_smpl = ProductManifoldVectorized(smpl_manifolds)
    tangent_space_dim = product_manifold_smpl.metric.tangent_space_dim
    print(f"Manifold ready | joints: {num_joints} | tangent_space_dim: {tangent_space_dim}")

    # 2. Load synthetic SMPL motion clips: (120, 92) float64 + idx [40, 80, 120]
    training_data, trajectory_indexes = generate_synthetic_smpl_clips(
        num_frames_per_clip=40,
        num_clips=3,
        noise_level=0.0,
    )
    print(f"Data loaded    | shape: {tuple(training_data.shape)} | dtype: {training_data.dtype}")

    # 3. Neutral rest-pose basepoint: identity quaternion [1, 0, 0, 0] x 23
    basepoint = torch.tensor([1.0, 0.0, 0.0, 0.0] * num_joints, dtype=torch.float64)
    basepoint_function = lambda x: basepoint.unsqueeze(0).expand(
        x.shape[0], -1
    ).to(device=x.device, dtype=x.dtype)

    # 4. Tangent-space likelihood & kernel (auto-sized to 69 tasks)
    likelihood = MultitaskGaussianLikelihood(
        num_tasks=tangent_space_dim,
        noise_constraint=gpytorch.constraints.GreaterThan(1e-8),
    )
    base_kernel = ScaleKernel(RBFKernel(ard_num_dims=2))
    tangent_kernel = MultitaskKernel(
        base_kernel,
        num_tasks=tangent_space_dim,
        rank=tangent_space_dim,
    )

    # 5. Initialize WrappedGPLVM
    latent_dim = 2
    model = WrappedGPLVM(
        latent_dim,
        product_manifold_smpl,
        basepoint_function,
        training_data,
        likelihood,
        tangent_kernel=tangent_kernel,
        trajectory_indexes=trajectory_indexes,
        initialization="pca",
    )

    # 6. Quick 50-step training test
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    mll = ExactMarginalLogLikelihood(likelihood, model)

    print("\nStarting 50-step training test...")
    # 6. Quick 50-step training test using Riemann²'s built-in trainer
    print("\nStarting 50-step training test...")
    model = train_wrapped_gplvm(
        wgplvm=model,
        max_iterations=50,
        learning_rate=0.05,
        verbose=True,
    )
    print("\nDone! End-to-end WrappedGPLVM training on 23x S^3 succeeded.")



if __name__ == "__main__":
    main()