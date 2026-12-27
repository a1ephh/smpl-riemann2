
## Overall structure

The project has two main parts:

- A custom SMPL/AMASS motion-processing layer in the project root.
- The reusable Riemannian GPLVM library under `riemann2/`.

```text
practicalTUM/
├── data/amass/                  # AMASS motion files (.npz)
├── data/smpl/                   # SMPL model parameters (.pkl)
├── amass_data_loader.py         # AMASS axis-angle → quaternion conversion
├── smpl_data_loader.py          # Synthetic SMPL clips
├── train_smpl_gplvm.py          # Synthetic training entry point
├── eval_gap_reconstruction.py   # AMASS gap reconstruction experiment
├── plot_latent_paths.py         # Latent-space and uncertainty visualization
├── sweep_gap_widths.py          # Gap-width experiment
├── render_skeleton_comparison.py# 3D skeleton and GIF rendering
├── test_geodesic_interp.py      # Latent-to-quaternion decoding test
└── riemann2/                    # Riemann² library
```

## Main motion pipeline

```text
AMASS .npz / synthetic poses
        ↓
Axis-angle → unit quaternions
        ↓
23 × S³ product manifold
        ↓
Wrapped GPLVM
        ↓
2D latent coordinates
        ↓
Linear or Riemannian latent path
        ↓
Quaternion motion reconstruction
        ↓
3D skeleton, plots, GIF, or error metrics
```

## Core entry points

### `train_smpl_gplvm.py`

**Purpose:** Fast end-to-end smoke test using synthetic motion.

**Inputs:**

- 23 SMPL joints
- 3 generated clips
- 40 frames per clip
- No external AMASS files

**Construction:**

- Latent dimension: `2`
- Manifold: `23 × S³`
- Tangent dimension: `69`
- Kernel: RBF + multitask kernel
- Likelihood: multitask Gaussian likelihood
- Initialization: PCA

**Output:**

- A trained `WrappedGPLVM`
- Console logs showing iterations and losses
- No model file is saved by this script.

### `eval_gap_reconstruction.py`

**Purpose:** Evaluate motion reconstruction across a missing 15-frame section.

**Inputs:**

- Up to 3 AMASS `.npz` files
- Ground-truth data
- Gap: frames `50–64`
- Visible training data: the remaining 105 frames
- 23 joints

**Processing:**

1. Loads AMASS data.
2. Removes the gap from training.
3. Trains a Wrapped GPLVM.
4. Reconstructs the gap using:
   - Joint-wise SLERP
   - Straight line in the 2D latent space
   - Optimized Riemannian latent geodesic
5. Compares reconstructions with ground truth.

**Outputs:**

- SLERP mean geodesic error
- Linear latent-model error
- Riemannian geodesic error
- Results printed in degrees

## Data loaders

### `amass_data_loader.py`

**Inputs:**

- AMASS `.npz` files
- Configurable clip length
- Configurable frame stride
- Configurable starting frame

**Process:**

- Reads `poses`
- Converts SMPL's 23 body joints from axis-angle to quaternions
- Converts SMPL-H's 21 body joints and appends two identity rotations for the
  hands, matching the project's 23-joint SMPL layout
- Enforces continuous quaternion signs
- Converts to float64 tensors

**Outputs:**

- `data`: shape `(frames, 92)`
- `trajectory_indexes`: cumulative clip end positions

### `smpl_data_loader.py`

**Purpose:** Synthetic SMPL motion generation.

**Inputs:**

- Frames per clip
- Number of clips
- Noise level

**Output:**

- `data`: `(N_frames, 92)` unit quaternion tensor
- `trajectory_indexes`: `[40, 80, 120]`, for example
- Each frame contains 23 joints with one four-value quaternion per joint.

## Riemann² library

### `riemannsquared/models/wrapped_gplvm.py`

This is the main model.

**Inputs:**

- `latent_dim`: usually `2`
- `manifold`: `23 × S³`
- `basepoint_function`: base point for each latent position
- `training_targets`: quaternion poses shaped `(N, 92)`
- Multitask Gaussian likelihood
- Tangent-space kernel
- Optional trajectory indexes
- Optional latent initialization

**Internal state:**

- Learnable 2D latent coordinates
- GP kernel parameters
- Gaussian likelihood parameters
- Manifold observations

**Outputs:**

- GP predictive distribution in tangent space
- `mean`: decoded pose mean
- `variance`: prediction uncertainty
- `sample_latent_variable()`: learned latent coordinates

### `riemannsquared/models/wrapped_gaussian_process.py`

Wraps a standard Euclidean GP around manifold data.

**Process:**

- Maps manifold observations into tangent space using `log`
- Runs a Gaussian process on the tangent vectors
- Maps predicted tangent vectors back to the manifold using `exp`

**Inputs:**

- Latent variables
- Manifold targets
- Base-point function
- Likelihood and kernel

**Outputs:**

- A tangent-space GP distribution
- Transformed manifold predictions

### `riemannsquared/training/gplvm.py`

Provides `train_wrapped_gplvm()`.

**Inputs:**

- Wrapped GPLVM model
- Maximum iterations
- Learning rate
- Optional model save/load name
- Optional verbose logging

**Process:**

- Optimizes the latent coordinates and GP parameters using Adam
- Minimizes negative wrapped marginal log likelihood

**Output:**

- The trained model
- Optionally saves the best state as `trained_models/<name>.pt`

## Manifolds and metrics

- `riemann2/manifolds/hypersphere_vectorized.py`: Represents individual `S²` or `S³` manifolds.
- `riemann2/manifolds/product_manifold_vectorized.py`: Combines 23 joint manifolds into `23 × S³`.
- `riemann2/metrics/`: Contains vectorized logarithm, exponential, distance, and tangent-space metric implementations.

For SMPL, the manifold is built as:

```python
ProductManifoldVectorized([
    HypersphereVectorized(3)
    for _ in range(23)
])
```

This is equivalent to:

```text
S³ × S³ × ... × S³
         23 times
```

## Visualization scripts

- `plot_latent_paths.py`
  - Input: AMASS motion and trained model
  - Output: `latent_space_paths.png`
  - Shows latent points, uncertainty, linear path, and Riemannian geodesic.

- `sweep_gap_widths.py`
  - Input: gap widths `[10, 15, 20, 25]`
  - Output: `gap_width_sweep.png`
  - Compares reconstruction error by gap width.

- `render_skeleton_comparison.py`
  - Input: ground truth and three reconstructed pose sequences
  - Outputs:
    - `gap_comparison.gif`
    - `midgap_overlay_and_error.png`

- `test_geodesic_interp.py`
  - Input: synthetic data and two learned latent positions
  - Output: 10 decoded poses with quaternion norms and knee-joint values.

## Typical tensor shapes

| Object | Shape |
|---|---:|
| One SMPL frame | `(92,)` |
| Motion clip | `(N, 92)` |
| One joint pose | `(4,)`, quaternion |
| 23 joint poses | `(23, 4)` |
| Latent coordinate | `(2,)` |
| Batch of latent coordinates | `(N, 2)` |
| Tangent space | `(69,)` |
| Multitask GP output mean | `(N, 69)` |
| Decoded manifold output | `(N, 92)` |

The quaternion representation is always `(w, x, y, z)`.