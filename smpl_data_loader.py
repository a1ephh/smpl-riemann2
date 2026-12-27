import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


def axis_angle_to_unit_quat(axis_angle: np.ndarray) -> np.ndarray:
    """
    Convert SMPL axis-angle poses (N, 69) to unit quaternions (N, 92) in (w, x, y, z) order.
    """
    num_frames = axis_angle.shape[0]
    num_joints = 23

    # Reshape to (N * 23, 3) for vectorized conversion
    aa_flat = axis_angle.reshape(-1, 3)

    # scipy returns (x, y, z, w) -> reorder to (w, x, y, z)
    q_xyzw = R.from_rotvec(aa_flat).as_quat()
    q_wxyz = np.concatenate([q_xyzw[:, 3:4], q_xyzw[:, 0:3]], axis=1)

    # Enforce unit length (numerical safety)
    norms = np.linalg.norm(q_wxyz, axis=1, keepdims=True)
    q_wxyz = q_wxyz / np.clip(norms, 1e-12, None)
    q_wxyz = q_wxyz.reshape(num_frames, num_joints, 4)

    # Keep adjacent samples in the same quaternion hemisphere.
    for joint in range(num_joints):
        for frame in range(1, num_frames):
            if np.dot(q_wxyz[frame, joint], q_wxyz[frame - 1, joint]) < 0.0:
                q_wxyz[frame, joint] = -q_wxyz[frame, joint]

    return q_wxyz.reshape(num_frames, num_joints * 4)


def generate_synthetic_smpl_clips(
    num_frames_per_clip: int = 40,
    num_clips: int = 3,
    noise_level: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate smooth synthetic SMPL body motion clips (knee/arm swings)
    so the Riemann² pipeline can be tested end-to-end before loading AMASS.
    """
    clips = []
    # SMPL body joint indices (after excluding root pelvis at index 0):
    #   knee_left=3, knee_right=4, shoulder_left=15, elbow_left=17
    knee_l, knee_r, shoulder_l, elbow_l = 3, 4, 15, 17

    for c in range(num_clips):
        t = np.linspace(0, 2 * np.pi, num_frames_per_clip)
        poses_aa = np.zeros((num_frames_per_clip, 23, 3), dtype=np.float64)

        # Slightly different phase/amplitude per clip so trajectories are distinct
        phase = c * (np.pi / 3.0)
        amp = 0.6 + 0.15 * c

        # Bend knees alternatingly around X axis
        poses_aa[:, knee_l, 0] = amp * np.maximum(0.0, np.sin(t + phase))
        poses_aa[:, knee_r, 0] = amp * np.maximum(0.0, -np.sin(t + phase))

        # Swing left shoulder & bend elbow smoothly
        poses_aa[:, shoulder_l, 0] = 0.5 * amp * np.sin(t + phase)
        poses_aa[:, elbow_l, 1] = 0.4 * amp * (1.0 - np.cos(t + phase))

        if noise_level > 0.0:
            poses_aa += np.random.normal(0.0, noise_level, size=poses_aa.shape)

        clips.append(axis_angle_to_unit_quat(poses_aa.reshape(num_frames_per_clip, 69)))

    all_frames = np.vstack(clips)
    # Ending index (exclusive) of each clip, e.g. [40, 80, 120]
    idx = np.cumsum([clip.shape[0] for clip in clips])

    data_tensor = torch.tensor(all_frames, dtype=torch.float64)
    idx_tensor = torch.tensor(idx, dtype=torch.long)
    return data_tensor, idx_tensor


def load_amass_npz_clips(npz_paths: list[str], downsample: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Load real AMASS .npz motion files, extract the 23 SMPL body joints (indices 3:72),
    convert to unit quaternions (N, 92) in float64, and return trajectory bookmarks.
    """
    clips = []
    for path in npz_paths:
        raw = np.load(path)
        # AMASS 'poses' is (T, 156) or (T, 72); body joints are columns 3:72
        body_aa = raw["poses"][::downsample, 3:72].astype(np.float64)
        clips.append(axis_angle_to_unit_quat(body_aa))

    all_frames = np.vstack(clips)
    idx = np.cumsum([clip.shape[0] for clip in clips])

    return (
        torch.tensor(all_frames, dtype=torch.float64),
        torch.tensor(idx, dtype=torch.long),
    )


if __name__ == "__main__":
    data, idx = generate_synthetic_smpl_clips(num_frames_per_clip=40, num_clips=3)
    print("data shape:", data.shape)        # expected: torch.Size([120, 92])
    print("data dtype:", data.dtype)        # expected: torch.float64
    print("trajectory_indexes:", idx)       # expected: tensor([40, 80, 120])

    # Check that every joint quaternion has unit length (1.0)
    norms = data.view(-1, 23, 4).norm(dim=-1)
    print("min/max quat norm:", norms.min().item(), norms.max().item())