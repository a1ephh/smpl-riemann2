import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


def load_amass_clips(
    npz_paths: list,
    max_frames_per_clip: int = 40,
    stride: int = 4,
    start_offset: int = 0,
):
    """
    Load AMASS poses and convert them to the project's 23-joint quaternion layout.

    SMPL-H contains 21 body rotations before separately parameterized hands;
    two identity rotations are appended to match the SMPL 23-joint layout.

    Returns:
        data: torch.Tensor of shape (total_frames, 92), dtype float64
        trajectory_indexes: list of cumulative end indices per clip
    """
    all_clips = []
    trajectory_indexes = []
    total = 0

    if not npz_paths:
        raise ValueError("npz_paths must contain at least one AMASS file")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if start_offset < 0:
        raise ValueError(f"start_offset must be nonnegative, got {start_offset}")

    for path in npz_paths:
        raw = np.load(path)
        if "poses" not in raw:
            raise ValueError(f"{path} does not contain a 'poses' array")

        # SMPL has 23 body joints after root; SMPL-H has 21, with hand joints
        # represented separately from this body-pose array.
        poses = raw["poses"]
        if poses.ndim != 2:
            raise ValueError(f"{path}: 'poses' must be a 2-D array, got {poses.shape}")
        if poses.shape[1] not in (72, 156):
            raise ValueError(
                f"{path}: expected 72 SMPL or 156 SMPL-H pose values "
                f"got {poses.shape[1]}"
            )
        selected_poses = poses[start_offset::stride]
        if poses.shape[1] == 72:
            body_aa = selected_poses[:, 3:72]
        else:
            body_aa = selected_poses[:, 3:66]

        if max_frames_per_clip is not None:
            body_aa = body_aa[:max_frames_per_clip]

        num_frames = body_aa.shape[0]
        if num_frames == 0:
            raise ValueError(f"{path}: no frames remain after applying offset/stride/limit")
        num_body_joints = body_aa.shape[1] // 3
        body_aa = body_aa.reshape(num_frames, num_body_joints, 3)
        if num_body_joints == 21:
            body_aa = np.pad(body_aa, ((0, 0), (0, 2), (0, 0)))

        # Convert axis-angle -> quaternion (scipy outputs x, y, z, w)
        quats_wxyz = np.zeros((num_frames, 23, 4), dtype=np.float64)
        for j in range(23):
            q_xyzw = R.from_rotvec(body_aa[:, j, :]).as_quat()
            # Reorder to (w, x, y, z)
            q_wxyz = np.column_stack([q_xyzw[:, 3], q_xyzw[:, :3]])

            # Enforce hemisphere continuity (avoid q -> -q flips)
            for t in range(1, num_frames):
                if np.dot(q_wxyz[t], q_wxyz[t - 1]) < 0.0:
                    q_wxyz[t] = -q_wxyz[t]

            quats_wxyz[:, j, :] = q_wxyz

        clip_flat = quats_wxyz.reshape(num_frames, 92)
        all_clips.append(clip_flat)
        total += num_frames
        trajectory_indexes.append(total)

    data = torch.tensor(np.vstack(all_clips), dtype=torch.float64)
    return data, trajectory_indexes


if __name__ == "__main__":
    import glob

    files = sorted(glob.glob("data/amass/*.npz"))
    if not files:
        print("No .npz files found in data/amass/ yet. Drop 1-3 AMASS .npz files there and re-run!")
    else:
        data, traj_idx = load_amass_clips(files[:3], max_frames_per_clip=40, stride=4)
        print(f"Loaded {len(files[:3])} clip(s) -> data shape: {tuple(data.shape)}, trajectory_indexes: {traj_idx}")