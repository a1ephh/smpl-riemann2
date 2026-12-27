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
    Load one or more AMASS .npz files and convert SMPL body poses (23 joints)
    from axis-angle to unit quaternions in (w, x, y, z) order.

    Returns:
        data: torch.Tensor of shape (total_frames, 92), dtype float64
        trajectory_indexes: list of cumulative end indices per clip
    """
    all_clips = []
    trajectory_indexes = []
    total = 0

    for path in npz_paths:
        raw = np.load(path)
        if "poses" not in raw:
            raise ValueError(f"{path} does not contain a 'poses' array")

        # AMASS 'poses': (T, 156) for SMPL+H or (T, 72) for SMPL.
        # Indices 0:3 are global root orient; 3:72 are the 23 body joints (69 values).
        poses = raw["poses"]
        if poses.ndim != 2:
            raise ValueError(f"{path}: 'poses' must be a 2-D array, got {poses.shape}")
        if poses.shape[1] not in (72, 156):
            raise ValueError(
                f"{path}: expected 72 SMPL or 156 SMPL-H pose values "
                "(23 body joints excluding the root), "
                f"got {poses.shape[1]}"
            )
        body_aa = poses[start_offset::stride, 3:72]  # (T_sub, 69)

        if max_frames_per_clip is not None:
            body_aa = body_aa[:max_frames_per_clip]

        num_frames = body_aa.shape[0]
        body_aa = body_aa.reshape(num_frames, 23, 3)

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