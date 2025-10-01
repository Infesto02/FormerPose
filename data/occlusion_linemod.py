# data/occlusion_linemod.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

# in data/occlusion_linemod.py (or utils/point_utils.py)
import numpy as np

def naive_fps_numpy(points: np.ndarray, k: int):
    """
    points: (M,3)
    returns indices of length k
    O(M*k) algorithm, fine for <=4096.
    """
    M = points.shape[0]
    if k >= M:
        return np.arange(M)
    inds = np.zeros(k, dtype=np.int64)
    inds[0] = np.random.randint(0, M)
    dists = np.linalg.norm(points - points[inds[0:1]], axis=1)
    for i in range(1, k):
        idx = np.argmax(dists)
        inds[i] = idx
        newd = np.linalg.norm(points - points[idx:idx+1], axis=1)
        dists = np.minimum(dists, newd)
    return inds

def sample_points_fps_or_random(pts: np.ndarray, num_points: int, use_fps: bool=True):
    M = pts.shape[0]
    if M == 0:
        return np.zeros((num_points,3), dtype=np.float32)
    if M >= num_points:
        if use_fps:
            inds = naive_fps_numpy(pts, num_points)
            return pts[inds]
        else:
            idx = np.random.choice(M, size=num_points, replace=False)
            return pts[idx]
    else:
        # pad by random sampling with replacement
        idx = np.random.choice(M, size=(num_points - M), replace=True)
        return np.concatenate([pts, pts[idx]], axis=0)


# Default intrinsics (change if your dataset provides different K)
DEFAULT_K = np.array([[572.4114, 0., 325.2611],
                      [0., 573.57043, 242.04899],
                      [0., 0., 1.]], dtype=np.float32)


def depth_to_pointcloud(depth, K, mask=None, depth_scale=0.001, num_points=1024, use_fps=True):
    """
    Convert depth map (and optional mask) to 3D point cloud.
    Will use FPS (Open3D if installed, else naive NumPy).
    """
    if depth is None:
        return np.zeros((num_points, 3), dtype=np.float32)

    if depth.dtype == np.uint16:
        zimg = depth.astype(np.float32) * depth_scale
    else:
        zimg = depth.astype(np.float32)

    H, W = zimg.shape
    ys, xs = np.where(zimg > 0)

    if mask is not None:
        m_ys, m_xs = np.where(mask > 0)
        masked_set = set(zip(m_ys, m_xs))
        coords = [(y, x) for (y, x) in zip(ys, xs) if (y, x) in masked_set]
        if len(coords) > 0:
            ys, xs = zip(*coords)
            ys, xs = np.array(ys), np.array(xs)

    if len(xs) == 0:
        return np.zeros((num_points, 3), dtype=np.float32)

    zs = zimg[ys, xs]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    xs_f = (xs.astype(np.float32) - cx) * zs / fx
    ys_f = (ys.astype(np.float32) - cy) * zs / fy
    pts = np.stack([xs_f, ys_f, zs], axis=1)  # [M,3]

    # --- Sampling step ---
    try:
        import open3d as o3d
        if use_fps:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            downpcd = pcd.farthest_point_down_sample(num_points)
            pts = np.asarray(downpcd.points)
        else:
            pts = sample_points_fps_or_random(pts, num_points, use_fps=False)
    except ImportError:
        # Fallback: always use numpy-based FPS/random
        pts = sample_points_fps_or_random(pts, num_points, use_fps=use_fps)

    return pts.astype(np.float32)



def sanitize_entry_line(line):
    # make safe ascii, split
    return [p for p in line.replace('\\', '/').split() if p.strip()]


class OcclusionLineMODDataset(Dataset):
    def __init__(self, ann_txt, root_dir, num_points=512, img_size=224, depth_scale=0.001, require_files=True):
        
        super().__init__()
        self.root = Path(root_dir)
        self.num_points = num_points
        self.img_size = img_size
        self.depth_scale = depth_scale
        self.K = DEFAULT_K
        self.require_files = require_files

        ann_path = Path(ann_txt)
        entries = []

        if ann_path.is_dir():
            # gather all .txt files under the directory (e.g. anns/*/train.txt)
            for p in sorted(ann_path.rglob("*.txt")):
                try:
                    with p.open("r", encoding="latin1") as f:
                        raw = [line.strip() for line in f.read().splitlines() if line.strip()]
                        entries.extend([sanitize_entry_line(l) for l in raw])
                except Exception as e:
                    # don't crash on a single bad file; warn & continue
                    print(f"Warning: failed reading {p}: {e}")
        elif ann_path.is_file():
            with ann_path.open("r", encoding="latin1") as f:
                raw = f.read().splitlines()
            entries = [sanitize_entry_line(l) for l in raw if l.strip()]
        else:
            raise FileNotFoundError(f"Annotation path {ann_txt} not found")

        if len(entries) == 0:
            raise RuntimeError(f"No annotation lines found in {ann_txt}")

        self.entries = entries


    def __len__(self):
        return len(self.entries)

    def _try_resolve(self, rel_path):
        """
        Try several likely path resolutions and return the first that exists.
        Returns Path object or None.
        """
        if rel_path is None:
            return None
        s = str(rel_path).replace('\\', '/').lstrip('/')
        candidates = []

        # direct relative to provided root
        candidates.append(self.root / s)

        # if rel_path already starts with data/... try stripping a common prefix
        if s.startswith("data/occ_linemod/"):
            candidates.append(self.root / s[len("data/occ_linemod/"):])

        # if the dataset root already includes data/occ_linemod, try joining the tail
        if "data/occ_linemod/" in s:
            tail = s.split("data/occ_linemod/")[-1]
            candidates.append(self.root / tail)

        # try upper/lower variants for common folders
        candidates.append(self.root / s.replace("RGB-D", "RGB-D"))
        candidates.append(self.root / s.replace("rgb_noseg", "RGB-D/rgb_noseg"))

        # resolve to absolute and test
        for p in candidates:
            p = Path(p).resolve()
            if p.exists():
                return p

        # not found
        return None

    def __getitem__(self, idx):
        parts = self.entries[idx]
        # Expect: [rgb_path, contour_path, mask_path] as seen in your pickle
        if len(parts) < 1:
            raise RuntimeError(f"Bad ann entry at idx={idx}: {parts}")

        rgb_rel = parts[0]
        mask_rel = parts[2] if len(parts) > 2 else None

        # Resolve paths robustly
        rgb_path = self._try_resolve(rgb_rel)
        mask_path = self._try_resolve(mask_rel)

        # raw depth path: try to infer from rgb path
        depth_path = None
        if rgb_path is not None:
            # common pattern: RGB-D/rgb_noseg/color_00512.png -> RGB-D/depth_noseg/depth_00512.png
            s = str(rgb_path)
            # attempt few naming replacements
            candidates = []
            candidates.append(Path(s.replace("/rgb_noseg/", "/depth_noseg/").replace("color_", "depth_")))
            candidates.append(Path(s.replace("RGB-D/rgb_noseg", "RGB-D/depth_noseg").replace("color_", "depth_")))
            for c in candidates:
                if c.exists():
                    depth_path = c.resolve()
                    break

        # Pose path: try infer from rgb path
        pose_path = None
        if rgb_path is not None:
            srel = str(rgb_rel).replace('\\', '/')
            # common pattern we observed: replace 'RGB-D/rgb_noseg/color_0001.png' -> 'poses/cat/info_0001'
            if "color_" in srel:
                tail = srel.split("color_")[-1].split(".")[0]
                # try typical parent locations
                possible = [
                    self.root / f"poses/cat/info_{tail}",
                    self.root / f"poses/cat/info_{tail}.txt",
                    self.root / f"poses/cat/info_{int(tail):04d}.txt" if tail.isdigit() else None
                ]
                for p in possible:
                    if p is None:
                        continue
                    if p.exists():
                        pose_path = p.resolve()
                        break

        # If require_files and rgb_path not found -> raise with helpful message
        if rgb_path is None:
            tried = [str((self.root / str(rgb_rel)).resolve())]
            raise FileNotFoundError(
                f"RGB file not found for entry idx={idx} (ann entry '{rgb_rel}').\n"
                f"Tried candidate: {tried}\n"
                f"Make sure --data-root is set to the parent containing the 'data/occ_linemod' structure, or adjust the ann paths."
            )

        # Load rgb (safe)
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if rgb is None:
            if self.require_files:
                raise FileNotFoundError(f"Failed to read RGB image at {rgb_path}")
            else:
                rgb = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (self.img_size, self.img_size))

        # Load depth
        depth = None
        if depth_path is not None and depth_path.exists():
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        else:
            # try heuristic fallback: look for depth alongside rgb under root
            alt = self._try_resolve(str(rgb_rel).replace("rgb_noseg", "depth_noseg").replace("color_", "depth_"))
            if alt is not None and alt.exists():
                depth = cv2.imread(str(alt), cv2.IMREAD_UNCHANGED)

        # Load mask
        mask = None
        if mask_path is not None and mask_path.exists():
            m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]))
                mask = (m > 127).astype(np.uint8)

        # convert depth -> points (use mask if present)
        pts_np = depth_to_pointcloud(depth, self.K, mask=mask, depth_scale=self.depth_scale, num_points=self.num_points)

        # Parse pose if available
        R = np.eye(3, dtype=np.float32)
        t = np.zeros(3, dtype=np.float32)
        if pose_path is not None and pose_path.exists():
            try:
                with open(pose_path, "r") as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                for i, L in enumerate(lines):
                    if L.lower().startswith("rotation"):
                        R = np.array([[float(x) for x in lines[i+1].split()],
                                      [float(x) for x in lines[i+2].split()],
                                      [float(x) for x in lines[i+3].split()]], dtype=np.float32)
                    if L.lower().startswith("center"):
                        t = np.array([float(x) for x in lines[i+1].split()], dtype=np.float32)
            except Exception as ex:
                if self.require_files:
                    raise RuntimeError(f"Failed to parse pose file {pose_path}: {ex}")

        # To tensors
        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        pts_t = torch.from_numpy(pts_np).float()
        R_t = torch.from_numpy(R).float()
        t_t = torch.from_numpy(t).float()

        return {"rgb": rgb_t, "points": pts_t, "R": R_t, "t": t_t}
