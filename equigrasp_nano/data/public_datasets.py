"""Plug-and-Play PyTorch Dataset Loaders for Public Robotic Grasping Benchmarks:
  1. Cornell Grasping Dataset (Lenz et al., IJRR 2015)
  2. Jacquard Grasping Dataset (Depierre et al., IROS 2018)

Allows anyone cloning EquiGrasp-Nano with a GPU to train & evaluate directly on standard
public robotic grasping datasets without modifying any training code.
"""

from __future__ import annotations

import glob
import math
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from equigrasp_nano.metrics import GraspRect


def _render_grasp_maps(
    gt_list: List[GraspRect], img_size: int, max_width_px: float = 150.0
) -> Dict[str, np.ndarray]:
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    q_map = np.zeros((img_size, img_size), dtype=np.float32)
    cos_map = np.zeros((img_size, img_size), dtype=np.float32)
    sin_map = np.zeros((img_size, img_size), dtype=np.float32)
    w_map = np.zeros((img_size, img_size), dtype=np.float32)

    for gt in gt_list:
        c = math.cos(gt.angle)
        s = math.sin(gt.angle)
        dx = xx - gt.cx
        dy = yy - gt.cy
        u = c * dx + s * dy
        v = -s * dx + c * dy
        # Center 1/3 of the grasp rectangle is positive
        mask = (np.abs(u) <= gt.width * 0.25) & (np.abs(v) <= gt.height * 0.45)
        q_map[mask] = 1.0
        cos_map[mask] = math.cos(2.0 * gt.angle)
        sin_map[mask] = math.sin(2.0 * gt.angle)
        w_map[mask] = min(gt.width / max_width_px, 1.0)

    return {
        "q": q_map[None, :, :],
        "cos": cos_map[None, :, :],
        "sin": sin_map[None, :, :],
        "width": w_map[None, :, :],
    }


class CornellGraspDataset(Dataset):
    """Standard Cornell Grasping Dataset loader.

    Expected directory structure:
        root/
          01/pcd0100r.png, pcd0100d.tiff, pcd0100cpos.txt, ...
          02/...
    """

    def __init__(
        self,
        root: str,
        output_size: int = 224,
        start: float = 0.0,
        end: float = 1.0,
    ):
        super().__init__()
        self.output_size = output_size
        grasp_files = sorted(glob.glob(os.path.join(root, "*", "pcd*cpos.txt")))
        if not grasp_files:
            grasp_files = sorted(glob.glob(os.path.join(root, "pcd*cpos.txt")))
        n = len(grasp_files)
        self.grasp_files = grasp_files[int(n * start) : int(n * end)]

    def __len__(self) -> int:
        return len(self.grasp_files)

    @staticmethod
    def _parse_cpos(path: str) -> List[GraspRect]:
        rects: List[GraspRect] = []
        with open(path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        for i in range(0, len(lines) - 3, 4):
            pts = np.array([[float(v) for v in lines[i + j].split()] for j in range(4)])
            if np.isnan(pts).any():
                continue
            cx, cy = pts.mean(axis=0)
            dx, dy = pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1]
            angle = math.atan2(dy, dx)
            angle = ((angle + math.pi * 0.5) % math.pi) - math.pi * 0.5
            width = float(np.linalg.norm(pts[1] - pts[0]))
            height = float(np.linalg.norm(pts[2] - pts[1]))
            rects.append(GraspRect(float(cx), float(cy), angle, width, height))
        return rects

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        cpos = self.grasp_files[idx]
        rgb_path = cpos.replace("cpos.txt", "r.png")
        depth_path = cpos.replace("cpos.txt", "d.tiff")

        rgb_img = Image.open(rgb_path).convert("RGB")
        orig_w, orig_h = rgb_img.size
        rgb = np.asarray(rgb_img.resize((self.output_size, self.output_size)), dtype=np.float32) / 255.0
        rgb = rgb.transpose(2, 0, 1)

        if os.path.exists(depth_path):
            d_img = Image.open(depth_path).resize((self.output_size, self.output_size))
            depth = np.asarray(d_img, dtype=np.float32)
            depth = np.nan_to_num(depth, nan=0.0)
            d_min, d_max = float(depth.min()), float(depth.max())
            depth = (depth - d_min) / max(d_max - d_min, 1e-6)
        else:
            depth = np.zeros((self.output_size, self.output_size), dtype=np.float32)

        sx = self.output_size / float(orig_w)
        sy = self.output_size / float(orig_h)
        gt_list = []
        for g in self._parse_cpos(cpos):
            gt_list.append(
                GraspRect(g.cx * sx, g.cy * sy, g.angle, g.width * sx, g.height * sy)
            )
        targets = _render_grasp_maps(gt_list, self.output_size)
        rgbd = np.concatenate([rgb, depth[None, :, :]], axis=0).astype(np.float32)
        return torch.from_numpy(rgbd), {k: torch.from_numpy(v) for k, v in targets.items()}


class JacquardGraspDataset(Dataset):
    """Standard Jacquard Grasping Dataset loader.

    Expected directory structure:
        root/<object_id>/<id>_RGB.png, <id>_perfect_depth.tiff, <id>_grasps.txt
    """

    def __init__(
        self,
        root: str,
        output_size: int = 224,
        start: float = 0.0,
        end: float = 1.0,
    ):
        super().__init__()
        self.output_size = output_size
        grasp_files = sorted(glob.glob(os.path.join(root, "*", "*_grasps.txt")))
        n = len(grasp_files)
        self.grasp_files = grasp_files[int(n * start) : int(n * end)]

    def __len__(self) -> int:
        return len(self.grasp_files)

    @staticmethod
    def _parse_jacquard(path: str) -> List[GraspRect]:
        rects: List[GraspRect] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(";")
                if len(parts) < 5:
                    continue
                x, y, theta_deg, w, h = [float(p) for p in parts[:5]]
                angle = ((math.radians(-theta_deg) + math.pi * 0.5) % math.pi) - math.pi * 0.5
                rects.append(GraspRect(x, y, angle, w, h))
        return rects

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        gpath = self.grasp_files[idx]
        rgb_path = gpath.replace("_grasps.txt", "_RGB.png")
        depth_path = gpath.replace("_grasps.txt", "_perfect_depth.tiff")

        rgb_img = Image.open(rgb_path).convert("RGB")
        orig_w, orig_h = rgb_img.size
        rgb = np.asarray(rgb_img.resize((self.output_size, self.output_size)), dtype=np.float32) / 255.0
        rgb = rgb.transpose(2, 0, 1)

        if os.path.exists(depth_path):
            d_img = Image.open(depth_path).resize((self.output_size, self.output_size))
            depth = np.asarray(d_img, dtype=np.float32)
            depth = np.nan_to_num(depth, nan=0.0)
            d_min, d_max = float(depth.min()), float(depth.max())
            depth = (depth - d_min) / max(d_max - d_min, 1e-6)
        else:
            depth = np.zeros((self.output_size, self.output_size), dtype=np.float32)

        sx = self.output_size / float(orig_w)
        sy = self.output_size / float(orig_h)
        gt_list = [
            GraspRect(g.cx * sx, g.cy * sy, g.angle, g.width * sx, g.height * sy)
            for g in self._parse_jacquard(gpath)
        ]
        targets = _render_grasp_maps(gt_list, self.output_size)
        rgbd = np.concatenate([rgb, depth[None, :, :]], axis=0).astype(np.float32)
        return torch.from_numpy(rgbd), {k: torch.from_numpy(v) for k, v in targets.items()}
