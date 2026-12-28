"""Head-to-Head Training, Generalization, Degradation & Ablation Benchmark.

Trains EquiGrasp-Nano, its controlled ablations, and classic open-source robotic grasping
baselines (GG-CNN, MobileNetV3-Grasp, GR-ConvNet) under the exact same protocol on GPU/CPU,
evaluating:
  1. In-Distribution Grasp Accuracy (Cornell/Jacquard IoU >= 0.25 & Angle <= 30 deg)
  2. Zero-Shot C4 Rotation Generalization (unseen 90/180/270 deg)
  3. Zero-Shot Continuous SO(2) Rotation Generalization (arbitrary unseen angles)
  4. Harsh Illumination / Glare / Depth-Noise Degradation Robustness
  5. Risk-Adjusted Uncertainty Decoding Gain on Degraded Scenes
  6. Exact Mathematical C4 Equivariance Error
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader

from equigrasp_nano.data.sim_grasp import RoboGraspSimDataset
from equigrasp_nano.losses import UncertaintyGraspLoss
from equigrasp_nano.metrics import (
    decode_top_grasp,
    evaluate_grasp_success,
    measure_c4_equivariance_error,
)
from equigrasp_nano.models import build_model


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_dataset(
    model: torch.nn.Module,
    dataset: RoboGraspSimDataset,
    device: torch.device,
    risk_lambda: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    successes = 0
    ious = []
    ang_errs = []

    # Batch forward for speed
    batch_size = 32
    n = len(dataset)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xs = []
        gt_lists = []
        for idx in range(start, end):
            x, _, gts = dataset.get_sample_with_gt(idx)
            xs.append(x)
            gt_lists.append(gts)
        xb = torch.stack(xs, dim=0).to(device)
        out = model(xb)
        q_np = out["q"].cpu().numpy()
        c_np = out["cos"].cpu().numpy()
        s_np = out["sin"].cpu().numpy()
        w_np = out["width"].cpu().numpy()
        lv_np = out["log_var"].cpu().numpy()

        for i in range(end - start):
            pred = decode_top_grasp(
                q_np[i], c_np[i], s_np[i], w_np[i], lv_np[i], risk_lambda=risk_lambda
            )
            ok, iou, ang = evaluate_grasp_success(pred, gt_lists[i])
            if ok:
                successes += 1
            ious.append(iou)
            ang_errs.append(ang)

    return {
        "acc": 100.0 * successes / n,
        "mean_iou": float(np.mean(ious)),
        "mean_ang_err_deg": float(np.mean(ang_errs)),
    }


def train_one_model(
    model_name: str,
    train_ds: RoboGraspSimDataset,
    eval_sets: Dict[str, RoboGraspSimDataset],
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
    save_dir: Path | None = None,
) -> Dict:
    set_seed(seed)
    model = build_model(model_name, in_channels=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = UncertaintyGraspLoss()

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    t0 = time.perf_counter()
    loss_history: List[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = {k: v.to(device, non_blocking=True) for k, v in yb.items()}
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            losses = criterion(pred, yb)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(losses["loss"].item()) * xb.size(0)
        scheduler.step()
        loss_history.append(ep_loss / len(train_ds))

    train_time_s = time.perf_counter() - t0

    # Measure exact C4 equivariance error on a real test batch
    sample_x = torch.stack([eval_sets["val_id"].get_sample_with_gt(i)[0] for i in range(4)]).to(device)
    equiv_err = measure_c4_equivariance_error(model, sample_x)

    # Evaluate across all splits
    metrics = {}
    for split_name, ds in eval_sets.items():
        metrics[split_name] = evaluate_dataset(model, ds, device, risk_lambda=0.0)

    # Also evaluate Risk-Adjusted Safe Grasp Decoding on degraded split
    metrics["test_degraded_uq"] = evaluate_dataset(
        model, eval_sets["test_degraded"], device, risk_lambda=0.6
    )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / f"{model_name}.pt")

    res = {
        "model": model_name,
        "params": n_params,
        "train_time_s": round(train_time_s, 2),
        "final_loss": round(loss_history[-1], 4),
        "loss_history": [round(v, 4) for v in loss_history],
        "equiv_err": equiv_err,
        "metrics": metrics,
    }
    print(
        f"[{model_name:20s}] params={n_params:8,d} | "
        f"ID={metrics['val_id']['acc']:5.1f}% | "
        f"Rot90={metrics['test_rot90']['acc']:5.1f}% | "
        f"RotAny={metrics['test_rot_any']['acc']:5.1f}% | "
        f"Degr={metrics['test_degraded']['acc']:5.1f}% (UQ:{metrics['test_degraded_uq']['acc']:5.1f}%) | "
        f"EqErr={equiv_err['max_err_overall']:.2e} | {train_time_s:.1f}s"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="EquiGrasp-Nano Head-to-Head Benchmark")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(ROOT / "assets" / "benchmark_results.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running EquiGrasp-Nano Benchmark on device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    print("Generating deterministic RoboGraspSim datasets...")
    train_ds = RoboGraspSimDataset(args.train_size, args.img_size, angle_mode="canonical", degraded=False, seed=100)
    eval_sets = {
        "val_id": RoboGraspSimDataset(args.eval_size, args.img_size, angle_mode="canonical", degraded=False, seed=20000),
        "test_rot90": RoboGraspSimDataset(args.eval_size, args.img_size, angle_mode="rot90", degraded=False, seed=30000),
        "test_rot_any": RoboGraspSimDataset(args.eval_size, args.img_size, angle_mode="full_rot", degraded=False, seed=40000),
        "test_degraded": RoboGraspSimDataset(args.eval_size, args.img_size, angle_mode="full_rot", degraded=True, seed=50000),
    }

    models_to_run = [
        "equigrasp_nano",
        "equigrasp_no_geofreq",
        "plain_nano",
        "ggcnn",
        "mobilenetv3_grasp",
        "grconvnet",
    ]

    ckpt_dir = ROOT / "assets" / "checkpoints"
    all_results = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "config": vars(args),
        "models": {},
    }

    for name in models_to_run:
        res = train_one_model(
            model_name=name,
            train_ds=train_ds,
            eval_sets=eval_sets,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            save_dir=ckpt_dir,
        )
        all_results["models"][name] = res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
