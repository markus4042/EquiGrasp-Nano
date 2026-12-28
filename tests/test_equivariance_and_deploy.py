"""Unit tests verifying:
1. Exact mathematical C4 equivariance (< 1e-5 max error) of EquiGrasp-Nano across all 4 rotations
   for Q, width, uncertainty, AND sign-alternating (cos 2theta, sin 2theta).
2. Lossless Structural Re-parameterization (`.deploy()`): train-graph vs deployed-graph max diff < 1e-4.
3. Exact C4 equivariance preserved AFTER `.deploy()`.
4. Parameter counts and forward/backward passes for all models & baselines.
5. Rotated rectangle IoU & grasp metric correctness.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

# Allow running directly without installing package
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from equigrasp_nano.losses import UncertaintyGraspLoss
from equigrasp_nano.metrics import (
    GraspRect,
    angle_diff_deg,
    measure_c4_equivariance_error,
    rotated_rect_iou,
)
from equigrasp_nano.models import EquiGraspNano, build_model


def test_exact_c4_equivariance() -> None:
    torch.manual_seed(0)
    model = EquiGraspNano(in_channels=4, base_channels=8, use_geofreq=True)
    # Run a few dummy train steps so BatchNorm running stats are non-trivial
    model.train()
    for _ in range(3):
        _ = model(torch.randn(2, 4, 64, 64))
    model.eval()

    x = torch.randn(2, 4, 64, 64)
    errs = measure_c4_equivariance_error(model, x)
    print(f"[Equivariance Train-Graph] {errs}")
    assert errs["max_err_overall"] < 1e-5, f"C4 equivariance violated: {errs}"


def test_lossless_reparameterization_deploy() -> None:
    torch.manual_seed(1)
    model = EquiGraspNano(in_channels=4, base_channels=8, use_geofreq=True)
    model.train()
    for _ in range(3):
        _ = model(torch.randn(2, 4, 64, 64))
    model.eval()

    deployed = copy.deepcopy(model).deploy()
    x = torch.randn(2, 4, 64, 64)
    with torch.no_grad():
        out_train = model(x)
        out_deploy = deployed(x)

    max_diff = max(float((out_train[k] - out_deploy[k]).abs().max().item()) for k in out_train)
    print(f"[Deploy Equivalence] max abs diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Deploy output mismatch: {max_diff}"

    # Verify deployed model is STILL strictly C4-equivariant!
    errs_dep = measure_c4_equivariance_error(deployed, x)
    print(f"[Equivariance Deployed-Graph] {errs_dep}")
    assert errs_dep["max_err_overall"] < 1e-5, f"Deployed C4 equivariance violated: {errs_dep}"


def test_all_models_and_gradients() -> None:
    names = [
        "equigrasp_pico",
        "equigrasp_nano",
        "equigrasp_small",
        "equigrasp_no_geofreq",
        "plain_nano",
        "ggcnn",
        "grconvnet",
        "mobilenetv3_grasp",
        "tf_grasp",
        "equiv_grasp_std",
    ]
    criterion = UncertaintyGraspLoss()
    x = torch.randn(2, 4, 64, 64)
    target = {
        "q": torch.rand(2, 1, 64, 64),
        "cos": torch.rand(2, 1, 64, 64) * 2 - 1,
        "sin": torch.rand(2, 1, 64, 64) * 2 - 1,
        "width": torch.rand(2, 1, 64, 64),
    }
    for name in names:
        m = build_model(name, in_channels=4)
        n_params = sum(p.numel() for p in m.parameters())
        out = m(x)
        losses = criterion(out, target)
        losses["loss"].backward()
        assert out["q"].shape == (2, 1, 64, 64)
        print(f"  {name:24s} | params = {n_params:9,d} | loss = {losses['loss'].item():.4f}")


def test_metrics_geometry() -> None:
    g1 = GraspRect(50.0, 50.0, 0.3, 20.0, 10.0)
    assert abs(rotated_rect_iou(g1, g1) - 1.0) < 1e-6
    g2 = GraspRect(50.0, 50.0, 0.3 + math.pi, 20.0, 10.0)
    assert angle_diff_deg(g1.angle, g2.angle) < 1e-6
    assert abs(rotated_rect_iou(g1, g2) - 1.0) < 1e-6
    g_far = GraspRect(10.0, 10.0, 0.0, 10.0, 10.0)
    assert rotated_rect_iou(g1, g_far) == 0.0


if __name__ == "__main__":
    test_exact_c4_equivariance()
    test_lossless_reparameterization_deploy()
    test_all_models_and_gradients()
    test_metrics_geometry()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
