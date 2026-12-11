# Tests for ignore regions in the detection loss and the training data pipeline.

import types

import cv2
import numpy as np
import torch

from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import v8DetectionLoss

IMGSZ = 128
STRIDES = (8, 16, 32)
REG_MAX = 16
NO = 1 + 4 * REG_MAX  # one class


class _Head:
    stride = torch.tensor([float(s) for s in STRIDES])
    nc = 1
    reg_max = REG_MAX


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.args = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.model = [_Head()]


def _feats(bs=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(bs, NO, IMGSZ // s, IMGSZ // s, generator=g).requires_grad_() for s in STRIDES]


def _anchor_centres():
    """(h*w, 2) pixel centres of all grid points, in the loss order."""
    pts = []
    for s in STRIDES:
        n = IMGSZ // s
        y, x = torch.meshgrid(torch.arange(n) + 0.5, torch.arange(n) + 0.5, indexing="ij")
        pts.append(torch.stack((x, y), -1).view(-1, 2) * s)
    return torch.cat(pts)


def _inside(box_xyxy):
    p = _anchor_centres()
    x0, y0, x1, y1 = box_xyxy
    return (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)


def _xywhn(x0, y0, x1, y1):
    return [(x0 + x1) / 2 / IMGSZ, (y0 + y1) / 2 / IMGSZ, (x1 - x0) / IMGSZ, (y1 - y0) / IMGSZ]


def _batch(people, ignores=None):
    """people / ignores: lists of (image index, (x0, y0, x1, y1) in pixels)."""
    b = {
        "batch_idx": torch.tensor([i for i, _ in people], dtype=torch.float32),
        "cls": torch.zeros(len(people), 1),
        "bboxes": torch.tensor([_xywhn(*bx) for _, bx in people], dtype=torch.float32).view(-1, 4),
    }
    if ignores is not None:
        b["ignore_batch_idx"] = torch.tensor([i for i, _ in ignores], dtype=torch.float32)
        b["ignore_bboxes"] = torch.tensor([_xywhn(*bx) for _, bx in ignores], dtype=torch.float32).view(-1, 4)
    return b


def _run(batch, seed=0, spy=False):
    """Loss vector, per-point gradient of the class logit (bs, h*w) and, with spy, the assigner fg mask."""
    crit = v8DetectionLoss(_Model())
    seen = {}
    if spy:
        orig = crit.ignore_mask

        def ignore_mask(*a):
            seen["fg"] = a[5].clone()
            return orig(*a)

        crit.ignore_mask = ignore_mask
    feats = _feats(seed=seed)
    total, items = crit(feats, batch)
    total.backward()
    g = torch.cat([f.grad[:, 4 * REG_MAX:].reshape(f.shape[0], 1, -1) for f in feats], 2)[:, 0]
    return items, g, seen.get("fg")


def test_no_ignore_matches_original_loss():
    """(1) Without ignore regions the classification loss is the plain BCE of the original code."""
    batch = _batch([(0, (20, 20, 60, 100)), (1, (70, 10, 110, 70))])
    crit = v8DetectionLoss(_Model())
    got = {}
    orig = crit.assigner.forward

    def assigner(*a):
        out = orig(*a)
        got["scores"] = out[2]
        return out

    crit.assigner.forward = assigner
    feats = _feats()
    _, items = crit(feats, batch)
    scores = torch.cat([f.view(2, NO, -1) for f in feats], 2)[:, 4 * REG_MAX:].permute(0, 2, 1)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(scores, got["scores"], reduction="sum")
    ref = ref / max(got["scores"].sum(), 1) * 0.5
    assert torch.allclose(items[1], ref, rtol=1e-5)
    # an empty ignore list changes nothing
    items_empty, _, _ = _run({**batch, "ignore_bboxes": torch.zeros(0, 4), "ignore_batch_idx": torch.zeros(0)})
    assert torch.allclose(items, items_empty)


def test_no_cls_gradient_in_ignored_background():
    """(2) Background points inside an ignore region get no classification loss and no gradient."""
    person, ign = (10, 10, 40, 100), (64, 16, 120, 112)
    _, g_plain, _ = _run(_batch([(0, person)]))
    _, g_ign, fg = _run(_batch([(0, person)], [(0, ign)]), spy=True)
    inside = _inside(ign) & ~fg[0].bool()
    assert inside.sum() > 10
    assert torch.all(g_ign[0, inside] == 0)
    assert torch.all(g_plain[0, inside] != 0)
    outside = ~_inside(ign)
    assert torch.allclose(g_ign[0, outside], g_plain[0, outside])
    assert torch.allclose(g_ign[1], g_plain[1])  # other image untouched


def test_people_overlapping_ignore_train_normally():
    """(3) Points assigned to a labelled person inside an ignore region keep their loss and gradient."""
    person, ign = (40, 20, 90, 110), (20, 10, 120, 120)
    items_plain, g_plain, _ = _run(_batch([(0, person)]))
    items_ign, g_ign, fg = _run(_batch([(0, person)], [(0, ign)]), spy=True)
    fg = fg[0].bool()
    assert fg.any()
    assert torch.allclose(g_ign[0, fg], g_plain[0, fg])
    assert torch.all(g_ign[0, fg] != 0)
    assert torch.allclose(items_ign[[0, 2]], items_plain[[0, 2]])  # box and dfl losses unchanged
    assert torch.all(g_ign[0, _inside(ign) & ~fg] == 0)


def test_images_with_only_ignore_regions():
    """(4) Images with ignore regions and no people, alone or in a batch without any people."""
    ign = (30, 30, 100, 100)
    items, g, _ = _run(_batch([(1, (10, 10, 50, 90))], [(0, ign)]))
    assert torch.isfinite(items).all()
    assert torch.all(g[0, _inside(ign)] == 0) and torch.all(g[0, ~_inside(ign)] != 0)
    items, g, _ = _run(_batch([], [(0, ign), (1, ign)]))
    assert torch.isfinite(items).all() and items[0] == 0 and items[2] == 0
    assert torch.all(g[:, _inside(ign)] == 0)


def test_dataset_keeps_ignore_regions_through_augmentation(tmp_path):
    """Ignore regions are loaded for training only, follow the augmentations and leave the targets."""
    rng = np.random.default_rng(0)
    for split in ("train",):
        for d in ("images", "labels", "ignore"):
            (tmp_path / d / split).mkdir(parents=True)
        for i in range(4):
            cv2.imwrite(str(tmp_path / "images" / split / f"f{i}.jpg"), rng.integers(0, 255, (96, 160, 3), np.uint8))
            (tmp_path / "labels" / split / f"f{i}.txt").write_text("0 0.25 0.5 0.2 0.6\n")
            (tmp_path / "ignore" / split / f"f{i}.txt").write_text("0 0.75 0.5 0.3 0.5\n")
    data = {"names": {0: "person"}, "nc": 1, "channels": 3}
    for mode, expect in (("train", True), ("val", False)):
        cfg = get_cfg(DEFAULT_CFG, {"imgsz": IMGSZ, "mosaic": 1.0, "fliplr": 0.5, "degrees": 10.0})
        ds = build_yolo_dataset(cfg, str(tmp_path / "images" / "train"), 4, data, mode=mode)
        batch = ds.collate_fn([ds[i] for i in range(4)])
        assert (batch["cls"] >= 0).all()
        assert ("ignore_bboxes" in batch) == expect
        if expect:
            assert len(batch["ignore_bboxes"]) == len(batch["ignore_batch_idx"]) > 0


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount]:
                with tempfile.TemporaryDirectory() as t:
                    fn(Path(t))
            else:
                fn()
            print("ok", name)
