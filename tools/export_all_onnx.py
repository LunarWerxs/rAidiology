"""ONNX export check on small stand-ins for the 7 rAidiology model families + spine outliner.

It cannot export a trained model: the networks below are small made-up ones, so `export` refuses. The fracture
detector has its own exporter, tools/export_detector_onnx.py.

Run `python tools/export_all_onnx.py --selftest` to verify the 8 stand-ins export cleanly
and match ONNX Runtime output within tolerance (max_abs_diff <= 1e-4).
"""
import argparse
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

MODELS = (
    "fracture-detector",
    "chest-xray",
    "mammography",
    "spine-xray-corners",
    "disc-grader",
    "ct-segmenter",
    "lung-nodules",
    "spine-outliner",
)


def export_module(model, example_inputs, out_path, input_names, output_names, meta=None, opset=18):
    """Export a PyTorch nn.Module to ONNX, attach metadata, and verify ORT parity."""
    import onnx  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415

    model.eval()
    if not isinstance(example_inputs, tuple):
        example_inputs = (example_inputs,)
    torch.onnx.export(
        model,
        example_inputs,
        out_path,
        input_names=list(input_names),
        output_names=list(output_names),
        opset_version=opset,
        dynamo=False,
    )
    if meta:
        g = onnx.load(out_path)
        for k, v in meta.items():
            p = g.metadata_props.add()
            p.key = str(k)
            p.value = str(v)
        onnx.save(g, out_path)

    with torch.no_grad():
        ref = model(*example_inputs)
    ref_list = list(ref) if isinstance(ref, (tuple, list)) else [ref]

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    feed = {name: inp.detach().cpu().numpy() for name, inp in zip(input_names, example_inputs)}
    got = sess.run(None, feed)
    max_diff = 0.0
    for r, g_arr in zip(ref_list, got):
        d = float(np.max(np.abs(r.detach().cpu().numpy() - g_arr)))
        max_diff = max(max_diff, d)
    if max_diff > 1e-4:
        raise AssertionError(f"ONNX parity mismatch for {out_path}: max_abs_diff={max_diff:.6f}")
    return max_diff


def _build_synthetic(name):
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415

    if name == "fracture-detector":
        from modalities.xray.eval.detector import ResNetFPNDetector
        m = ResNetFPNDetector(widths=(8, 16, 32, 64), fpn=16)
        class Wrap(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
            def forward(self, x):
                return self.net.forward_onnx(x)
        return Wrap(m), (torch.randn(1, 1, 128, 128),), ("pixels",), ("prob", "loc_map", "part_probs")

    if name == "chest-xray":
        m = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 15))
        return m, (torch.randn(1, 1, 128, 128),), ("pixels",), ("logits",)

    if name == "mammography":
        m = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1))
        return m, (torch.randn(1, 1, 128, 80),), ("pixels",), ("logit",)

    if name == "spine-xray-corners":
        m = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 22, 1))
        return m, (torch.randn(1, 1, 128, 96),), ("pixels",), ("heatmaps",)

    if name == "disc-grader":
        # Avoid colliding with cached `prepare`/`datasets`/`split` modules from other modalities
        for mod in ("prepare", "datasets", "split", "preds"):
            sys.modules.pop(mod, None)
        spine_eval = os.path.join(ROOT, "modalities", "spine_mri", "eval")
        sys.path.insert(0, spine_eval)
        from modalities.spine_mri.eval.grader import Net
        m = Net(width=8)
        return m, (torch.randn(1, 2, 5, 80, 112), torch.tensor([1.0])), ("crops", "has_t1"), ("logits",)

    if name == "ct-segmenter":
        m = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv3d(8, 6, 1))
        return m, (torch.randn(1, 1, 16, 16, 16),), ("ct",), ("logits",)

    if name == "lung-nodules":
        from modalities.ct.eval.nodule_det2 import Det2
        det = Det2(widths=(4, 8, 16, 24), fpn=8)
        class Wrap(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
            def forward(self, x):
                h, s, o = self.net(x)[0]
                return h, s, o
        return Wrap(det), (torch.randn(1, 1, 32, 32, 32),), ("ct",), ("heat", "size", "offset")

    if name == "spine-outliner":
        from modalities.spine_mri.outliner import build_outliner3d
        m = build_outliner3d(in_ch=1, width=8, n_classes=6)
        return m, (torch.randn(1, 1, 8, 32, 32),), ("mri",), ("out",)

    raise ValueError(f"Unknown model family: {name}")


def selftest():
    try:
        import onnx  # noqa: F401, PLC0415
        import onnxruntime  # noqa: F401, PLC0415
    except ImportError as exc:
        print(f"export_all_onnx selftest SKIP ({exc}; run with system Python that has onnxruntime)")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        results = {}
        for name in MODELS:
            m, ex, in_n, out_n = _build_synthetic(name)
            p = os.path.join(tmp, f"{name}.onnx")
            diff = export_module(m, ex, p, in_n, out_n, meta={"raidiology_model": name})
            results[name] = round(diff, 7)
        print("export_all_onnx selftest OK:", results)
    return 0


def export_checkpoint(name, ckpt_path, out_path, opset=18):
    """Refuses. Every family here is built by `_build_synthetic` as a small stand-in network, which proves the
    export step and nothing about a trained model: real weights do not fit it, or worse, it is not their network."""
    instead = (" For the fracture detector use python tools/export_detector_onnx.py."
               if name == "fracture-detector" else " There is no exporter for this model yet.")
    raise SystemExit("cannot export %s from a checkpoint: this tool only builds a small stand-in network for its "
                     "self-test, not the trained one. Nothing was written.%s" % (name, instead))


def main():
    ap = argparse.ArgumentParser(description="ONNX export check for rAidiology's model families.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    ex = sub.add_parser("export", help="Refuses: this tool cannot export a trained model.")
    ex.add_argument("--model", required=True, choices=MODELS)
    ex.add_argument("--ckpt", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--opset", type=int, default=18)
    a = ap.parse_args()
    if a.cmd == "export":
        raise SystemExit(export_checkpoint(a.model, a.ckpt, a.out, opset=a.opset))
    if a.list:
        print("\n".join(MODELS))
    elif a.selftest:
        raise SystemExit(selftest())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
