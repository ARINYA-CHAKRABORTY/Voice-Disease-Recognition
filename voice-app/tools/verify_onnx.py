"""
verify_onnx.py - prove that the phone model gives the same numbers as the laptop.

It loads model/voice_vital.onnx with onnxruntime and compares every score with the
PyTorch reference saved by make_reference.py.

Needs onnxruntime + numpy (any Python). Example with the portable one used here:
    /tmp/py312/python.exe verify_onnx.py

  Exit code 0 means every clip kept the same top finding and every score stayed
  within 0.01 (the encoder is fp32 on the phone, the laptop stores frames as fp16).
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"


def main() -> None:
    ref_path = MODEL_DIR / "_verify" / "reference.json"
    if not ref_path.is_file():
        raise SystemExit("Run make_reference.py first (it needs torch).")
    reference = json.loads(ref_path.read_text())
    order = reference["order"]
    meta = json.loads((MODEL_DIR/"heads.json").read_text())
    if meta != json.loads((ROOT/"android/app/src/main/assets/heads.json").read_text()) or meta["order"] != order:
        raise ValueError("Model metadata or output order mismatch")
    outputs = {}

    session = ort.InferenceSession(
        str(MODEL_DIR / "voice_vital.onnx"), providers=["CPUExecutionProvider"]
    )
    print(f"onnxruntime {ort.__version__}, {len(order)} outputs")

    worst = 0.0
    same_top = 0
    total = 0
    for name, clip in reference["clips"].items():
        audio = np.load(MODEL_DIR / "_verify" / f"{name}.npy").astype(np.float32)
        got = session.run(["scores"], {"input_values": audio[None, :]})[0]
        if got.size != len(order) or not np.isfinite(got).all():
            raise ValueError("Invalid ONNX tensor")
        outputs[name] = dict(zip(order, map(float,got), strict=True))
        diffs = {k: abs(clip["scores"][k] - float(got[i])) for i, k in enumerate(order)}
        clip_worst = max(diffs.values())
        worst = max(worst, clip_worst)
        worst_key = max(diffs, key=diffs.get)
        ref_top = sorted(clip["scores"].items(), key=lambda kv: kv[1], reverse=True)[:3]
        onnx_top = sorted(
            ((k, float(got[i])) for i, k in enumerate(order)), key=lambda kv: kv[1], reverse=True
        )[:3]
        total += 1
        if ref_top[0][0] == onnx_top[0][0]:
            same_top += 1
        print(f"\n{name} ({clip['seconds']} s): max difference {clip_worst:.6f} on {worst_key} "
              f"(laptop {clip['scores'][worst_key]:.4f} vs desktop ONNX {float(got[order.index(worst_key)]):.4f})")
        print("   laptop top:", ", ".join(f"{k}={v:.4f}" for k, v in ref_top))
        print("   ONNX top :", ", ".join(f"{k}={v:.4f}" for k, v in onnx_top))

    # The encoder runs in fp32 on the phone and the laptop frames are stored as fp16,
    # so a score can move in the third decimal. The ranking must not change.
    (ROOT/"audit").mkdir(exist_ok=True)
    (ROOT/"audit/desktop-onnx.json").write_text(json.dumps(outputs,indent=2))
    verdict = "PASS" if (same_top == total and worst <= 0.01) else "FAIL"
    print(f"\n{same_top}/{total} clips keep the same top finding")
    print(f"worst difference over all heads and clips: {worst:.6f} -> {verdict}")
    if verdict != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
