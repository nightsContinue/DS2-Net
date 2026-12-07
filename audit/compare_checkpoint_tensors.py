"""Compare model tensors in two Ultralytics checkpoints without modifying them."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def tensor_digest(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def model_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema") or checkpoint.get("model")
    if model is None:
        raise RuntimeError(f"No model found in {path}")
    return model.float().state_dict()


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_checkpoint_tensors.py A.pt B.pt")
    left_path, right_path = map(lambda value: Path(value).resolve(), sys.argv[1:])
    left, right = model_state(left_path), model_state(right_path)
    left_keys, right_keys = set(left), set(right)
    shared = sorted(left_keys & right_keys)
    differing = []
    for key in shared:
        a, b = left[key], right[key]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            max_abs = None
            if a.shape == b.shape and a.numel() and a.is_floating_point() and b.is_floating_point():
                max_abs = float((a - b).abs().max())
            differing.append(
                {
                    "key": key,
                    "left_shape": list(a.shape),
                    "right_shape": list(b.shape),
                    "left_digest": tensor_digest(a),
                    "right_digest": tensor_digest(b),
                    "max_abs_diff": max_abs,
                }
            )
    print(
        json.dumps(
            {
                "left": str(left_path),
                "right": str(right_path),
                "left_tensor_count": len(left),
                "right_tensor_count": len(right),
                "only_left": sorted(left_keys - right_keys),
                "only_right": sorted(right_keys - left_keys),
                "differing_tensor_count": len(differing),
                "differing_examples": differing[:10],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
