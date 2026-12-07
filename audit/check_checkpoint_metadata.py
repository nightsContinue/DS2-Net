"""Print non-tensor metadata needed to audit saved Ultralytics checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    for raw_path in sys.argv[1:]:
        path = Path(raw_path).resolve()
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = checkpoint.get("ema") or checkpoint.get("model")
        head = model.model[-1] if model is not None and hasattr(model, "model") else None
        yaml = getattr(model, "yaml", {}) if model is not None else {}
        args = checkpoint.get("train_args", {})
        summary = {
            "path": str(path),
            "date": str(checkpoint.get("date")),
            "version": checkpoint.get("version"),
            "epoch": checkpoint.get("epoch"),
            "best_fitness": checkpoint.get("best_fitness"),
            "model_yaml_file": yaml.get("yaml_file") if isinstance(yaml, dict) else None,
            "yaml_reg_max": yaml.get("reg_max") if isinstance(yaml, dict) else None,
            "yaml_end2end": yaml.get("end2end") if isinstance(yaml, dict) else None,
            "head_reg_max": getattr(head, "reg_max", None),
            "head_end2end": getattr(head, "end2end", None),
            "head_levels": getattr(head, "nl", None),
            "head_strides": getattr(head, "stride", None).tolist() if getattr(head, "stride", None) is not None else None,
            "train_args": {
                key: args.get(key)
                for key in (
                    "model", "data", "epochs", "batch", "imgsz", "optimizer", "seed",
                    "deterministic", "amp", "half", "lr0", "lrf", "momentum",
                    "weight_decay", "warmup_epochs", "warmup_momentum", "iou", "max_det", "nms"
                )
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
