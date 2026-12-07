"""Train a model using a user-supplied configuration."""

import argparse
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import YAML


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", help="Override the dataset YAML path")
    parser.add_argument("--device", help="Override the training device, e.g. 0 or cpu")
    args = parser.parse_args()
    settings = YAML.load(args.config)
    model = YOLO(settings.pop("model"))
    if args.data:
        settings["data"] = args.data
    if args.device:
        settings["device"] = args.device
    model.train(**settings)


if __name__ == "__main__":
    main()
