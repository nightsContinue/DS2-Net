 DS<sup>2</sup>Net

Dense Spatial Modulation &amp; Sparse Strip Propagation Network
 **空间稠密调制与条带稀疏传播协同的交通标志检测方法**

 DS<sup>2</sup>Net is a traffic-sign detector designed for complex road scenes, where small signs, long imaging distances, occlusion, and cluttered backgrounds make reliable detection difficult. The paper has been accepted; formal publication details will be added after they are available.

<p align="center">
  <img width="1324" height="956" alt="image" src="https://github.com/user-attachments/assets/ca06c299-17ae-488b-a932-53f063844d3d" alt="Overview of the DS2Net architecture" width="100%" />
</p>

## Highlights

- **Spatially Adaptive Feature Modulation (SAFM):** enhances sign responses and suppresses distracting background patterns in shallow, high-resolution features with position-dependent modulation.
- **Directional Strip Attention Module (DSAM):** aggregates feature information along horizontal and vertical strips to strengthen edges, contours, and regular geometric structures.
- **Dense modulation followed by sparse propagation:** places SAFM in the shallow backbone and DSAM in the feature-fusion stage, so spatial detail is improved before directional structure is refined.
- **Strong small-object performance:** the method reaches an AP@[0.50:0.95] of **0.710** on TT100K and **0.558** on CCTSDB2021.

## Method

 DS<sup>2</sup>Net uses a two-stage feature enhancement path:

1. **Dense spatial modulation.** SAFM divides projected shallow features into a modulation branch and a skip branch. Multi-scale context produces spatially varying gains for the modulation branch, while the skip branch preserves fine local detail.
2. **Sparse directional propagation.** DSAM applies horizontal and vertical strip aggregation with two receptive-field scales (K = 7 and K = 11). This efficiently emphasizes the directional structures that commonly characterize traffic signs.

The resulting detector retains a high-resolution prediction branch and applies DSAM to fused multi-scale features before detection.

## Results

All results use the COCO evaluation protocol with `maxDets = 100`. `AP_s` denotes AP@[0.50:0.95] for small objects.



<p align="center">
  <img src="检测性能对比_紧凑版.png" alt="TT100K detection-performance comparison" width="82%">
</p>

## Public tools

This release includes general-purpose training, benchmarking, visualization and COCO evaluation utilities. Supply your own model, class names, data paths and experiment settings when running them. The DS²Net implementation and experiment files are currently withheld.

Install the bundled framework with `python -m pip install -e .`. The COCO evaluator also requires `pycocotools`.

| Tool | Inputs |
| --- | --- |
| `train.py` | A training YAML supplied with `--config` that specifies a model and dataset |
| `benchmark_fps.py` | One or more model files supplied with `--model` |
| `visualization.py` | Checkpoints and an image directory supplied with `--weights` and `--images` |
| `tools-TT100k/` and `tools-CCTSDB2021/` | YOLO labels and ordered class names for conversion, or COCO ground truth and predictions for evaluation |
| `audit/` | Checkpoint metadata inspection and tensor comparison |

## Citation

The paper has been accepted. Please replace this section with the official journal citation, DOI, and BibTeX entry once the publication metadata is available.

```bibtex
@article{yang_ds2net,
  title   = {DS2Net: Dense Spatial Modulation and Sparse Strip Propagation Network for Traffic Sign Detection},
  author  = {Yang, Gaoming and Lu, Kaixuan},
  note    = {Accepted; bibliographic details to be added}
}
```

## License

The bundled Ultralytics framework includes its AGPL-3.0 license in [LICENSE](LICENSE). Please contact the authors about reuse of the paper figures and other project materials.

## Contact

- **Kaixuan Lu** — kxlu@aust.edu.cn
