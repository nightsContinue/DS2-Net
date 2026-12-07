#!/usr/bin/env python3
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
YOLO26 轻量级实时性推理测试脚本 (FPS Benchmark)

支持功能:
  - 纯模型推理 FPS 测试 (不含前后处理)
  - 端到端推理 FPS 测试 (含前后处理 + NMS)
  - 多输入尺寸对比
  - 多模型对比 (原始 vs 改进)
  - TensorRT/ONNX 导出后 FPS 测试
  - 显存占用监控

用法:
  python benchmark_fps.py --model yolo26n.yaml     # 测试单个模型
  python benchmark_fps.py --model model.pt --imgsz 320 640 1280     # 多尺寸对比
  python benchmark_fps.py --model model.pt --export                 # 测试 ONNX/TensorRT 导出后性能
"""

import argparse
import os
import sys
import time
import gc
from pathlib import Path

import numpy as np
import torch

# 添加项目根目录到 Python 路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.benchmarks import ProfileModels
from ultralytics.utils.torch_utils import select_device


# ============================================================================
# 核心 FPS 测试函数
# ============================================================================

def benchmark_pure_inference(
    model,
    imgsz: int = 640,
    batch_size: int = 1,
    num_warmup: int = 50,
    num_timed: int = 200,
    device: str = "",
    half: bool = False,
) -> dict:
    """测试纯模型推理速度 (不含前后处理).

    Args:
        model: YOLO 模型实例.
        imgsz: 输入图像尺寸.
        batch_size: 批处理大小.
        num_warmup: 预热迭代次数.
        num_timed: 计时迭代次数.
        device: 设备 (空字符串表示自动选择).
        half: 是否使用 FP16 推理.

    Returns:
        dict: 包含推理延迟和 FPS 的字典.
    """
    # 确定设备
    dt = select_device(device)
    is_cuda = dt.type == "cuda"

    # 准备输入张量
    dummy_input = torch.randn(batch_size, 3, imgsz, imgsz, device=dt)
    if half and is_cuda:
        dummy_input = dummy_input.half()

    # 获取底层 PyTorch 模型
    if hasattr(model, 'model') and hasattr(model.model, 'model'):
        torch_model = model.model.model
    elif hasattr(model, 'model'):
        torch_model = model.model
    else:
        torch_model = model

    torch_model = torch_model.to(dt).eval()
    if half and is_cuda:
        torch_model = torch_model.half()

    # 预热
    LOGGER.info(f"  预热中 ({num_warmup} 次迭代)...")
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = torch_model(dummy_input)

    # 同步 GPU
    if is_cuda:
        torch.cuda.synchronize()

    # 计时推理
    LOGGER.info(f"  计时推理 ({num_timed} 次迭代)...")
    timings = []
    with torch.no_grad():
        for _ in range(num_timed):
            if is_cuda:
                torch.cuda.synchronize()
            t_start = time.perf_counter()
            _ = torch_model(dummy_input)
            if is_cuda:
                torch.cuda.synchronize()
            t_end = time.perf_counter()
            timings.append((t_end - t_start) * 1000)  # ms

    timings = np.array(timings)
    avg_ms = float(np.mean(timings))
    std_ms = float(np.std(timings))
    fps = 1000.0 / avg_ms * batch_size

    return {
        "avg_latency_ms": round(avg_ms, 2),
        "std_latency_ms": round(std_ms, 2),
        "fps": round(fps, 1),
        "batch_size": batch_size,
        "imgsz": imgsz,
        "half": half,
        "device": str(dt),
    }


def benchmark_end_to_end(
    model,
    imgsz: int = 640,
    num_warmup: int = 20,
    num_timed: int = 100,
    device: str = "",
    half: bool = False,
) -> dict:
    """测试端到端推理速度 (含前后处理和 NMS).

    Args:
        model: YOLO 模型实例.
        imgsz: 输入图像尺寸.
        num_warmup: 预热迭代次数.
        num_timed: 计时迭代次数.
        device: 设备.
        half: 是否使用 FP16.

    Returns:
        dict: 包含各阶段延迟和 FPS 的字典.
    """
    # 创建随机图像 (uint8 numpy 格式以模拟真实输入)
    dummy_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # 预热
    LOGGER.info(f"  预热中 ({num_warmup} 次迭代)...")
    for _ in range(num_warmup):
        _ = model(dummy_img, imgsz=imgsz, verbose=False, device=device, half=half)

    # 计时推理 (使用 model.predict 的内部 profiler)
    LOGGER.info(f"  端到端推理 ({num_timed} 次迭代)...")
    speeds = {"preprocess": [], "inference": [], "postprocess": [], "total": []}

    for _ in range(num_timed):
        t0 = time.perf_counter()
        results = model(dummy_img, imgsz=imgsz, verbose=False, device=device, half=half)
        t1 = time.perf_counter()
        speeds["total"].append((t1 - t0) * 1000)
        if hasattr(results[0], 'speed') and results[0].speed:
            s = results[0].speed
            speeds["preprocess"].append(s.get("preprocess", 0))
            speeds["inference"].append(s.get("inference", 0))
            speeds["postprocess"].append(s.get("postprocess", 0))

    result = {}
    for key in speeds:
        if speeds[key]:
            arr = np.array(speeds[key])
            result[f"{key}_ms"] = round(float(np.mean(arr)), 2)
            result[f"{key}_std_ms"] = round(float(np.std(arr)), 2)

    result["fps"] = round(1000.0 / result["total_ms"], 1) if "total_ms" in result else 0
    result["imgsz"] = imgsz
    result["device"] = device or str(next(model.model.parameters()).device)
    return result


def benchmark_multi_imgsz(model, imgsz_list=None, **kwargs):
    """多尺寸推理速度对比."""
    if imgsz_list is None:
        imgsz_list = [320, 480, 640, 800, 1024, 1280]
    
    results = []
    for sz in imgsz_list:
        LOGGER.info(f"\n{colorstr('bold', f'测试 imgsz={sz}:')}")
        r = benchmark_pure_inference(model, imgsz=sz, **kwargs)
        r["model_name"] = getattr(model, 'model_name', 'unknown')
        results.append(r)
    return results


# ============================================================================
# 格式化输出
# ============================================================================

def print_results_table(results: list[dict], title: str = "FPS Benchmark Results"):
    """打印格式化的 FPS 测试结果表格."""
    if not results:
        return

    print(f"\n{'=' * 85}")
    print(f"  {title}")
    print(f"{'=' * 85}")

    # 表头
    header = f"{'Model':<30} {'Size':>6} {'Latency(ms)':>12} {'±Std(ms)':>10} {'FPS':>8} {'Batch':>6} {'Device':<10}"
    print(header)
    print("-" * 85)

    for r in results:
        name = r.get("model_name", "unknown")
        imgsz = r.get("imgsz", "-")
        lat = r.get("avg_latency_ms", "-")
        std = r.get("std_latency_ms", "-")
        fps = r.get("fps", "-")
        bs = r.get("batch_size", 1)
        dev = r.get("device", "-")

        lat_str = f"{lat:.2f}" if isinstance(lat, (int, float)) else str(lat)
        std_str = f"{std:.2f}" if isinstance(std, (int, float)) else str(std)
        fps_str = f"{fps:.1f}" if isinstance(fps, (int, float)) else str(fps)

        print(f"{name:<30} {imgsz:>6} {lat_str:>12} {std_str:>10} {fps_str:>8} {bs:>6} {dev:<10}")

    print("=" * 85)

    # 实时性评估
    for r in results:
        fps = r.get("fps", 0)
        if isinstance(fps, (int, float)) and fps > 0:
            if fps >= 30:
                level = "🟢 实时 (≥30 FPS)"
            elif fps >= 15:
                level = "🟡 准实时 (15-30 FPS)"
            elif fps >= 5:
                level = "🟠 低延迟 (5-15 FPS)"
            else:
                level = "🔴 离线 (<5 FPS)"
            name = r.get("model_name", "")
            print(f"  [{name}] 实时性评估: {level}")


def print_end_to_end_table(results: list[dict], title: str = "End-to-End Inference Benchmark"):
    """打印端到端测试结果表格."""
    if not results:
        return

    print(f"\n{'=' * 100}")
    print(f"  {title}")
    print(f"{'=' * 100}")

    header = (f"{'Model':<30} {'Size':>6} {'Pre(ms)':>8} {'Infer(ms)':>10} "
              f"{'Post(ms)':>9} {'Total(ms)':>10} {'FPS':>8} {'Device'}")
    print(header)
    print("-" * 100)

    for r in results:
        name = r.get("model_name", "unknown")
        imgsz = r.get("imgsz", "-")
        pre = r.get("preprocess_ms", 0)
        inf = r.get("inference_ms", 0)
        post = r.get("postprocess_ms", 0)
        total = r.get("total_ms", 0)
        fps = r.get("fps", 0)
        dev = r.get("device", "-")

        print(f"{name:<30} {imgsz:>6} {pre:>8.2f} {inf:>10.2f} {post:>9.2f} "
              f"{total:>10.2f} {fps:>8.1f} {str(dev):<15}")

    print("=" * 100)


# ============================================================================
# GPU 内存监控
# ============================================================================

def get_gpu_memory_usage():
    """获取当前 GPU 显存使用情况."""
    if not torch.cuda.is_available():
        return {}
    mem = {}
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3
        reserved = torch.cuda.memory_reserved(i) / 1024**3
        total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        mem[f"GPU_{i}"] = {
            "allocated_GB": round(allocated, 2),
            "reserved_GB": round(reserved, 2),
            "total_GB": round(total, 2),
            "utilization_pct": round(allocated / total * 100, 1),
        }
    return mem


def print_gpu_memory(model, tag: str = ""):
    """打印 GPU 显存使用信息."""
    mem_info = get_gpu_memory_usage()
    if not mem_info:
        return

    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"\n  GPU 显存占用 ({tag}):")
    for gpu, info in mem_info.items():
        print(f"    [{gpu}] 模型参数: {params_m:.1f}M  |  "
              f"已分配: {info['allocated_GB']:.2f} GB  |  "
              f"利用率: {info['utilization_pct']:.1f}%  |  "
              f"总显存: {info['total_GB']:.2f} GB")


# ============================================================================
# 模型加载与对比测试
# ============================================================================

def load_model(model_path: str, device: str = "") -> YOLO:
    """加载 YOLO 模型.

    Args:
        model_path: 模型配置文件(.yaml)或权重文件(.pt)路径.
        device: 推理设备.

    Returns:
        YOLO: 加载后的模型实例.
    """
    model = YOLO(model_path, verbose=False)
    if device:
        model.to(device)
    return model


def run_comparison_benchmark(
    models: list[str],
    imgsz_list: list[int] = None,
    device: str = "",
    half: bool = False,
    end_to_end: bool = True,
):
    """运行多模型 FPS 对比测试.

    Args:
        models: 模型路径列表.
        imgsz_list: 测试尺寸列表, 默认 [320, 480, 640, 800].
        device: 推理设备.
        half: 是否使用 FP16.
        end_to_end: 是否执行端到端测试.
    """
    if imgsz_list is None:
        imgsz_list = [320, 480, 640, 800]

    # --- 系统信息 ---
    print(f"\n{'#' * 85}")
    print(f"  YOLO26 实时性推理测试 - FPS Benchmark")
    print(f"{'#' * 85}")
    print(f"  设备: {device or select_device('').type.upper()}")
    print(f"  精度: {'FP16' if half else 'FP32'}")
    print(f"  测试尺寸: {imgsz_list}")
    print(f"  PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  CUDA: {torch.version.cuda}  |  GPU: {torch.cuda.get_device_name(0)}")
        mem = get_gpu_memory_usage()
        for gpu, info in mem.items():
            print(f"  [{gpu}] 总显存: {info['total_GB']:.2f} GB")

    pure_results = []
    e2e_results = []

    for model_path in models:
        name = Path(model_path).stem
        print(f"\n{'─' * 85}")
        print(f"  📦 加载模型: {colorstr('bold', name)}")
        print(f"{'─' * 85}")

        model = load_model(model_path, device)
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        gflops = getattr(model.model, 'gflops', 0)
        if hasattr(model.model, 'model'):
            try:
                from ultralytics.utils.torch_utils import model_info_for_loggers
                info = model_info_for_loggers(model.model, imgsz=imgsz_list[0])
                gflops = info.get('gflops', gflops)
            except Exception:
                pass
        print(f"  参数量: {params_m:.2f}M  |  GFLOPs: {gflops}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print_gpu_memory(model, tag="加载后")

        # 纯推理测试 (多尺寸)
        for sz in imgsz_list:
            try:
                r = benchmark_pure_inference(model, imgsz=sz, num_warmup=30, num_timed=100,
                                            device=device, half=half)
                r["model_name"] = name
                r["params_M"] = round(params_m, 2)
                pure_results.append(r)
            except Exception as e:
                LOGGER.warning(f"  模型 {name} @ imgsz={sz} 测试失败: {e}")

        # 端到端测试 (固定尺寸)
        if end_to_end:
            for sz in [640]:
                try:
                    r = benchmark_end_to_end(model, imgsz=sz, num_warmup=15, num_timed=50,
                                            device=device, half=half)
                    r["model_name"] = name
                    e2e_results.append(r)
                except Exception as e:
                    LOGGER.warning(f"  端到端测试失败 ({name}): {e}")

        # 清理
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 打印结果
    if pure_results:
        print_results_table(pure_results, title="纯模型推理速度 (Forward Pass Only)")
    if e2e_results:
        print_end_to_end_table(e2e_results, title="端到端推理速度 (含前后处理+NMS)")

    # 总结
    print(f"\n{'#' * 85}")
    print(f"  测试完成! 使用建议:")
    print(f"    - ≥30 FPS: 适合实时视频流处理")
    print(f"    - 15-30 FPS: 适合准实时监控场景")
    print(f"    - 5-15 FPS: 适合批量离线处理")
    print(f"    - <5 FPS: 建议降低输入尺寸或使用更轻量模型")
    print(f"{'#' * 85}\n")

    return pure_results, e2e_results


# ============================================================================
# TensorRT / ONNX 导出后 FPS 测试
# ============================================================================

def benchmark_exported(model_path: str, imgsz: int = 640, formats: list[str] = None):
    """导出模型到 ONNX/TensorRT 并测试 FPS.

    Args:
        model_path: 原始模型路径 (.pt 或 .yaml).
        imgsz: 输入尺寸.
        formats: 导出格式列表, 如 ['onnx', 'engine'].
    """
    if formats is None:
        formats = ['onnx']
        if torch.cuda.is_available():
            formats.append('engine')

    print(f"\n{'─' * 85}")
    print(f"  📦 导出并测试: {colorstr('bold', model_path)}")
    print(f"{'─' * 85}")

    model = YOLO(model_path, verbose=False)

    for fmt in formats:
        try:
            export_path = model.export(format=fmt, imgsz=imgsz, half=True, verbose=False)
            exported_model = YOLO(export_path, verbose=False)

            r = benchmark_pure_inference(exported_model, imgsz=imgsz, num_warmup=30, num_timed=100)
            r["model_name"] = f"{Path(model_path).stem}_{fmt}"
            print(f"  [{fmt.upper()}] FPS: {r['fps']:.1f}  |  延迟: {r['avg_latency_ms']:.2f}ms")

            del exported_model
            gc.collect()
        except Exception as e:
            LOGGER.warning(f"  {fmt} 导出/测试失败: {e}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================================
# 主入口
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO26 轻量级 FPS 推理测试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python benchmark_fps.py --model yolo26n.yaml               # 单个模型测试
  python benchmark_fps.py --model yolo26.yaml second-model.yaml --imgsz 320 640 1280
  python benchmark_fps.py --model model.pt --half                             # FP16 测试
  python benchmark_fps.py --model model.pt --export                           # 导出 ONNX/TensorRT 并测试
  python benchmark_fps.py --model model.pt --device cpu                       # CPU 推理测试
        """,
    )
    parser.add_argument(
        "--model", "-m", nargs="+", type=str,
        required=True,
        help="模型路径 (.yaml 或 .pt)",
    )
    parser.add_argument(
        "--imgsz", "-s", nargs="+", type=int,
        default=[320, 480, 640, 800],
        help="测试输入尺寸列表",
    )
    parser.add_argument(
        "--device", "-d", type=str, default="",
        help="推理设备 (cuda:0, cpu, 等; 默认自动选择)",
    )
    parser.add_argument(
        "--half", action="store_true",
        help="使用 FP16 半精度推理 (仅 GPU)",
    )
    parser.add_argument(
        "--end-to-end", action="store_true", default=True,
        help="执行端到端推理测试 (含前后处理)",
    )
    parser.add_argument(
        "--export", action="store_true",
        help="导出到 ONNX/TensorRT 并测试 FPS",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # 运行对比测试
    run_comparison_benchmark(
        models=args.model,
        imgsz_list=args.imgsz,
        device=args.device,
        half=args.half,
        end_to_end=args.end_to_end,
    )

    # 导出测试 (仅对第一个模型)
    if args.export and args.model:
        benchmark_exported(args.model[0], imgsz=args.imgsz[0] if args.imgsz else 640)
