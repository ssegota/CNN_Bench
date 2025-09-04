#!/usr/bin/env python3
"""
Video/Camera CNN benchmarking: runs three Keras application models (small/medium/large)
on each frame and reports per-model inference time statistics.

Usage:
  python cnn_benchmark_video.py --source 0                 # camera (index 0)
  python cnn_benchmark_video.py --source path/to/video.mp4 # video file
  python cnn_benchmark_video.py --max-frames 300           # limit frames
  python cnn_benchmark_video.py --display                  # show frames & per-frame timings
  python cnn_benchmark_video.py --save                     # also save summary to a file
  python cnn_benchmark_video.py --save --output results.txt
"""

import argparse
import os
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

# Keep TF/Keras consistent
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import tensorflow as tf
from tensorflow.keras import backend as K
K.set_image_data_format("channels_last")

import cv2
import numpy as np

from tensorflow.keras.applications import (
    MobileNetV3Small, ResNet50, DenseNet201
)
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess


# ------------------------ Models (all 224x224) ------------------------
MODELS = [
    {
        "name": "MobileNetV3Small",
        "build": lambda: MobileNetV3Small(weights="imagenet", input_shape=(224, 224, 3)),
        "preprocess": mobilenet_preprocess,
        "input_size": (224, 224),
        "desc": "Small CNN (224x224)"
    },
    {
        "name": "ResNet50",
        "build": lambda: ResNet50(weights="imagenet", input_shape=(224, 224, 3)),
        "preprocess": resnet_preprocess,
        "input_size": (224, 224),
        "desc": "Medium CNN (224x224)"
    },
    {
        "name": "DenseNet201",
        "build": lambda: DenseNet201(weights="imagenet", input_shape=(224, 224, 3)),
        "preprocess": densenet_preprocess,
        "input_size": (224, 224),
        "desc": "Large CNN (224x224)"
    },
]


# ------------------------ CLI ------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Benchmark multiple CNNs on video/camera frames.")
    p.add_argument("--source", required=True,
                   help="Video path or camera index (e.g., 0).")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Maximum number of frames to process (default: all).")
    p.add_argument("--display", action="store_true",
                   help="Show frames with per-frame inference times.")
    p.add_argument("--skip-warmup", action="store_true",
                   help="Skip warmup pass (by default we warm up each model once).")
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU (disables visible GPUs for TF).")
    p.add_argument("--save", action="store_true",
                   help="If set, save the summary results to a file.")
    p.add_argument("--output", type=str, default=None,
                   help="Output file path. If omitted and --save is set, "
                        "defaults to <video_basename>.txt or results_<timestamp>.txt for camera.")
    return p.parse_args()


def force_cpu_if_requested(cpu_flag: bool):
    if cpu_flag:
        tf.config.set_visible_devices([], 'GPU')
        print("[INFO] Forcing CPU: visible GPUs disabled.")


def is_camera_source(src: str) -> bool:
    try:
        int(src)
        return True
    except ValueError:
        return False


def default_output_path(source: str) -> Path:
    """Choose a sensible default output path based on the source."""
    if is_camera_source(source):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(f"results_{stamp}.txt")
    else:
        p = Path(source)
        # Same folder, same stem, .txt extension
        return p.with_suffix(".txt")


# ------------------------ Video IO ------------------------
def open_capture(src):
    # If it's an integer (camera index), open camera; otherwise treat as path
    try:
        cam_idx = int(src)
        cap = cv2.VideoCapture(cam_idx)
    except ValueError:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {src}")
    return cap


def get_total_frames(cap) -> int:
    """Return total frame count if known (>0), else 0."""
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # Some backends return a bogus huge number; sanity check
    if total < 0 or total > 10**9:
        return 0
    return total


# ------------------------ Progress UI ------------------------
_SPINNER = "|/-\\"
def render_progress(current, total, width=30):
    """Return a progress bar string."""
    if total <= 0:
        # spinner mode
        ch = _SPINNER[current % len(_SPINNER)]
        return f"[{ch}] Frames: {current}"
    else:
        ratio = min(1.0, current / total)
        filled = int(ratio * width)
        bar = "#" * filled + "-" * (width - filled)
        pct = int(ratio * 100)
        return f"[{bar}] {pct:3d}%  ({current}/{total})"


def print_progress(current, total):
    s = render_progress(current, total)
    sys.stdout.write("\r" + s)
    sys.stdout.flush()


def finish_progress():
    sys.stdout.write("\n")
    sys.stdout.flush()


# ------------------------ Frame preprocessing hooks ------------------------
def additional_preprocessing(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Hook to experiment with extra per-frame ops outside per-model preprocessing.
    Default: pass-through. Modify as needed for performance tests.
    """
    # Example (commented): downscale or blur
    # frame_bgr = cv2.GaussianBlur(frame_bgr, (3,3), 0)
    return frame_bgr


def prep_frame_for_model(frame_bgr, input_size, preprocess_fn):
    # Normalize channel count first
    if frame_bgr.ndim == 2:  # grayscale
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
    elif frame_bgr.shape[2] == 4:  # BGRA
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)

    # Convert BGR -> RGB (Keras apps expect RGB), resize, preprocess, add batch dim
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, input_size, interpolation=cv2.INTER_AREA)
    x = resized.astype("float32")
    x = preprocess_fn(x)
    x = np.expand_dims(x, axis=0)  # (1, H, W, 3)
    return x


# ------------------------ Stats ------------------------
def summarize_times(times_list):
    arr = np.array(times_list, dtype=np.float64)
    return {
        "count": int(arr.size),
        "avg_ms": float(arr.mean() * 1000.0) if arr.size else 0.0,
        "min_ms": float(arr.min() * 1000.0) if arr.size else 0.0,
        "max_ms": float(arr.max() * 1000.0) if arr.size else 0.0,
        "std_ms": float(arr.std(ddof=0) * 1000.0) if arr.size else 0.0,  # population std
    }


def put_text_lines(img, lines, org=(10, 20), line_height=20, color=(255,255,255)):
    # Draw with outline for visibility
    for i, text in enumerate(lines):
        y = org[1] + i * line_height
        # outline
        cv2.putText(img, text, (org[0]+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2, cv2.LINE_AA)
        # text
        cv2.putText(img, text, (org[0], y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


# ------------------------ Main ------------------------
def main():
    args = parse_args()
    force_cpu_if_requested(args.cpu)

    print("[INFO] TensorFlow version:", tf.__version__)
    print("[INFO] Building models...")
    built_models = []
    for spec in MODELS:
        print(f"  - {spec['name']} ({spec['desc']})")
        model = spec["build"]()
        # Optional warmup to get past lazy init and graph tracing costs
        if not args.skip_warmup:
            h, w = spec["input_size"]
            dummy = np.zeros((1, h, w, 3), dtype=np.float32)
            dummy = spec["preprocess"](dummy)
            _ = model(dummy, training=False)
        built_models.append({**spec, "model": model})

    cap = open_capture(args.source)
    total_frames = get_total_frames(cap)
    frame_limit = args.max_frames if args.max_frames is not None else None
    frame_count = 0

    # Track per-model times (seconds). This now INCLUDES preprocessing.
    per_model_times = {m["name"]: [] for m in built_models}

    # A short history for display
    recent_times = {m["name"]: deque(maxlen=10) for m in built_models}

    print("[INFO] Starting loop...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Run user hook once per frame (outside model timings)
            frame = additional_preprocessing(frame)

            frame_count += 1

            # Update progress bar
            print_progress(frame_count, total_frames if frame_limit is None else min(total_frames or frame_limit, frame_limit))

            # For each model: include preprocessing in the timing
            per_frame_info = []
            for m in built_models:
                t0 = time.perf_counter()
                x = prep_frame_for_model(frame, m["input_size"], m["preprocess"])
                _ = m["model"](x, training=False)  # forward pass
                dt = time.perf_counter() - t0

                per_model_times[m["name"]].append(dt)
                recent_times[m["name"]].append(dt)
                per_frame_info.append(f"{m['name']}: {dt*1000.0:.1f} ms")

            if args.display:
                overlay = frame.copy()
                put_text_lines(
                    overlay,
                    [f"Frame: {frame_count}"] + per_frame_info,
                    org=(10, 20),
                    line_height=22,
                    color=(255, 255, 255)
                )
                cv2.imshow("CNN Inference Benchmark (preproc included)", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or q to quit early
                    break

            # Stop if we reached user-specified max frames
            if frame_limit is not None and frame_count >= frame_limit:
                break

    finally:
        cap.release()
        if args.display:
            cv2.destroyAllWindows()
        finish_progress()

    # ---- Summary text ----
    lines = []
    lines.append("\n=== Inference Time Summary (per frame, preprocessing + forward pass) ===")
    lines.append(f"Frames processed: {frame_count}")
    for m in built_models:
        name = m["name"]
        stats = summarize_times(per_model_times[name])
        lines.append(f"- {name:13s} [{m['desc']}]")
        lines.append(f"    Count: {stats['count']}")
        lines.append(f"    Avg:   {stats['avg_ms']:.2f} ms")
        lines.append(f"    Min:   {stats['min_ms']:.2f} ms")
        lines.append(f"    Max:   {stats['max_ms']:.2f} ms")
        lines.append(f"    Std:   {stats['std_ms']:.2f} ms")

    summary_text = "\n".join(lines)

    # ---- Output handling ----
    if args.save:
        out_path = Path(args.output) if args.output else default_output_path(args.source)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(summary_text, encoding="utf-8")
            print(f"\n[INFO] Results written to: {out_path.resolve()}")
        except Exception as e:
            print(f"[WARN] Failed to save results to {out_path!s}: {e}")
            print(summary_text)
    else:
        print(summary_text)


if __name__ == "__main__":
    main()
