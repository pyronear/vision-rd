"""Benchmark ONNX detectors on CPU: median latency and peak RAM (one JSON line each).

Each model runs in a fresh process so peak RSS is per model. Meant to be run on
the deployment target (Raspberry Pi) as well as on a workstation, e.g.:

    python scripts/bench_onnx_cpu.py --threads 4 model_a.onnx model_b.onnx

Only needs ``numpy`` and ``onnxruntime``. On a workstation, pin to a few cores
(``taskset -c 16-19 ...``) to approximate a 4-core board. Latency is the model
forward pass only (random input; no pre/post-processing or NMS).
"""

import argparse
import json
import resource
import subprocess
import sys
import time


def _bench(path: str, threads: int, warmup: int, iters: int) -> dict:
    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else 1 for d in inp.shape]
    x = np.random.rand(*shape).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append(time.perf_counter() - t)
    return {
        "model": path.rsplit("/", 1)[-1],
        "input": shape,
        "threads": threads,
        "median_ms": round(1000 * float(np.median(ts)), 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._child:
        print(json.dumps(_bench(args.models[0], args.threads, args.warmup, args.iters)))
        return
    for m in args.models:
        cmd = [
            sys.executable,
            __file__,
            m,
            "--_child",
            "--threads",
            str(args.threads),
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
        print(
            subprocess.run(
                cmd, capture_output=True, text=True, check=True
            ).stdout.strip()
        )


if __name__ == "__main__":
    main()
