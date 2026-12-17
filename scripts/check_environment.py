#!/usr/bin/env python3
"""Check CUDA execution and available storage before running benchmarks."""

import argparse
import json
import platform
import shutil
from pathlib import Path

import torch


def check_gpu(index: int) -> dict:
    item = {"index": index}
    try:
        device = torch.device("cuda", index)
        value = torch.ones((256, 256), device=device)
        product = value @ value
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        item.update(
            name=torch.cuda.get_device_name(device),
            free_bytes=free,
            total_bytes=total,
            matmul_passed=bool(torch.all(product == 256).item()),
        )
    except (RuntimeError, AssertionError) as error:
        item.update(error=str(error), matmul_passed=False)
    return item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--output", type=Path, default=Path("results/verification/environment.json"))
    args = parser.parse_args()
    if any(i < 0 for i in args.gpus):
        parser.error("GPU indices must be non-negative")
    devices = [check_gpu(i) for i in args.gpus]
    status = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count(),
        "gpus": devices,
        "storage": {p: shutil.disk_usage(p)._asdict() for p in (".", "/dev/shm") if Path(p).exists()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(status, indent=2)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(not all(item["matmul_passed"] for item in devices))


if __name__ == "__main__":
    raise SystemExit(main())
