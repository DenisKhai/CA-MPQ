#!/usr/bin/env python3
"""Run the two real Llama 2 experiments, one process per GPU.

Weights and prepared datasets must exist. No toy experiments are included.
Each worker writes progress to its output directory and exits on any error.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Search 14 matrices before full 224-matrix runs")
    parser.add_argument("--datasets", nargs="+", default=["wikitext2", "pg19"], choices=["wikitext2", "pg19"])
    args = parser.parse_args()
    suffix = "_pilot" if args.pilot else ""
    workers = []
    try:
        for dataset in args.datasets:
            name = f"llama2_7b_{dataset}{suffix}"
            out = Path("results") / name
            out.mkdir(parents=True, exist_ok=True)
            if (out / "results.json").exists():
                print(f"Already measured: {out}; skipping", flush=True)
                continue
            stream = (out / "run.log").open("a")
            command = [
                sys.executable,
                "-u",
                "-m",
                "adaptive_quant",
                "run",
                "--config",
                f"configs/{name}.json",
                "--output",
                str(out),
            ]
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            workers.append((dataset, process, stream))
            print(f"Started {dataset}: pid={process.pid}, log={out / 'run.log'}", flush=True)
        failed = []
        for dataset, process, stream in workers:
            code = process.wait()
            stream.close()
            print(f"{dataset}: exit {code}", flush=True)
            if code:
                failed.append(dataset)
        return int(bool(failed))
    except KeyboardInterrupt:
        for _, process, stream in workers:
            process.terminate()
            process.wait()
            stream.close()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
