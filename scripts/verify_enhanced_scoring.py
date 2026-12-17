#!/usr/bin/env python3
"""Verify the v2 full-vocabulary CA calculation on both physical GPUs."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from adaptive_quant.enhanced_search import ca_pair_scores


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261215)
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Both original CUDA devices must be visible")
    base = torch.randn(96, 32000).half()
    downs = [(base.float() + scale * torch.randn_like(base.float())).half() for scale in (0.02, 0.2, 2.0)]
    ups = [(base.float() + scale * torch.randn_like(base.float())).half() for scale in (0.01, 0.1, 1.0)]
    labels = torch.randint(0, 32000, (96,))
    reference = np.array(
        [
            [float(F.cross_entropy(a.double() + b.double() - base.double(), labels)) for b in ups]
            for a in downs
        ]
    )
    checks = []
    for device in (0, 1):
        started = time.perf_counter()
        result = ca_pair_scores(
            base.to(device), [v.to(device) for v in downs], [v.to(device) for v in ups], labels.to(device)
        )
        error = float(np.max(np.abs(result - reference)))
        if error >= 1e-10:
            raise ValueError(f"GPU{device} differs from independent CPU cross entropy: {error}")
        checks.append(
            {
                "device": device,
                "gpu": torch.cuda.get_device_name(device),
                "maximum_absolute_nll_difference": error,
                "seconds": time.perf_counter() - started,
                "pairs": 9,
                "tokens": 96,
                "vocabulary": 32000,
                "status": "passed",
            }
        )
    audit_result = {
        "status": "passed",
        "source_sha256": hashlib.sha256(
            (ROOT / "adaptive_quant/enhanced_search.py").read_bytes()
        ).hexdigest(),
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference": "Independent CPU cross entropy of composed logits, FP64; native input logits FP16",
        "scope": "Numerical synthetic fixture, not a language-model quality experiment",
        "devices": checks,
    }
    (ROOT / "results/verification/ca_mpq_v2_gpu_scoring.json").write_text(
        json.dumps(audit_result, indent=2) + "\n"
    )
    print(json.dumps(audit_result))


if __name__ == "__main__":
    main()
