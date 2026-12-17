"""Use the exact frozen CA-MPQ+ v2 weights for packed inference.

The iterator mutates one Llama instance. Finish benchmarking a row before
requesting the next row. No weight search, calibration or file writes occur.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from export_ca_mpq_v2 import ROOT, nbytes, read_json, safe_path, sha
from adaptive_quant.endpoint_quantization import ENDPOINTS, Int8EndpointBank
from adaptive_quant.gptq_bank import _pack_codes
from adaptive_quant.models import load_model


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy()).hexdigest()


def _load(directory, entry):
    path = safe_path(directory, entry["file"])
    expected = entry.get("file_sha256") or entry["sha256"]
    _require(
        path.stat().st_size == entry["serialized_bytes"] and sha(path) == expected,
        f"Checkpoint file differs from its manifest: {path}",
    )
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def _sources(dataset, directory, native):
    """Tie both native checkpoints and the three selected layouts to the prior tests."""
    audit = read_json(ROOT / "results/verification/ca_mpq_v2_comparison_audit.json")
    summary = directory.parent / "comparison.json"
    _require(
        audit["status"] == "passed" and audit["comparison_sha256"] == sha(summary),
        "The reference comparison changed",
    )
    sources = read_json(summary)["sources"]

    def verified(relative):
        path = directory / relative
        _require(sha(path) == sources[str(path.relative_to(ROOT))]["sha256"], f"Changed source: {path}")
        return read_json(path)

    frozen, tested = verified("frozen_selection.json"), verified("test_results.json")
    bank = verified("gptq_bank_manifest.json")
    ep = verified("endpoints/manifest.json")
    awq = verified("awq/frozen_awq.json")
    awq_test = verified("awq/test_results.json")
    awq_manifest = verified("awq/payload.json")
    freeze_hash = sha(directory / "frozen_selection.json")
    _require(
        all(x["dataset"] == dataset for x in (frozen, tested, awq, awq_test))
        and tested["frozen_selection_sha256"] == awq_test["experiment_freeze_sha256"] == freeze_hash
        and awq_test["frozen_awq_sha256"] == sha(directory / "awq/frozen_awq.json"),
        "Dataset or selection provenance mismatch",
    )
    _require(
        sha(native / "bank/manifest.json")
        == frozen["bank_manifest_sha256"]
        == sha(directory / "gptq_bank_manifest.json")
        and len(set(bank["names"])) == 224,
        "The native GPTQ bank differs from the frozen bank",
    )
    overlay = Int8EndpointBank(
        SimpleNamespace(
            metadata=bank,
            names=bank["names"],
            bits=bank["bit_options"],
            model_bytes=lambda cfg: bank["fixed_weight_bytes"]
            + sum(bank["matrices"][name][str(bit)]["payload_bytes"] for name, bit in cfg.items()),
        ),
        ep,
    )
    _require(
        hashlib.sha256(json.dumps(overlay.metadata, sort_keys=True).encode()).hexdigest()
        == frozen["endpoint_metadata_sha256"],
        "W8 endpoint identity mismatch",
    )
    _require(
        sha(native / "awq/manifest.json") == awq["payload_sha256"] == sha(directory / "awq/payload.json")
        and awq_manifest["total_bytes"] == awq["payload_bytes"] == awq_test["payload_bytes"],
        "AWQ native payload differs from the tested payload",
    )
    options = [
        ("GPTQ W4", frozen["uniform_validation"]["original_4"]),
        ("GPTQ W4 + E8", frozen["uniform_validation"]["endpoints8_4"]),
    ]
    for ratio in (1.0, 0.95, 0.90):
        (selected,) = (
            r for r in frozen["selections"] if r["method"] == "adaptive_ca" and r["budget_ratio"] == ratio
        )
        _require(
            sha(safe_path(ROOT, selected["selection_file"])) == selected["selection_sha256"],
            "CA-MPQ+ selection file changed",
        )
        options.append((f"CA-MPQ+ {ratio:.2f}", selected))
    for label, selection in options:
        cfg = selection["config"]
        endpoint_bits = selection["endpoints_bits"]
        _require(
            set(cfg) == set(bank["names"]) and endpoint_bits == (16 if label == "GPTQ W4" else 8),
            f"Incomplete assignment: {label}",
        )
        identity = str(endpoint_bits) + ":" + "".join(str(cfg[name]) for name in bank["names"])
        (row,) = (
            r
            for r in tested["rows"]
            if r["method"] == selection["method"] and r.get("budget_ratio") == selection.get("budget_ratio")
        )
        size = overlay.model_bytes(cfg) + (ep["saved_bytes"] if endpoint_bits == 16 else 0)
        _require(
            hashlib.sha256(identity.encode()).hexdigest() == row["config_sha256"]
            and size == row["payload_bytes"] == selection["payload_bytes"],
            f"Assignment or size differs from completed test: {label}",
        )
    return frozen, tested, bank, ep, awq_manifest, awq_test, options


def _packed(directory, entry, layer, device):
    data = _load(directory, entry)
    bits = entry["bits"]
    rows, cols = entry["shape"]
    codes, scales, zeros = (data[key] for key in ("codes", "scales", "zeros"))
    _require(
        data["bits"] == bits
        and data["shape"] == entry["shape"]
        and data["group_size"] == 128
        and scales.shape == zeros.shape == (rows, cols // 128)
        and codes.shape == (rows * cols * bits // 8,)
        and codes.dtype == zeros.dtype == torch.uint8
        and scales.dtype == torch.float32
        and sum(map(nbytes, (codes, scales, zeros))) == entry["payload_bytes"],
        f"Invalid packed matrix: {entry['file']}",
    )
    return layer(codes.to(device), scales.to(device), zeros.to(device), bits)


def _awq_to_row_major(buffers, rows, cols, device):
    """Undo AWQ interleave=4, kstride=64 and repack the same unsigned nibbles."""
    q = buffers["qweight"].to(device).reshape(rows // 4, cols // 64, 64)
    q = torch.stack([((q >> shift) & 15).to(torch.uint8) for shift in (0, 4, 8, 12)], dim=-1)
    q = q.reshape(rows // 4, cols // 64, 4, 64).transpose(1, 2).reshape(rows, cols // 32, 4, 2, 4)
    q = q.transpose(3, 4).reshape(rows, cols // 32, 4, 4, 2).transpose(2, 3).reshape(rows, cols)
    # Native AWQ pads the group count to a multiple of eight. Only the leading
    # cols/128 groups contain parameters. Its FP16 offsets are already scaled.
    s, z = (buffers[key][: cols // 128].T.contiguous().to(device) for key in ("scales", "scaled_zeros"))
    return _pack_codes(q, 4), s, z


def _install_awq(model, directory, manifest, device, layer, body_names):
    files = {f["file"]: f for f in manifest["files"]}
    records = {r["name"]: r for r in manifest["matrices"]}
    _require(set(records) == set(body_names), "AWQ matrix coverage mismatch")
    fixed = _load(directory, files["fixed_weights.pt"])
    _require(set(fixed) == {r["name"] for r in manifest["fixed_parameters"]}, "AWQ fixed tensors missing")
    for entry in manifest["fixed_parameters"]:
        name = entry["name"]
        _require(_digest(fixed[name]) == entry["sha256"], f"Invalid AWQ fixed tensor: {name}")
        model.get_parameter(name).copy_(fixed[name])
    total = sum(map(nbytes, fixed.values()))
    for i in range(32):
        block = _load(directory, files[f"block_{i:02d}.pt"])
        for name, buffers in block.items():
            record = records.pop(name)
            rows, cols = record["shape"]
            total += sum(map(nbytes, buffers.values()))
            codes, scales, offsets = _awq_to_row_major(buffers, rows, cols, device)
            # Compare the new row-major layout against the original AWQ
            # dequantized reference without retaining any dense model copy.
            q = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(rows, -1, 128)
            w = (q.float() * scales[..., None].float() + offsets[..., None].float()).half()
            _require(_digest(w) == record["dequantized_weight_sha256"], f"AWQ repack mismatch: {name}")
            del q, w
            model.set_submodule(name, layer(codes, scales, offsets, 4, awq=True))
    _require(not records and total == manifest["total_bytes"], "AWQ native payload coverage mismatch")


@torch.no_grad()
def iter_weights(dataset, device):
    """Yield (label, model) in benchmark order, using only frozen measurements."""
    from inference_kernels import PackedEmbedding, PackedLinear

    _require(dataset in ("pg19", "wikitext2"), "Unknown benchmark dataset")
    directory = ROOT / "results/ca_mpq_v2" / dataset
    native = Path("/dev/shm/ca-mpq-v2") / dataset
    frozen, tested, bank, ep, awq_manifest, awq_test, options = _sources(dataset, directory, native)
    model, _, metadata = load_model(
        dict(
            kind="hf",
            name=str(ROOT / "models/llama2-7b"),
            device=str(device),
            dtype="float16",
            attn_implementation="sdpa",
            revision=frozen["model"]["source_revision"],
            local_files_only=True,
        )
    )
    model.eval().requires_grad_(False)
    model.config.use_cache = True
    _require(metadata["source_revision"] == frozen["model"]["source_revision"], "FP16 model revision changed")
    expected = {name: entry["sha256"] for name, entry in bank["fixed_manifest"].items()}
    expected.update(
        {name + ".weight": bank["matrices"][name]["4"]["original_weight_sha256"] for name in bank["names"]}
    )
    for name, weight in model.named_parameters():
        _require(_digest(weight) == expected.pop(name), f"Invalid FP16 parameter: {name}")
    (fp16,) = (r for r in tested["rows"] if r["method"] == "FP16")
    _require(
        not expected and sum(map(nbytes, model.parameters())) == fp16["payload_bytes"],
        "FP16 source tensors incomplete",
    )

    def prepare(row, manifest_hash):
        model.benchmark_source = dict(
            dataset=dataset,
            method=row["method"],
            budget_ratio=row.get("budget_ratio"),
            payload_bytes=row["payload_bytes"],
            config_sha256=row.get("config_sha256"),
            frozen_selection_sha256=tested["frozen_selection_sha256"],
            manifest_sha256=manifest_hash,
        )
        return model.eval()

    yield "FP16", prepare(fp16, frozen["bank_manifest_sha256"])
    active = {}
    endpoints = {}
    for label, selection in options:
        for name, bit in selection["config"].items():
            if active.get(name) != bit:
                matrix = bank["matrices"][name][str(bit)]
                model.set_submodule(name, _packed(native / "bank", matrix, PackedLinear, device))
                active[name] = bit
        if selection["endpoints_bits"] == 8 and not endpoints:
            for name in ENDPOINTS:
                module_name = name.removesuffix(".weight")
                endpoints[module_name] = model.get_submodule(module_name).cpu()
                layer = PackedEmbedding if module_name == "model.embed_tokens" else PackedLinear
                model.set_submodule(
                    module_name, _packed(directory / "endpoints", ep["endpoints"][name], layer, device)
                )
        (row,) = (
            r
            for r in tested["rows"]
            if r["method"] == selection["method"] and r.get("budget_ratio") == selection.get("budget_ratio")
        )
        yield label, prepare(row, frozen["bank_manifest_sha256"])

    for name, module in endpoints.items():
        model.set_submodule(name, module.to(device))
    _install_awq(model, native / "awq", awq_manifest, device, PackedLinear, bank["names"])
    yield "AWQ W4", prepare(awq_test, sha(directory / "awq/payload.json"))
