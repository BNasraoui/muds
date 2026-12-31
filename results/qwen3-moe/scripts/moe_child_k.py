"""Build a VRAM-resident calibrated MoE child with clean down quantization (Q5_1 / Q5_0 / Q6_K)."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import ctypes as ct
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import moe
import moe_tune as tune
import numpy as np
import serving

QUANTS = {
    "Q4_0": (32, 18, "quantize_row_q4_0_ref", "dequantize_row_q4_0"),
    "Q4_1": (32, 20, "quantize_row_q4_1_ref", "dequantize_row_q4_1"),
    "Q5_0": (32, 22, "quantize_row_q5_0_ref", "dequantize_row_q5_0"),
    "Q5_1": (32, 24, "quantize_row_q5_1_ref", "dequantize_row_q5_1"),
    "Q4_K": (256, 144, "quantize_row_q4_K_ref", "dequantize_row_q4_K"),
    "Q5_K": (256, 176, "quantize_row_q5_K_ref", "dequantize_row_q5_K"),
    "Q6_K": (256, 210, "quantize_row_q6_K_ref", "dequantize_row_q6_K"),
}


def project(lib, src, dst, symbol, n):
    fn = getattr(lib, symbol)
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    fn.restype = None
    fn(src.ctypes.data, dst.ctypes.data, n)


def slice_expert_range(lib, layer, gate, up, down, energy_l, maxsq_l, peak_alpha, average, width, qk, bs, qsym, e_lo, e_hi):
    row_bytes = (width // qk) * bs
    keep = np.empty((e_hi - e_lo, width), dtype=np.uint16)
    compact = np.empty((e_hi - e_lo, 2048, row_bytes), dtype=np.uint8)
    weights = np.empty((768, 2048), dtype=np.float32)
    columns = np.empty((2048, 768), dtype=np.float32)
    deq_down = "dequantize_row_q5_K" if layer < 3 else "dequantize_row_q4_K"
    for idx, i in enumerate(range(e_lo, e_hi)):
        prior = np.ones(768, dtype=np.float64)
        for w in (gate, up):
            project(lib, w[i], weights, "dequantize_row_q3_K", weights.size)
            prior *= np.einsum("ij,ij->i", weights, weights)
        prior *= 4.0 * average / prior.mean()
        project(lib, down[i], columns, deq_down, columns.size)
        act = energy_l[i, 1:].astype(np.float64) + prior
        if peak_alpha > 0.0 and maxsq_l is not None:
            cnt = max(float(energy_l[i, 0]), 1.0)
            act = act + peak_alpha * np.sqrt(cnt) * maxsq_l[i].astype(np.float64)
        score = act * np.einsum("ij,ij->j", columns, columns)
        k = np.sort(np.argsort(-score, kind="stable")[:width])
        keep[idx] = k
        sliced = np.ascontiguousarray(columns[:, k])
        project(lib, sliced, compact[idx], qsym, sliced.size)
    return keep, compact


def slice_layer(pool, lib, layer, bank, energy_l, maxsq_l, peak_alpha, width, qk, bs, qsym):
    gate, up, down = bank
    average = energy_l[:, 1:].sum() / (768.0 * max(1.0, energy_l[:, 0].sum()))
    chunks = [(0, 32), (32, 64), (64, 96), (96, 128)]
    futs = [
        pool.submit(slice_expert_range, lib, layer, gate, up, down, energy_l, maxsq_l, peak_alpha, average, width, qk, bs, qsym, lo, hi)
        for lo, hi in chunks
    ]
    keeps, compacts = zip(*(f.result() for f in futs))
    keep = np.concatenate(keeps, axis=0)
    compact = np.concatenate(compacts, axis=0)
    rows = np.arange(128)[:, None]
    return keep, (gate[rows, keep], up[rows, keep], compact)


def build(folder: Path, dest: Path, width: int, quant_name: str, peak_alpha: float = 0.0):
    import gguf

    qk, bs, qsym, _ = QUANTS[quant_name]
    if width % qk != 0 or width <= 0 or width >= 768:
        raise ValueError(f"Width {width} must be a multiple of {qk}")
    row_bytes = (width // qk) * bs

    h, rows = serving.read(folder / "calibration.jsonl")
    if h["target"] != moe.model or h["placement"] != "local" or tune.digest(moe.model) != tune.CHECKPOINT:
        raise ValueError("Expected pinned parent and local calibration")
    energy = np.fromfile(folder / "energy.f32", "<f4").reshape(48, 128, 769)
    maxsq = None
    if peak_alpha > 0.0:
        maxsq = np.fromfile(folder / "maxsq.f32", "<f4").reshape(48, 128, 768)

    lib = ct.CDLL("out/gtx-build/bin/libggml-base.so")
    reader = gguf.GGUFReader(moe.model)
    tensors = {t.name: t for t in reader.tensors}
    names = [[f"blk.{l}.ffn_{part}_exps.weight" for part in ("gate", "up", "down")] for l in range(48)]
    experts = {n for layer in names for n in layer}
    other = [t for t in reader.tensors if t.name not in experts]

    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "child.gguf.partial"
    writer = gguf.GGUFWriter(tmp, "qwen3moe")
    for k, v in reader.fields.items():
        if k.startswith(("GGUF.", "quantize.")) or k in (
            "general.architecture",
            "general.size_label",
            "general.file_type",
            "general.quantized_by",
        ):
            continue
        overrides = {
            "general.name": f"Micro experimental child {width} {quant_name}",
            "qwen3moe.expert_feed_forward_length": width,
            "qwen3moe.feed_forward_length": width * 8,
        }
        writer.add_key_value(k, overrides.get(k, v.contents()), *v.types)
    for t in other:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    q = gguf.GGMLQuantizationType
    q_down_type = getattr(q, quant_name)
    for l, (gate, up, down) in enumerate(names):
        for k in (gate, up):
            writer.add_tensor_info(k, (128, width, 880), np.dtype("uint8"), 128 * width * 880, q.Q3_K)
        writer.add_tensor_info(down, (128, 2048, row_bytes), np.dtype("uint8"), 128 * 2048 * row_bytes, q_down_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in other:
        writer.write_tensor_data(t.data)

    masks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for l, layer in enumerate(names):
            m_l = maxsq[l] if maxsq is not None else None
            keep, bank = slice_layer(pool, lib, l, [tensors[k].data for k in layer], energy[l], m_l, peak_alpha, width, qk, bs, qsym)
            masks.append(keep)
            for weight in bank:
                writer.write_tensor_data(weight)
            if (l + 1) % 8 == 0 or l == 0:
                print(f"Sliced layer {l + 1}/48 ({width} {quant_name} peak={peak_alpha})", flush=True)
    writer.close()
    np.save(dest / "keep.npy", np.stack(masks))
    final = dest / "child.gguf"
    tmp.rename(final)
    print(f"Wrote {final} ({final.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--quant", choices=sorted(QUANTS), default="Q5_1")
    p.add_argument("--peak-alpha", type=float, default=0.0)
    a = p.parse_args()
    build(a.calibration, a.output, a.width, a.quant, a.peak_alpha)
