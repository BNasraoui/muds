"""Build a VRAM-resident calibrated Inkling-2-Mini (inkling2_loop) MoE child GGUF.

Supports:
- 3-pass peak-aware channel scoring (energy + peak_alpha * sqrt(cnt) * maxsq + weight prior)
- Per-layer expert width (leveraging inkling2_loop's native array expert_feed_forward_length)
- Per-layer down quant (Q8_0 / Q5_1 / Q5_0 / Q4_1 / Q4_0 / Q4_K / Q5_K / Q6_K)
- Optional gate_up requantization (or lossless raw-byte row slicing of teacher gate_up)
"""
import argparse
import ctypes as ct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "out/llama-inkling/gguf-py"))
import gguf  # noqa: E402

# (block_size, type_size_bytes, quant_symbol, dequant_symbol)
QUANTS = {
    "Q4_0":    (32,  18,  "quantize_row_q4_0_ref",    "dequantize_row_q4_0"),
    "Q4_1":    (32,  20,  "quantize_row_q4_1_ref",    "dequantize_row_q4_1"),
    "Q5_0":    (32,  22,  "quantize_row_q5_0_ref",    "dequantize_row_q5_0"),
    "Q5_1":    (32,  24,  "quantize_row_q5_1_ref",    "dequantize_row_q5_1"),
    "Q8_0":    (32,  34,  "quantize_row_q8_0_ref",    "dequantize_row_q8_0"),
    "Q2_K":    (256, 84,  "quantize_row_q2_K_ref",    "dequantize_row_q2_K"),
    "Q3_K":    (256, 110, "quantize_row_q3_K_ref",    "dequantize_row_q3_K"),
    "Q4_K":    (256, 144, "quantize_row_q4_K_ref",    "dequantize_row_q4_K"),
    "Q5_K":    (256, 176, "quantize_row_q5_K_ref",    "dequantize_row_q5_K"),
    "Q6_K":    (256, 210, "quantize_row_q6_K_ref",    "dequantize_row_q6_K"),
    "IQ2_XXS": (256, 66,  None,                       "dequantize_row_iq2_xxs"),
    "IQ2_XS":  (256, 74,  None,                       "dequantize_row_iq2_xs"),
    "IQ2_S":   (256, 82,  None,                       "dequantize_row_iq2_s"),
    "IQ3_XXS": (256, 98,  "quantize_row_iq3_xxs_ref", "dequantize_row_iq3_xxs"),
    "IQ3_S":   (256, 110, "quantize_row_iq3_s_ref",   "dequantize_row_iq3_s"),
    "IQ4_XS":  (256, 136, "quantize_row_iq4_xs_ref",  "dequantize_row_iq4_xs"),
    "IQ4_NL":  (32,  18,  "quantize_row_iq4_nl_ref",  "dequantize_row_iq4_nl"),
    "NVFP4":   (64,  36,  "quantize_row_nvfp4_ref",   "dequantize_row_nvfp4"),
}

TYPE_NAME_BY_ID = {int(t): t.name for t in gguf.GGMLQuantizationType}
TYPE_ID_BY_NAME = {t.name: int(t) for t in gguf.GGMLQuantizationType}


def project(lib, src, dst, symbol, n):
    fn = getattr(lib, symbol)
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64]
    fn.restype = None
    fn(src.ctypes.data, dst.ctypes.data, n)


def quantize_mat(lib, src_2d, dst, dst_type, imatrix=None):
    tid = TYPE_ID_BY_NAME[dst_type]
    nrows, ncols = src_2d.shape
    im_ptr = imatrix.ctypes.data if imatrix is not None else None
    nbytes = lib.ggml_quantize_chunk(tid, src_2d.ctypes.data, dst.ctypes.data, 0, nrows, ncols, im_ptr)
    if nbytes != dst.nbytes:
        raise RuntimeError(f"ggml_quantize_chunk({dst_type}) wrote {nbytes} != {dst.nbytes}")


def parse_layer_spec(spec: str, n_layers: int, cast=str):
    """Parse uniform value or comma-separated range specs like '0-5:Q8_0,6-17:Q5_1,18-23:Q8_0'."""
    if ":" not in spec:
        return [cast(spec)] * n_layers
    out = [None] * n_layers
    for part in spec.split(","):
        rng, val = part.split(":")
        val = cast(val)
        if "-" in rng:
            lo, hi = map(int, rng.split("-"))
            for i in range(lo, hi + 1):
                out[i] = val
        else:
            out[int(rng)] = val
    if any(v is None for v in out):
        raise ValueError(f"Incomplete layer spec {spec!r}: {out}")
    return out


def slice_expert_range(
    lib,
    gate_up,
    down,
    gu_src_type,
    dn_src_type,
    energy_l,
    maxsq_l,
    peak_alpha,
    average,
    n_embd,
    n_ff,
    width,
    gu_dst_type,
    dn_dst_type,
    e_lo,
    e_hi,
    cov_tri_l=None,
    cov_cnt_l=None,
    ridge=0.02,
    iu=None,
    gu_imat_l=None,
    use_imatrix=False,
):
    _, _, _, gu_deq = QUANTS[gu_src_type]
    _, _, _, dn_deq = QUANTS[dn_src_type]
    dn_qk, dn_bs, dn_qsym, _ = QUANTS[dn_dst_type]
    dn_row_bytes = (width // dn_qk) * dn_bs

    requant_gu = gu_dst_type is not None and gu_dst_type != gu_src_type
    if requant_gu:
        gu_qk, gu_bs, gu_qsym, _ = QUANTS[gu_dst_type]
        gu_row_bytes = (n_embd // gu_qk) * gu_bs
    else:
        gu_row_bytes = gate_up.shape[-1]

    keep = np.empty((e_hi - e_lo, width), dtype=np.uint16)
    gu_out = np.empty((e_hi - e_lo, 2 * width, gu_row_bytes), dtype=np.uint8)
    dn_out = np.empty((e_hi - e_lo, n_embd, dn_row_bytes), dtype=np.uint8)

    gu_f32 = np.empty((2 * n_ff, n_embd), dtype=np.float32)
    dn_f32 = np.empty((n_embd, n_ff), dtype=np.float32)
    cov_mat = np.empty((n_ff, n_ff), dtype=np.float32) if cov_tri_l is not None else None
    stats = [0.0, 0.0, 0.0, 0]  # err_before, err_after, max_ratio, n_applied

    for idx, i in enumerate(range(e_lo, e_hi)):
        project(lib, gate_up[i], gu_f32, gu_deq, gu_f32.size)
        g_norm2 = np.einsum("ij,ij->i", gu_f32[:n_ff], gu_f32[:n_ff])
        u_norm2 = np.einsum("ij,ij->i", gu_f32[n_ff:], gu_f32[n_ff:])
        prior = (g_norm2.astype(np.float64) * u_norm2.astype(np.float64))
        p_mean = prior.mean()
        if p_mean > 0.0:
            prior *= 4.0 * average / p_mean

        project(lib, down[i], dn_f32, dn_deq, dn_f32.size)
        d_norm2 = np.einsum("ij,ij->j", dn_f32, dn_f32).astype(np.float64)

        act = energy_l[i, 1:].astype(np.float64) + prior
        if peak_alpha > 0.0 and maxsq_l is not None:
            cnt = max(float(energy_l[i, 0]), 1.0)
            act = act + peak_alpha * np.sqrt(cnt) * maxsq_l[i].astype(np.float64)

        score = act * d_norm2
        k = np.sort(np.argsort(-score, kind="stable")[:width])
        keep[idx] = k

        if requant_gu:
            sel = np.ascontiguousarray(np.concatenate([gu_f32[k], gu_f32[n_ff + k]], axis=0))
            im_gu = gu_imat_l[i] if (use_imatrix and gu_imat_l is not None) else None
            quantize_mat(lib, sel, gu_out[idx], gu_dst_type, im_gu)
        else:
            gu_out[idx, :width] = gate_up[i, k]
            gu_out[idx, width:] = gate_up[i, n_ff + k]

        if cov_tri_l is not None and width < n_ff and float(cov_cnt_l[i]) >= 32.0:
            tri = cov_tri_l[i]
            cov_mat[iu] = tri
            cov_mat[(iu[1], iu[0])] = tri
            mask = np.ones(n_ff, dtype=bool)
            mask[k] = False
            d = np.flatnonzero(mask)
            c_kk = cov_mat[np.ix_(k, k)]
            c_kd = cov_mat[np.ix_(k, d)]
            diag_mean = float(np.mean(np.diag(c_kk)))
            if diag_mean > 0.0:
                cnt_c = float(cov_cnt_l[i])
                lam = np.float32(ridge * diag_mean * (1.0 + float(width) / cnt_c))
                c_reg = c_kk.copy()
                c_reg[np.diag_indices(width)] += lam
                cf = cho_factor(c_reg, lower=True, overwrite_a=True, check_finite=False)
                P = cho_solve(cf, c_kd, check_finite=False)  # [width, n_ff - width] float32
                w_k = dn_f32[:, k]
                delta = dn_f32[:, d] @ P.T
                ratio = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w_k)), 1e-12))
                eb = float(np.sum(cov_mat[d, d], dtype=np.float64))
                ea = eb - 2.0 * float(np.sum(c_kd * P, dtype=np.float64)) + float(np.sum((c_kk @ P) * P, dtype=np.float64))
                stats[0] += eb
                stats[1] += max(ea, 0.0)
                if ratio > stats[2]:
                    stats[2] = ratio
                stats[3] += 1
                dn_sel = np.ascontiguousarray(w_k + delta)
            else:
                dn_sel = np.ascontiguousarray(dn_f32[:, k])
        else:
            dn_sel = np.ascontiguousarray(dn_f32[:, k])

        im_dn = None
        if use_imatrix:
            cnt_e = max(float(energy_l[i, 0]), 1.0)
            im_raw = (energy_l[i, 1 + k].astype(np.float32) / cnt_e)
            im_mean = float(im_raw.mean())
            im_dn = np.ascontiguousarray(im_raw + np.float32(0.05 * max(im_mean, 1e-4) + 1e-5), dtype=np.float32)
        quantize_mat(lib, dn_sel, dn_out[idx], dn_dst_type, im_dn)

    return keep, gu_out, dn_out, stats


def build(
    parent_path: Path,
    cal_dir: Path | None,
    dest_dir: Path,
    width_spec: str,
    down_quant_spec: str,
    gu_quant_spec: str | None,
    peak_alpha: float,
    lib_path: Path,
    loop_count: int | None,
    output_quant: str | None = None,
    attn_quant_spec: str | None = None,
    copy_moe: bool = False,
    pass_balance: bool = False,
    cov_dir: Path | None = None,
    ridge: float = 0.02,
    use_imatrix: bool = False,
):
    n_phys = 24
    n_exp = 128
    widths = parse_layer_spec(width_spec, n_phys, int) if not copy_moe else None
    dn_quants = parse_layer_spec(down_quant_spec, n_phys, str) if not copy_moe else None
    gu_quants = parse_layer_spec(gu_quant_spec, n_phys, str) if (gu_quant_spec and not copy_moe) else [None] * n_phys
    attn_quants = parse_layer_spec(attn_quant_spec, n_phys, str) if attn_quant_spec else [None] * n_phys
    attn_suffixes = (".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".attn_gate.weight", ".attn_rel.weight")

    reader = gguf.GGUFReader(str(parent_path))
    n_embd = int(reader.fields["inkling2_loop.embedding_length"].contents())
    raw_ff = reader.fields["inkling2_loop.expert_feed_forward_length"].contents()
    n_ff = int(raw_ff[0] if isinstance(raw_ff, list) else raw_ff)

    if not copy_moe:
        for l in range(n_phys):
            qk = QUANTS[dn_quants[l]][0]
            if widths[l] % qk != 0 or widths[l] <= 0 or widths[l] > n_ff:
                raise ValueError(f"Layer {l}: width {widths[l]} invalid for {dn_quants[l]} (qk={qk}, n_ff={n_ff})")
        energy = np.fromfile(cal_dir / "energy.f32", "<f4").reshape(n_phys, n_exp, n_ff + 1)
        if pass_balance and (cal_dir / "pass_energy.f32").exists():
            pe = np.fromfile(cal_dir / "pass_energy.f32", "<f4").reshape(3, 12, n_exp, n_ff)
            energy = energy.copy()
            for idx_c in range(12):
                l_c = 6 + idx_c
                p = pe[:, idx_c]
                # Balance Pass 0/1/2 scales while preserving total layer energy scale
                p_means = p.mean(axis=(1, 2), keepdims=True)
                p_bal = (p / np.maximum(p_means, 1e-12)).sum(axis=0)
                orig_mean = float(energy[l_c, :, 1:].mean())
                bal_mean = float(p_bal.mean())
                if bal_mean > 0.0 and orig_mean > 0.0:
                    energy[l_c, :, 1:] = (p_bal * (orig_mean / bal_mean)).astype(np.float32)
        maxsq = np.fromfile(cal_dir / "maxsq.f32", "<f4").reshape(n_phys, n_exp, n_ff) if peak_alpha > 0.0 else None
    else:
        energy = None
        maxsq = None

    lib = ct.CDLL(str(lib_path))
    lib.ggml_quantize_init.argtypes = [ct.c_int]
    lib.ggml_quantize_init.restype = None
    lib.ggml_quantize_chunk.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
    lib.ggml_quantize_chunk.restype = ct.c_size_t
    # Pre-initialize quantizer tables on main thread before ThreadPoolExecutor
    init_types = set()
    if not copy_moe:
        init_types.update(dn_quants)
        init_types.update(q for q in gu_quants if q)
    if output_quant:
        init_types.add(output_quant)
    init_types.update(q for q in attn_quants if q)
    for qn in init_types:
        lib.ggml_quantize_init(TYPE_ID_BY_NAME[qn])

    gu_imat_all = None
    if not copy_moe and use_imatrix and (cal_dir / "gu_exp_imat.f32").exists():
        gu_exp = np.fromfile(cal_dir / "gu_exp_imat.f32", "<f4").reshape(n_phys, n_exp, n_embd)
        gu_lay = np.fromfile(cal_dir / "gu_layer_imat.f32", "<f4").reshape(n_phys, n_embd)
        gu_cnt = np.fromfile(cal_dir / "gu_cnt.f32", "<f4").reshape(n_phys, n_exp)
        gu_lcnt = np.fromfile(cal_dir / "gu_lcnt.f32", "<f4").reshape(n_phys)
        gu_imat_all = np.empty((n_phys, n_exp, n_embd), dtype=np.float32)
        for l in range(n_phys):
            lay_mean = gu_lay[l] / max(float(gu_lcnt[l]), 1.0)
            for e in range(n_exp):
                c = float(gu_cnt[l, e])
                if c >= 1.0:
                    gu_imat_all[l, e] = gu_exp[l, e] / c + 0.10 * lay_mean + 1e-5
                else:
                    gu_imat_all[l, e] = lay_mean + 1e-5
        print(f"Loaded per-expert gate_up imatrix from {cal_dir}", flush=True)
    tensors = {t.name: t for t in reader.tensors}
    moe_names = [(f"blk.{l}.ffn_gate_up_exps.weight", f"blk.{l}.ffn_down_exps.weight") for l in range(n_phys)]
    moe_set = set() if copy_moe else {n for pair in moe_names for n in pair}
    other = [t for t in reader.tensors if t.name not in moe_set]

    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest_dir / "child.gguf.partial"
    writer = gguf.GGUFWriter(tmp, "inkling2_loop")

    uniform_w = (not copy_moe) and len(set(widths)) == 1
    for k, v in reader.fields.items():
        if k.startswith(("GGUF.", "quantize.")) or k in (
            "general.architecture",
            "general.size_label",
            "general.file_type",
            "general.quantized_by",
        ):
            continue
        if k == "general.name":
            tag = f"attn={attn_quant_spec}" if copy_moe else f"w={width_spec} dn={down_quant_spec}"
            writer.add_string(k, f"Micro Inkling-2-Mini child {tag}")
            continue
        if k == "inkling2_loop.expert_feed_forward_length" and not copy_moe:
            if uniform_w:
                writer.add_uint32(k, widths[0])
            else:
                writer.add_key_value(k, [int(w) for w in widths], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
            continue
        if k == "inkling2_loop.loop_count" and loop_count is not None:
            writer.add_uint32(k, loop_count)
            continue
        writer.add_key_value(k, v.contents(), *v.types)

    q_enum = gguf.GGMLQuantizationType
    requant_bufs: dict[str, np.ndarray] = {}

    def target_quant_for(t_name: str) -> str | None:
        if t_name == "output.weight" and output_quant is not None:
            return output_quant
        if t_name.startswith("blk.") and t_name.endswith(attn_suffixes):
            lid = int(t_name.split(".")[1])
            return attn_quants[lid]
        return None

    for t in other:
        dst_q = target_quant_for(t.name)
        src_tn = TYPE_NAME_BY_ID.get(int(t.tensor_type))
        if dst_q is not None and src_tn in QUANTS and dst_q != src_tn:
            oqk, obs, oqsym, _ = QUANTS[dst_q]
            _, _, _, odeq = QUANTS[src_tn]
            n_rows = int(t.shape[1])
            n_cols = int(t.shape[0])
            if n_cols % oqk != 0:
                raise ValueError(f"Tensor {t.name} n_cols={n_cols} not divisible by {oqk} for {dst_q}")
            o_rb = (n_cols // oqk) * obs
            writer.add_tensor_info(t.name, (n_rows, o_rb), np.dtype("uint8"), n_rows * o_rb, getattr(q_enum, dst_q))
            f32_tmp = np.empty((n_rows, n_cols), dtype=np.float32)
            project(lib, t.data, f32_tmp, odeq, f32_tmp.size)
            buf = np.empty((n_rows, o_rb), dtype=np.uint8)
            project(lib, f32_tmp, buf, oqsym, f32_tmp.size)
            del f32_tmp
            requant_bufs[t.name] = buf
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    gu_src_types = []
    dn_src_types = []
    if not copy_moe:
        for l, (gu_name, dn_name) in enumerate(moe_names):
            gu_t = tensors[gu_name]
            dn_t = tensors[dn_name]
            gu_st = TYPE_NAME_BY_ID[int(gu_t.tensor_type)]
            dn_st = TYPE_NAME_BY_ID[int(dn_t.tensor_type)]
            gu_src_types.append(gu_st)
            dn_src_types.append(dn_st)

            gu_dt = gu_quants[l] or gu_st
            gu_qk, gu_bs, _, _ = QUANTS[gu_dt]
            gu_rb = (n_embd // gu_qk) * gu_bs
            writer.add_tensor_info(gu_name, (n_exp, 2 * widths[l], gu_rb), np.dtype("uint8"), n_exp * 2 * widths[l] * gu_rb, getattr(q_enum, gu_dt))

            dn_dt = dn_quants[l]
            dn_qk, dn_bs, _, _ = QUANTS[dn_dt]
            dn_rb = (widths[l] // dn_qk) * dn_bs
            writer.add_tensor_info(dn_name, (n_exp, n_embd, dn_rb), np.dtype("uint8"), n_exp * n_embd * dn_rb, getattr(q_enum, dn_dt))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in other:
        if t.name in requant_bufs:
            writer.write_tensor_data(requant_bufs.pop(t.name))
        else:
            writer.write_tensor_data(t.data)

    if not copy_moe:
        chunks = [(0, 32), (32, 64), (64, 96), (96, 128)]
        iu = np.triu_indices(n_ff) if cov_dir is not None else None
        n_tri = n_ff * (n_ff + 1) // 2
        with ThreadPoolExecutor(max_workers=4) as pool:
            for l, (gu_name, dn_name) in enumerate(moe_names):
                gu_data = tensors[gu_name].data.reshape(n_exp, 2 * n_ff, -1)
                dn_data = tensors[dn_name].data.reshape(n_exp, n_embd, -1)
                e_l = energy[l]
                m_l = maxsq[l] if maxsq is not None else None
                avg = float(e_l[:, 1:].sum()) / (float(n_ff) * max(1.0, float(e_l[:, 0].sum())))
                cov_tri_l = None
                cov_cnt_l = None
                if cov_dir is not None:
                    cp = cov_dir / f"cov_L{l:02d}.f32"
                    np_cnt = cov_dir / f"cnt_L{l:02d}.f32"
                    if cp.exists() and np_cnt.exists():
                        cov_tri_l = np.fromfile(cp, "<f4").reshape(n_exp, n_tri)
                        cov_cnt_l = np.fromfile(np_cnt, "<f4").reshape(n_exp)
                futs = [
                    pool.submit(
                        slice_expert_range,
                        lib,
                        gu_data,
                        dn_data,
                        gu_src_types[l],
                        dn_src_types[l],
                        e_l,
                        m_l,
                        peak_alpha,
                        avg,
                        n_embd,
                        n_ff,
                        widths[l],
                        gu_quants[l],
                        dn_quants[l],
                        lo,
                        hi,
                        cov_tri_l,
                        cov_cnt_l,
                        ridge,
                        iu,
                        gu_imat_all[l] if gu_imat_all is not None else None,
                        use_imatrix,
                    )
                    for lo, hi in chunks
                ]
                keeps, gus, dns, st_list = zip(*(f.result() for f in futs))
                gu_out = np.concatenate(gus, axis=0)
                dn_out = np.concatenate(dns, axis=0)
                writer.write_tensor_data(gu_out)
                writer.write_tensor_data(dn_out)
                del cov_tri_l, cov_cnt_l
                eb = sum(s[0] for s in st_list)
                ea = sum(s[1] for s in st_list)
                mr = max(s[2] for s in st_list)
                na = sum(s[3] for s in st_list)
                if na > 0 or (l + 1) % 6 == 0 or l == 0:
                    cov_msg = f" | LS({na}/128): drop_var_red={100.0*(1.0 - ea/max(eb,1e-12)):.1f}% max_dw/w={mr:.2f}" if na > 0 else ""
                    print(
                        f"Sliced L{l:02d}/24 w={widths[l]} gu={gu_src_types[l]}->{gu_quants[l] or gu_src_types[l]} dn={dn_src_types[l]}->{dn_quants[l]}{cov_msg}",
                        flush=True,
                    )

    writer.close()
    final = dest_dir / "child.gguf"
    tmp.rename(final)
    print(f"Wrote {final} ({final.stat().st_size / (1024**3):.2f} GiB)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("calibration", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--width", default="512")
    p.add_argument("--down-quant", default="0-5:Q8_0,6-17:Q5_1,18-23:Q8_0")
    p.add_argument("--gate-up-quant", default=None)
    p.add_argument("--peak-alpha", type=float, default=1.0)
    p.add_argument("--lib", type=Path, default=ROOT / "out/llama-inkling-build/bin/libggml-base.so")
    p.add_argument("--loop-count", type=int, default=None)
    p.add_argument("--output-quant", default=None)
    p.add_argument("--attn-quant", default=None)
    p.add_argument("--copy-moe", action="store_true")
    p.add_argument("--pass-balance", action="store_true")
    p.add_argument("--cov-dir", type=Path, default=None)
    p.add_argument("--ridge", type=float, default=0.02)
    p.add_argument("--imatrix", action="store_true")
    a = p.parse_args()
    build(a.parent, a.calibration, a.output, a.width, a.down_quant, a.gate_up_quant, a.peak_alpha, a.lib, a.loop_count, a.output_quant, a.attn_quant, a.copy_moe, a.pass_balance, a.cov_dir, a.ridge, a.imatrix)
