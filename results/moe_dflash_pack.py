"""Pack RedHatAI/Qwen3-30B-A3B-Instruct-2507-speculator.dflash to compact Q4 (~199 MiB)."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np


def quant_q4(data: np.ndarray):
    """Exact group-32 signed int4 packing matching Micro flash_pack.nibbles()."""
    x = data.reshape(len(data), -1, 32)
    hi, lo = x.max(axis=2), x.min(axis=2)
    scale = np.where(hi > -lo, hi, lo) / -8.0
    q = np.clip(np.rint(x / np.where(scale != 0, scale, 1.0)[:, :, None]), -8, 7)
    scale = (q * x).sum(axis=2) / np.maximum((q * q).sum(axis=2), 1.0)
    bits = q.astype("i1").view("u1")
    # Low nibble = elements 0..15, high nibble = elements 16..31 (unsigned shift-left-4 signed trick)
    # Wait: store packed bytes [rows, cols/32, 16] with low nibble = q[0..15] & 15, high nibble = q[16..31] << 4
    # Store scale as fp16 (exact scale, not divided by 16; kernel unpacks signed 4-bit directly!)
    packed = (bits[:, :, :16] & 15) | (bits[:, :, 16:] << 4)
    return scale.astype("<f2"), packed


def convert(src_path: Path, dst_path: Path):
    with src_path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n

    def raw_tensor(name: str, expected_shape, expected_dtype="BF16"):
        e = hdr[name]
        assert tuple(e["shape"]) == tuple(expected_shape), f"{name}: {e['shape']} != {expected_shape}"
        assert e["dtype"] == expected_dtype, f"{name}: {e['dtype']} != {expected_dtype}"
        off = base + e["data_offsets"][0]
        dt = {"BF16": "<u2", "I64": "<i8", "BOOL": "u1"}[expected_dtype]
        return np.memmap(src_path, dt, "r", offset=off, shape=expected_shape)

    def write_f32_norm(dst, name: str, dim: int):
        arr = raw_tensor(name + ".weight", (dim,))
        ((arr.astype("<u4") << 16).view("<f4")).tofile(dst)

    def write_q4_matrices(dst, specs, cols: int):
        # Layout per matrix: scales[rows, cols/32] (fp16), then packed[rows, cols/32, 16] (uint8)
        total_rows = sum(r for _, r in specs)
        scales_all = np.empty((total_rows, cols // 32), dtype="<f2")
        packed_all = np.empty((total_rows, cols // 32, 16), dtype="u1")
        row_off = 0
        for name, rows in specs:
            mm = raw_tensor(name + ".weight", (rows, cols))
            for i in range(0, rows, 256):
                j = min(i + 256, rows)
                chunk = (mm[i:j].astype("<u4") << 16).view("<f4")
                s, p = quant_q4(chunk)
                scales_all[row_off + i : row_off + j] = s
                packed_all[row_off + i : row_off + j] = p
            row_off += rows
        scales_all.tofile(dst)
        packed_all.tofile(dst)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("wb") as dst:
        dst.write(b"DF30Q4C8\n")  # 9 bytes magic
        # d2t_map: int32[32000] = draft_id + d2t[draft_id]
        d2t = np.array(raw_tensor("d2t", (32000,), "I64"), dtype="<i8")
        d2t_map = (d2t + np.arange(32000, dtype="<i8")).astype("<i4")
        d2t_map.tofile(dst)
        # t2d: uint8[151936]
        t2d = np.array(raw_tensor("t2d", (151936,), "BOOL"), dtype="u1")
        t2d.tofile(dst)
        # mask_emb: float32[2048] from embed_tokens[151669]
        emb = raw_tensor("embed_tokens.weight", (151936, 2048))
        mask_f32 = (emb[151669].astype("<u4") << 16).view("<f4")
        mask_f32.tofile(dst)
        # Global norms
        write_f32_norm(dst, "hidden_norm", 2048)
        write_f32_norm(dst, "norm", 2048)
        # fc: [2048, 10240]
        write_q4_matrices(dst, [("fc", 2048)], 10240)
        # 5 layers
        for i in range(5):
            b = f"layers.{i}."
            a = b + "self_attn."
            write_f32_norm(dst, b + "input_layernorm", 2048)
            write_f32_norm(dst, a + "q_norm", 128)
            write_f32_norm(dst, a + "k_norm", 128)
            write_f32_norm(dst, b + "post_attention_layernorm", 2048)
            write_q4_matrices(dst, [(a + "q_proj", 4096), (a + "k_proj", 512), (a + "v_proj", 512)], 2048)
            write_q4_matrices(dst, [(a + "o_proj", 2048)], 4096)
            write_q4_matrices(dst, [(b + "mlp.gate_proj", 6144), (b + "mlp.up_proj", 6144)], 2048)
            write_q4_matrices(dst, [(b + "mlp.down_proj", 2048)], 6144)
        # lm_head: [32000, 2048]
        write_q4_matrices(dst, [("lm_head", 32000)], 2048)

    sz = dst_path.stat().st_size
    digest = hashlib.sha256(dst_path.read_bytes()).hexdigest()
    print(f"Packed {dst_path} ({sz/1048576:.2f} MiB, sha256={digest[:16]}...)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("out/redhat-30b-dflash.safetensors"))
    ap.add_argument("--dst", type=Path, default=Path("out/redhat-30b-dflash.q4"))
    args = ap.parse_args()
    convert(args.src, args.dst)
