"""Build a diagnostic half-width child, never a substitute for exact decoding."""
import sys as _sys
from pathlib import Path as _Path
_dense_scripts = str(_Path(__file__).resolve().parents[2] / 'qwen3-dense/scripts')
if _dense_scripts not in _sys.path:
    _sys.path.insert(0, _dense_scripts)
import argparse
import ctypes as ct
import json
from pathlib import Path

import moe
import moe_tune as tune
import numpy as np
import serving


def validate_energy(a,rows):
    prompts=sum(r["input"] for r in rows)
    steps=sum(len(r["ids"])-1 for r in rows)
    positions=np.array([prompts+steps]*47+[len(rows)+steps])
    counts=a[:,:,0]
    if (a.shape!=(48,128,769) or not np.isfinite(a).all() or np.any(a<0)
            or not np.array_equal(counts.sum(axis=1),8*positions)
            or np.any(counts>positions[:,None]) or np.any(counts!=np.floor(counts))
            or np.any(a[:,:,1:][counts==0]) or np.any(a[:,:,1:].sum(axis=(1,2))==0)):
        raise ValueError("Invalid energy capture")


def select(energy,prior,down,width):
    # Squared norm of each channel's contribution, ignoring cross-terms.
    # Smooth low-count experts with a gate/up weight-norm prior.
    score=(energy+prior)*np.einsum("ij,ij->j",down,down)
    if not np.isfinite(score).all() or not score.max()>0:
        raise ValueError("Invalid channel scores")
    return np.sort(np.argsort(-score,kind="stable")[:width])


def project(lib,src,dst,symbol,n):
    fn=getattr(lib,symbol)
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64]
    fn.restype=None
    if not src.flags.c_contiguous or not dst.flags.c_contiguous:
        raise ValueError("Expected contiguous quantizer buffers")
    fn(src.ctypes.data,dst.ctypes.data,n)


def slice_layer(lib,layer,bank,energy):
    gate,up,down=bank
    expected=528 if layer<3 else 432
    if (gate.shape!=(128,768,880) or up.shape!=gate.shape or down.shape!=(128,2048,expected)
            or any(x.dtype!=np.uint8 for x in bank)):
        raise ValueError("Unexpected parent expert layout")
    keep=np.empty((128,384),dtype=np.uint16)
    compact=np.empty((128,2048,216),dtype=np.uint8)
    weights=np.empty((768,2048),dtype=np.float32)
    columns=np.empty((2048,768),dtype=np.float32)
    average=energy[:,1:].sum()/(768*energy[:,0].sum())
    for i in range(128):
        prior=np.ones(768,dtype=np.float64)
        for w in (gate,up):
            project(lib,w[i],weights,"dequantize_row_q3_K",weights.size)
            prior*=np.einsum("ij,ij->i",weights,weights)
        prior*=4*average/prior.mean()
        symbol="dequantize_row_q5_K" if layer<3 else "dequantize_row_q4_K"
        project(lib,down[i],columns,symbol,columns.size)
        keep[i]=select(energy[i,1:],prior,columns,384)
        sliced=np.ascontiguousarray(columns[:,keep[i]])
        project(lib,sliced,compact[i],"quantize_row_q4_0_ref",sliced.size)
    rows=np.arange(128)[:,None]
    return keep,(gate[rows,keep],up[rows,keep],compact)


def build(folder,dest):
    import gguf

    h,rows=serving.read(folder/"calibration.jsonl")
    if h["target"]!=moe.model or h["placement"]!="local" or tune.digest(moe.model)!=tune.CHECKPOINT:
        raise ValueError("Expected pinned parent and local calibration")
    moe.summary(json.loads((folder/"calibration.json").read_bytes()),h,rows)
    energy=np.fromfile(folder/"energy.f32","<f4").reshape(48,128,769)
    validate_energy(energy,rows)
    lib=ct.CDLL("out/gtx-build/bin/libggml-base.so")
    reader=gguf.GGUFReader(moe.model)
    tensors={t.name:t for t in reader.tensors}
    names=[[f"blk.{l}.ffn_{part}_exps.weight" for part in ("gate","up","down")] for l in range(48)]
    experts={n for layer in names for n in layer}
    other=[t for t in reader.tensors if t.name not in experts]
    if len(other)!=435:
        raise ValueError("Expected 435 non-expert tensors")
    dest.mkdir()
    tmp=dest/"child.gguf.partial"
    writer=gguf.GGUFWriter(tmp,"qwen3moe")
    for k,v in reader.fields.items():
        if k.startswith(("GGUF.","quantize.")) or k in ("general.architecture","general.size_label",
                                                        "general.file_type","general.quantized_by"):
            continue
        overrides={"general.name":"Micro experimental energy child 384",
                   "qwen3moe.expert_feed_forward_length":384,"qwen3moe.feed_forward_length":3072}
        writer.add_key_value(k,overrides.get(k,v.contents()),*v.types)
    for t in other:
        writer.add_tensor_info(t.name,t.data.shape,t.data.dtype,t.data.nbytes,t.tensor_type)
    q=gguf.GGMLQuantizationType
    for l,(gate,up,down) in enumerate(names):
        for k in (gate,up):
            if tensors[k].tensor_type!=q.Q3_K:
                raise ValueError("Expected Q3_K gate/up")
            writer.add_tensor_info(k,(128,384,880),np.dtype("uint8"),128*384*880,q.Q3_K)
        if tensors[down].tensor_type!=(q.Q5_K if l<3 else q.Q4_K):
            raise ValueError("Unexpected down type")
        writer.add_tensor_info(down,(128,2048,216),np.dtype("uint8"),128*2048*216,q.Q4_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in other:
        writer.write_tensor_data(t.data)
    masks=[]
    for l,layer in enumerate(names):
        keep,bank=slice_layer(lib,l,[tensors[k].data for k in layer],energy[l])
        masks.append(keep)
        for weight in bank:
            writer.write_tensor_data(weight)
        print("Sliced layer",l,flush=True)
    writer.close()
    np.save(dest/"keep.npy",np.stack(masks))
    tmp.rename(dest/"child.gguf")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.calibration,args.output)
