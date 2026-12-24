"""Pack a pinned block draft for Micro. Only reads safetensors data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

captures = [1,9,17,25,33]
sha = "c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080"
distilled_sha = "026fa775bc6b0fa7b35f21781d49a94b57f5724ccb8fcfc29876320adcb72162"
onpolicy_sha = "64e2a0688c3f811b4f38cb0eb61ce04c9824e17039eb5b7e1800cc4ce39fd8f4"
redhat_sha = "afda76166ccd6a2d3ef55b214889bd045be3b8fc41b41be330d06d25059f88e8"


def slots():
    return [2*(i+1) for i in captures]


def pack(data):
    x = data.reshape(len(data),-1,32)
    scale = np.max(np.abs(x),axis=2)/127
    q = np.rint(x/np.where(scale>0,scale,1)[:,:,None]).astype("i1")
    return scale.astype("<f2"),q.reshape(*scale.shape,2,16).transpose(2,0,1,3).copy()


def nibbles(data):
    x = data.reshape(len(data),-1,32)
    high,low = x.max(axis=2),x.min(axis=2)
    scale = np.where(high>-low,high,low)/-8
    q = np.clip(np.rint(x/np.where(scale!=0,scale,1)[:,:,None]),-8,7)
    # Fit a scale to the rounded integers, independently in each group.
    scale = (q*x).sum(axis=2)/np.maximum((q*q).sum(axis=2),1)
    bits = q.astype("i1").view("u1")
    return (scale/16).astype("<f2"),(bits[:,:,:16]&15)|(bits[:,:,16:]<<4)


def head4(values,scales):
    """CPU reference for the GPU's draft-only conversion of signed Q6 groups."""
    groups = values.reshape(len(values),-1,2,16)
    q = np.clip(np.rint(groups.astype("f")/4),-8,7).astype("i1").view("u1")
    return (scales.reshape(len(values),-1,2)/4).astype("<f2"),(q[:,:,0]&15)|(q[:,:,1]<<4)


def packing(name,compact):
    # Identical tensor shapes do not imply identical attention masks.
    digests = {"dflash":sha,"distilled":distilled_sha,"onpolicy":onpolicy_sha,"redhat":redhat_sha}
    if name not in digests:
        raise ValueError("Unknown draft")
    mask = "C" if name=="redhat" else "B"
    return digests[name],f"DFQ{4 if compact else 8}{mask}16\n".encode()


def convert(path,output,compact,name="dflash"):
    expected,magic = packing(name,compact)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError("Unexpected block draft checkpoint")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8),"little")
        header = json.loads(f.read(n))

    def tensor(name,shape):
        entry = header[name+".weight"]
        assert entry["shape"]==list(shape) and entry["dtype"]=="BF16"
        return np.memmap(path,"<u2","r",offset=8+n+entry["data_offsets"][0],shape=shape)

    def norm(name,dim=4096):
        (tensor(name,(dim,)).astype("<u4")<<16).view("<f4").tofile(dst)

    def matrix(names,cols,small=False):
        # Keep row order; each half of the 32 channels is one int4 plane.
        tensors = [tensor(k,(rows,cols)) for k,rows in names]
        size = sum(len(a) for a in tensors)*cols
        pos = dst.tell()
        offset = 0
        for data in tensors:
            for i in range(0,len(data),256):
                a = (data[i:i+256].astype("<u4")<<16).view("<f4")
                shrink = small and compact
                scale,q = nibbles(a) if shrink else pack(a)
                dst.seek(pos+offset//16)
                scale.tofile(dst)
                for j in range(1 if shrink else 2):
                    dst.seek(pos+size//16+j*size//2+offset//2)
                    (q if shrink else q[j]).tofile(dst)
                offset += a.size
        dst.seek(pos+(size//2 if compact and small else size)+size//16)

    with output.open("wb") as dst:
        dst.write(magic)
        norm("hidden_norm")
        norm("norm")
        matrix([("fc",4096)],20480)
        for i in range(5):
            base = f"layers.{i}."
            attn = base+"self_attn."
            norm(base+"input_layernorm")
            norm(attn+"q_norm",128)
            norm(attn+"k_norm",128)
            norm(base+"post_attention_layernorm")
            matrix([(attn+"q_proj",4096),(attn+"k_proj",1024),(attn+"v_proj",1024)],4096)
            matrix([(attn+"o_proj",4096)],4096,True)
            matrix([(base+"mlp.gate_proj",12288),(base+"mlp.up_proj",12288)],4096,True)
            matrix([(base+"mlp.down_proj",4096)],12288,True)
    with output.open("rb") as f:
        print(output,output.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--compact",action="store_true")
    drafts = parser.add_mutually_exclusive_group()
    for name in ("distilled","onpolicy","redhat"):
        drafts.add_argument("--"+name,dest="name",action="store_const",const=name)
    parser.set_defaults(name="dflash")
    args = parser.parse_args()
    convert(args.path,Path(f"out/{args.name}-b16.q{4 if args.compact else 8}"),args.compact,args.name)
