"""Check every verifier tail against original Q5 projections after repacking."""
from tile_probe import probe


def cases():
    for n in range(1,15):
        for slot in (2,3):
            t = n if n<=8 else (n+1)//2*2
            blocks = 384 if slot==3 else 128
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for v in (0,1):
                yield {"name":f"narrow_{t}_{blocks}_{v}","r":2 if n==1 else 4,"t":t,"n":n,
                       "slot":slot,"flip":True,"pack":"input_8" if t==8 else "input_1",
                       "layout":"align_vec"}


if __name__=="__main__":
    probe(cases(),"narrow.cubin","narrow_tiles")
