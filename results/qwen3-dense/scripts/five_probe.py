"""Check the five aligned, three reconstructed Q5 DP4A word layout."""
from tile_probe import probe


def cases():
    for n in (64,16,12,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,w in [(16,3),(12,3),(8,4),(8,3)]:
                if t!=min(16,n):
                    continue
                for variant in range(8):
                    yield {"name":f"five_{t}_{128 if slot==2 else 384}_{w}_{variant}",
                           "r":4,"t":t,"n":n,"slot":slot,"flip":True,
                           "layout":"align_vec" if variant&1 else "align_plane",
                           "pack":f"input_{t if variant&2 and t!=12 else 1}"}


if __name__=="__main__":
    probe(cases(),"five.cubin","five_tiles")
