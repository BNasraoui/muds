"""Screen input cache layouts at equal Q5 projection arithmetic."""
from tile_probe import probe


def cases():
    for n in (64,16,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,w in [(16,3),(8,4),(8,3)]:
                if t>n:
                    continue
                for layout in range(5):
                    for threads in (128,64):
                        name = f"cache_{t}_{128 if slot==2 else 384}_{w}_{layout}"
                        yield {"name":name,"r":4,"t":t,"n":n,"slot":slot,"threads":threads,
                               "flip":True,"pack":f"pack_{layout}"}


if __name__=="__main__":
    probe(cases(),"cache.cubin","cache_tiles")
