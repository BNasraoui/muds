"""Check exact integer-to-float conversion by using biased DP4A accumulators."""
from tile_probe import probe


def cases():
    for n in (64,16,12,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,r,w in [(16,4,3),(16,4,2),(8,4,4),(8,4,3),(12,4,3),(8,8,2),(16,2,4)]:
                if t>n or (n!=12 and t==12):
                    continue
                for variant in range(4):
                    name = f"biased_{t}_{r}_{128 if slot==2 else 384}_{w}_{variant}"
                    yield {"name":name,"r":r,"t":t,"n":n,"slot":slot,"threads":128,
                           "flip":True,"pack":"repack"}


if __name__=="__main__":
    probe(cases(),"biased.cubin","biased_tiles")
