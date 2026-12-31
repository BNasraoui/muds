"""Test signed, byte-aligned Q5 tiles against the original GPU result."""
from tile_probe import probe


def cases():
    for n in (64,15,11,7):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,r,w in [(16,4,3),(16,4,2),(16,2,4),(12,4,3),(8,4,4),(8,4,3),(8,8,2)]:
                if t>n+1 or (n==64 and t==12):
                    continue
                for form in range(4):
                    name = f"stripe_{t}_{r}_{128 if slot==2 else 384}_{w}_{form}"
                    yield {"name":name,"r":r,"t":t,"n":n,"slot":slot,"threads":128,
                           "flip":True,"pack":"interleave","layout":"align5"}


if __name__=="__main__":
    probe(cases(),"stripes.cubin","stripes")
