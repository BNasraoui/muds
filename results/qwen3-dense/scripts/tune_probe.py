from tile_probe import probe


def cases():
    for n in (64,16,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,r,w in [(16,4,4),(16,4,3),(8,4,5),(8,4,4),(8,8,3)]:
                if t>n:
                    continue
                for strip in (1,8,32):
                    if t==n and strip>1:
                        continue
                    for k in (0,1):
                        name = f"tune_{t}_{r}_{128 if slot==2 else 384}_{w}_{k}_{k}_{strip}"
                        yield {"name":name,"r":r,"t":t,"n":n,"slot":slot,"threads":128,
                               "flip":True,"pack":"repack","strip":strip}


if __name__=="__main__":
    probe(cases(),"tune.cubin","tune_tiles")
