from tile_probe import probe


def cases():
    for n in (64,16,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,r,w in [(16,4,3),(8,4,4),(8,8,2),(16,2,4)]:
                if t>n:
                    continue
                for k in (0,1):
                    for unroll in (1,2):
                        name = f"perm_{t}_{r}_{128 if slot==2 else 384}_{w}_{k}_{unroll}"
                        yield {"name":name,"r":r,"t":t,"n":n,"slot":slot,"threads":128,
                               "flip":True,"pack":"repack"}


if __name__=="__main__":
    probe(cases(),"perm.cubin","perm_tiles")
