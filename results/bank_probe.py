from tile_probe import probe


def cases():
    for n in (64,8,4,16):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for r,t in [(4,8),(4,16),(8,8),(8,4),(4,4),(2,16)]:
                if t>n or (n==8 and t<8):
                    continue
                for kind in ("shift","sign","part"):
                    for threads in (64,128):
                        yield {"name":f"{kind}_{r}_{t}_{128 if slot==2 else 384}","r":r,"t":t,
                               "n":n,"slot":slot,"threads":threads,"flip":True,
                               "pack":"repack","layout":"group_bank"}


if __name__=="__main__":
    probe(cases(),"bank.cubin","bank_tiles")
