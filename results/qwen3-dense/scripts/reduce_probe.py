from tile_probe import probe


def cases():
    for n in (64,16,8):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,w in [(16,3),(8,4)]:
                if t>n:
                    continue
                for part in (0,2,4,8):
                    for threads in (128,64):
                        name = f"reduce_{t}_{128 if slot==2 else 384}_{w}_{part}"
                        yield {"name":name,"r":4,"t":t,"n":n,"slot":slot,"threads":threads,
                               "flip":True,"pack":"repack"}


if __name__=="__main__":
    probe(cases(),"reduce.cubin","reduce_tiles")
