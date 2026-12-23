from tile_probe import probe


def cases():
    for n in (8,12,16):
        yield {"name":"dense","r":4,"t":8,"n":n,"slot":144,"reps":3}
        for t,w in ((8,4),(8,3),(12,3),(16,3)):
            if t>n or (n==16 and t==12):
                continue
            for variant in range(4):
                yield {"name":f"head_{t}_{w}_{variant}","r":4,"t":t,"n":n,"slot":144,"reps":3,
                       "flip":True,"pack":"repack"}


if __name__=="__main__":
    probe(cases(),"heads.cubin","head_tiles")
