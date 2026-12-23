from tile_probe import probe


def cases():
    for n in (64,32,16):
        for slot in (2,3):
            yield {"name":"dense","r":4,"t":8,"n":n,"slot":slot}
            for t,w in [(8,2),(8,4),(16,2),(16,4),(8,8)]:
                if t*w>n:
                    continue
                for groups in (1,2,4):
                    if 4*groups<w:
                        continue
                    for raw in (0,1):
                        yield {"name":f"shared_{t}_{w}_{groups}_{raw}","r":4,"t":t*w,
                               "n":n,"slot":slot,"threads":w*32,"flip":True,
                               "pack":"repack","layout":"group_bank","shared":True}


if __name__=="__main__":
    probe(cases(),"shared.cubin","shared_tiles")
