"""Cooperatively stage each activation panel once across output warps."""
from tile_probe import probe


def cases():
    for n in (64,15,8):
        for slot in (2,3):
            t = 8 if n==8 else 16
            blocks = 384 if slot==3 else 128
            common = {"r":4,"t":t,"n":n,"slot":slot,"flip":True,"pack":f"scatter_{t}"}
            yield dict(common,name=f"direct_{t}_{blocks}")
            for warps in (4,8):
                for variant in range(4):
                    yield dict(common,name=f"stage_{t}_{blocks}_{warps}_{variant}",threads=32*warps)


if __name__=="__main__":
    probe(cases(),"stage.cubin","stage_tiles")
