"""Test shared-activation tiles with signed, five-word and unsigned offsets."""
from tile_probe import probe


def cases():
    for n in (64,16):
        for slot in (2,3):
            blocks = 384 if slot==3 else 128
            common = {"r":4,"t":16,"n":n,"slot":slot,"flip":True,"pack":"scatter_16"}
            yield dict(common,name=f"direct_16_{blocks}")
            for r,w,cta in [(4,8,2),(4,4,4),(2,8,3),(2,4,5)]:
                for v in range(6):
                    spec = dict(common,name=f"panel_{blocks}_{r}_{w}_{cta}_{v}",r=r,threads=w*32)
                    if v>=2:
                        spec.update(layout="align_vec" if v&1 else "align_plane",pack="input_16")
                    yield spec


if __name__=="__main__":
    probe(cases(),"panel.cubin","panel_tiles")
