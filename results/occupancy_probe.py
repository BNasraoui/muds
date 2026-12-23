"""Compare activation panels sharing all, half or none of the vector data."""
from tile_probe import probe


def cases():
    for n in (64,16):
        for slot in (2,3):
            b = 128 if slot==2 else 384
            spec = {"r":4,"t":16,"n":n,"slot":slot,"pack":"input_16","layout":"align_vec","flip":True}
            for warps,ctas in [(4,4),(8,2),(4,3)]:
                for variant in range(8):
                    yield dict(spec,name=f"occupy_{b}_{warps}_{ctas}_{variant}",threads=32*warps)


if __name__=="__main__":
    probe(cases(),"occupy.cubin","occupy_tiles")
