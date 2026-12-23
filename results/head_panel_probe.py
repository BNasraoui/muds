"""Measure token-permuted Q6_K head kernels including the input scatter."""
from tile_probe import probe


def cases():
    for n in (16, 12, 8, 5, 15):
        spec = {"slot":144, "n":n, "t":16 if n>8 else 8, "r":4, "flip":True}
        yield dict(spec,name="dense")
        for warps,blocks in ((4,3),(4,4),(8,2)):
            for variant in range(4):
                for staged in (0,1):
                    t = spec["t"]
                    name = f"vocab_{t}_{warps}_{blocks}_{variant}_{staged}"
                    yield dict(spec,name=name,pack=f"scatter_{t}",threads=warps*32)


if __name__=="__main__":
    probe(cases(),"vocab.cubin","vocab_tiles")
