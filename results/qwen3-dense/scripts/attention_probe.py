import os
import subprocess
import sys
from pathlib import Path

for hidden,heads,ff,quant in [(4096,32,12288,"8B-Q5_0"),(1024,16,3072,"0.6B-Q8_0")]:
    stem = "short" if "--short" in sys.argv else "attention"
    cubin = f"out/{stem}{hidden}.cubin"
    subprocess.run([os.getenv("NVCC","nvcc"),"-std=c++17","-DSHORT_ATTN","-O3","-arch=sm_61",f"-DHIDDEN={hidden}",
                    f"-DHEADS={heads}",f"-DFF={ff}",f"-DQ5={int(hidden==4096)}",
                    "-cubin","results/qwen3-dense/kernels/attention.cu","-o",cubin],check=True)
    result = subprocess.check_output(["out/check_attention",f"out/Qwen3-{quant}.gguf",cubin],text=True)
    print(result,flush=True)
    Path(f"out/{stem}{hidden}.txt").write_text(result)
