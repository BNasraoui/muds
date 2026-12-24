# GTX 1070 link under load

ASUS STRIX Z270H GAMING, BIOS 0702, i7-7700K. During 16 MiB pinned
transfers both 0000:01:00.0 and the CPU port 0000:00:01.0 reported
8 GT/s ×4, maximum 8 GT/s ×16. Linux boot messages on December 13
and 21 also show ×4 at initial enumeration (then at 2.5 GT/s).
Xorg printed 16X during the December 21 boot. The contemporaneous
sysfs and NVIDIA current-width readings agree on ×4. The NVMe
controller uses the separate chipset port 0000:00:1b.4.

[Before any retrain](before.txt), 16 MiB copies sustained 3.057 GB/s
to the GPU and 3.336 GB/s back. One Q3 gate/up plus Q4 down expert
is 2,236,416 bytes; a contiguous upload of this size took 733 µs.
Median of seven batches per direction after warmup. Includes host
submission and one stream wait per batch. All round trips matched.

[After the retrain request](after.txt), the GPU and CPU port still
reported Gen3 ×4 under load. Upload remained 3.057 GB/s; download
was 3.292 GB/s. The [updated display](summary.txt) gives a plain
language verdict. The test measures the active link, not the reason
for reduced width. The original source is at `d83e304` and the
original test binary is preserved as `out/test-moe-pcie-d83e304`.

For perspective, the earlier [CUDA trace](../moe-elastic-v1/profile/reduced.log.gz)
counted 89,470,272 H2D and 170,970,552 D2H bytes on the requesting
thread over 174 decode steps. At ideal Gen3 rates the serialized
payload time for these calls would drop from 0.380 to 0.095 ms per
step at ×16. This excludes packet overhead, launch and wait costs,
prompt uploads, other threads and overlap. It is not a measured
inference gain. A wider link could change which placement works best.

Run from the repository root on an idle GPU. No link settings changed:

```sh
g++ -O3 -std=c++17 -Wall -Wextra -Werror -isystem out/local/gtx-toolkit/include \
  results/test_moe_pcie.cpp -Lout/local/gtx-toolkit/lib64 \
  -Wl,-rpath,'$ORIGIN/local/gtx-toolkit/lib64' -lcudart -o out/test-moe-pcie
out/test-moe-pcie
```
