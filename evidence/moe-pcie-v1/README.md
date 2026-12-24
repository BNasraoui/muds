# GTX 1070: full width after reseating

After the owner reseated the card and restarted, both ends reported
**Gen3 ×16 under load**. The new boot saw ×16 even at 2.5 GT/s during
initial enumeration. BIOS is still 0702. The common-clock message
still appeared, so it did not uniquely identify a reduced-width link.
We cannot distinguish a change in contact from other effects of the
shutdown and restart.

| Measurement | [After software retrain](after.txt) | [After reseat](reseated-first.txt) | [Repeat](reseated.txt) |
| --- | ---: | ---: | ---: |
| Lanes under load | 4 | 16 | 16 |
| 16 MiB upload GB/s | 3.057 | 12.909 | 12.901 |
| 16 MiB download GB/s | 3.292 | 13.142 | 13.140 |
| 2,236,416-byte upload µs | 733.370 | 175.456 | 174.767 |

Both ×16 runs passed round-trip checks. A 4.22× increase in bulk
upload throughput is a PCIe measurement, not an inference speedup.

## Before reseating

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

## Was Mint configured to limit the link?

The live installer log (`/var/log/installer/syslog`, 2025-04-05 UTC)
already reports ×4 at first enumeration of 10de:1b81 on port
8086:1901, with BIOS 0702 and kernel 6.8.0-38. Five retained boots
in `/var/log/dmesg*` with 6.8.0-149 and -155 show the same width.
The December 21 kernel journal, in seconds from boot:

| Time | Event |
| ---: | --- |
| 1.220963 | Retraining failure on `00:1c.0` (different port, bus 04) |
| 1.228669 | GPU on `00:01.0` already at ×4, capable of ×16 |
| 1.228890 | Common-clock reconfiguration on `00:01.0` |
| 1.525695 | Kernel starts `/init` |
| 9.266881 | NVIDIA kernel module begins loading |

No PCIe override in the running kernel command line, effective NVIDIA
module options or checked startup rules. The GPU and its root port
both recorded zero runtime-suspended milliseconds. The operating
rate changes from 2.5 to 8 GT/s per lane under load; width stays at
four lanes. These observations argue against an installed userspace
setting. They cannot distinguish firmware, electrical conditions and
early Linux initialization. A pre-kernel reading of **negotiated**
width would distinguish these cases better than an advertised slot
width. No boot or driver setting was changed during this check.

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
