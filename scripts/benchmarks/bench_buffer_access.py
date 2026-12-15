"""Isolated replay-buffer access benchmark: contiguous vs scattered, 1..K
concurrent buffers, same-GPU and cross-GPU.

Models the SharedGPUStorage layout: per-key tensor ``[T, S, D]`` (time-major,
slots on dim 1), miniblock batches of B slots. Measures the access patterns
the data-plane design cares about:

  write_block     one bulk write of a [T, B, D] batch into the buffer
  write_per_step  T sequential [B, D] row writes (the sim-loop pattern)
  read            materialize a [T, B, D] batch out of the buffer

against selection patterns:

  contig     one contiguous B-slot range        (today's grid claim / tile)
  blocks8    8 scattered contiguous B/8 blocks  (miniblock_size = B/8)
  blocks32   32 scattered contiguous B/32 blocks
  random     B fully random slot indices (sorted)   (transition-granular)

Cross-GPU write = peer-copy into target-GPU staging + local scatter (what a
real cross-shard write does); cross-GPU read = gather on owner + peer copy.

Usage:
    python scripts/benchmarks/bench_buffer_access.py [--dev1 cuda:1 --dev0 cuda:0]
"""
import argparse
import statistics

import torch

T, D = 24, 512            # horizon x feature width (~real dextrah step bytes)
B = 4096                  # batch/miniblock slots
S = 32768                 # slots per buffer (1.6 GB per buffer at fp32)
WARMUP, ITERS = 3, 10
BYTES = T * B * D * 4


def make_sel(kind: str, gen: torch.Generator, device) -> tuple:
    """Return (slice_or_index, is_contig)."""
    if kind == "contig":
        start = int(torch.randint(0, S - B, (1,), generator=gen))
        return slice(start, start + B), True
    if kind.startswith("blocks"):
        n = int(kind[len("blocks"):])
        blk = B // n
        starts = torch.randperm(S // blk, generator=gen)[:n] * blk
        idx = torch.cat([torch.arange(s, s + blk) for s in starts])
        return idx.to(device), False
    if kind == "random":
        idx = torch.randperm(S, generator=gen)[:B].sort().values
        return idx.to(device), False
    raise ValueError(kind)


def timed(fn, stream_list) -> float:
    """Median ms over ITERS, timing all streams' work with events."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(ITERS):
        torch.cuda.synchronize()
        start_ev.record()
        fn()
        for st in stream_list:
            torch.cuda.current_stream().wait_stream(st)
        end_ev.record()
        torch.cuda.synchronize()
        times.append(start_ev.elapsed_time(end_ev))
    return statistics.median(times)


def bench(dev1: str, dev0: str) -> None:
    gen = torch.Generator().manual_seed(0)
    p2p = torch.cuda.can_device_access_peer(
        torch.device(dev1).index, torch.device(dev0).index)
    print(f"buffer=[T={T}, S={S}, D={D}] fp32 ({T*S*D*4/2**30:.1f} GiB), "
          f"batch B={B} ({BYTES/2**20:.0f} MiB/op), p2p={p2p}")
    header = f"{'mode':<10} {'op':<14} {'pattern':<9} " + \
             "".join(f"{'K='+str(k):>12}" for k in (1, 2, 4))
    print(header)
    print("-" * len(header))

    for mode in ("same", "cross"):
        bufs, streams, srcs, stages = [], [], [], []
        for k in range(4):
            bufs.append(torch.zeros(T, S, D, device=dev1))
            streams.append(torch.cuda.Stream(device=dev1))
            src_dev = dev1 if mode == "same" else dev0
            srcs.append(torch.randn(T, B, D, device=src_dev))
            stages.append(torch.empty(T, B, D, device=dev1))
        outs = [torch.empty(T, B, D, device=dev1 if mode == "same" else dev0)
                for _ in range(4)]

        for op in ("write_block", "write_per_step", "read"):
            for pattern in ("contig", "blocks8", "blocks32", "random"):
                sels = [make_sel(pattern, gen, dev1) for _ in range(4)]
                cells = []
                for K in (1, 2, 4):
                    def run(K=K):
                        for k in range(K):
                            sel, is_contig = sels[k]
                            buf, src, stage, out = bufs[k], srcs[k], stages[k], outs[k]
                            with torch.cuda.stream(streams[k]):
                                if op == "read":
                                    if mode == "same":
                                        if is_contig:
                                            out.copy_(buf[:, sel], non_blocking=True)
                                        else:
                                            torch.index_select(buf, 1, sel, out=out)
                                    else:
                                        # gather on owner, then peer copy out
                                        g = buf[:, sel] if is_contig else \
                                            torch.index_select(buf, 1, sel)
                                        out.copy_(g, non_blocking=True)
                                elif op == "write_block":
                                    w = src
                                    if mode == "cross":
                                        stage.copy_(src, non_blocking=True)
                                        w = stage
                                    if is_contig:
                                        buf[:, sel].copy_(w, non_blocking=True)
                                    else:
                                        buf.index_copy_(1, sel, w)
                                else:  # write_per_step
                                    w = src
                                    if mode == "cross":
                                        stage.copy_(src, non_blocking=True)
                                        w = stage
                                    for t in range(T):
                                        if is_contig:
                                            buf[t, sel].copy_(w[t], non_blocking=True)
                                        else:
                                            buf[t].index_copy_(0, sel, w[t])
                    ms = timed(run, streams[:K])
                    gbps = K * BYTES / (ms / 1e3) / 2**30
                    cells.append(f"{ms:7.2f}ms {gbps:5.0f}G")
                print(f"{mode:<10} {op:<14} {pattern:<9} " +
                      "".join(f"{c:>12}" for c in cells))
        del bufs, srcs, stages, outs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev1", default="cuda:1", help="buffer-owner device")
    ap.add_argument("--dev0", default="cuda:0", help="remote/source device")
    a = ap.parse_args()
    torch.cuda.init()
    bench(a.dev1, a.dev0)
