"""Upstream race_fused_fwd alone at T = 2^21, d = 64: probabilities built one head at a time so the
soft-hash intermediates fit (their own pipeline OOMs in soft_hash_probs at this T on 24 GB)."""
import math, json, statistics, torch
from common import *
up, rc, rcc = load_up()
T, d, Kb, L, BH, dev = 1 << 21, 64, 4, 4, 8, "cuda"
planes_T, protos_T = rc.build_planes_protos(d, Kb, L, 1, device=dev, seed=0)
pK = torch.empty(BH, T, 64, device=dev); pQ = torch.empty_like(pK); V2 = torch.empty(BH, T, d, device=dev)
g = torch.Generator(device=dev).manual_seed(T)
for h in range(BH):
    q, k, v = (torch.randn(1, 1, T, d, device=dev, generator=g).to(torch.bfloat16).float() for _ in range(3))
    a, b, c, _ = rc.soft_hash_probs(q, k, v, planes_T, protos_T, L, Kb, 1)
    pK[h], pQ[h], V2[h] = a[0], b[0], c[0]; del q, k, v, a, b, c
torch.cuda.empty_cache(); torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
C = rcc.fwd_chunk(T); ts = []
s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
up.race_fused_fwd(pK, pQ, V2, 1e-6, C)
for _ in range(5):
    s.record(); up.race_fused_fwd(pK, pQ, V2, 1e-6, C); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
print(json.dumps(dict(T=T, chunk=C, ms=statistics.median(ts), runs=ts, inputs_MiB=base / 2**20,
                      extra_peak_MiB=(torch.cuda.max_memory_allocated() - base) / 2**20)))
