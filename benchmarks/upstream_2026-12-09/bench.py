"""Interleaved CUDA-event timing: ours (v2a, v2b) vs upstream race_fused_fwd / RaceCausalCuda / cumsum.
Usage: python bench.py <d> <min_log2> <max_log2> <out.json> [fwdbwd]
Shape: RACE_P, RACE_L, RACE_B, RACE_H in the environment (defaults P = L = 4, B = 1, H = 8).
fwdbwd times forward + backward: ours through ops.race_causal_attention (v2a forward, or v2b
forward, both with the v2a backward; gradients for q, k, v and beta) against upstream's
RaceCausalCuda and RaceCausalFn (gradients for q, k, v, or the probabilities) and cumsum.
Per T: 3 rounds; in each round every method builds its own inputs (untimed), warms up,
then runs n timed calls (CUDA events per call); the round median is kept. Reported: median of
round medians and the spread (max-min)/median across rounds. Peak = max_memory_allocated during the
timed calls minus memory allocated before them (workspace + output), and inputs separately."""
import os, sys, math, json, statistics, gc, torch
from common import *
ext = load_ours_causal(); up, rc, rcc = load_up()
ops = load_ours_causal_ops() if len(sys.argv) > 5 else None
rcc._EXT = up                       # their module calls our sm_89 build of their sources
sys.path.insert(0, str(UP / "scaling")); from race_torch_cumsum import RaceCumsumCausal
d, lo, hi, outp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
FWDBWD = len(sys.argv) > 5
Kb = int(os.environ.get("RACE_P", 4)); L = int(os.environ.get("RACE_L", 4))
B = int(os.environ.get("RACE_B", 1)); H = int(os.environ.get("RACE_H", 8)); BH = B * H
EPS = 1e-6; dev = "cuda"
planes_T, protos_T = rc.build_planes_protos(d, Kb, L, 1, device=dev, seed=0)
W = planes_T.T.reshape(L, Kb, d).contiguous(); beta = torch.tensor(1.0 / math.sqrt(d))
up_mod = rcc.RaceCausalCuda(d, Kb, L, 1, device=dev); cs_mod = RaceCumsumCausal(d, Kb, L, 1, device=dev)

def qkv(T, dtype, grad=False):
    g = torch.Generator(device=dev).manual_seed(T)
    xs = [torch.randn(B, H, T, d, device=dev, generator=g).to(torch.bfloat16).to(dtype) for _ in range(3)]
    if grad: [x.requires_grad_() for x in xs]
    return xs

def m_v2a(T):
    q, k, v = qkv(T, torch.bfloat16); return lambda: ext.forward(q, k, v, W, beta)
def m_v2b(T):
    q, k, v = qkv(T, torch.bfloat16); return lambda: ext.forward(q, k, v, W, beta, tensor_cores=True)
def m_up_kernel(T):
    q, k, v = qkv(T, torch.float32)
    pK, pQ, V2, _ = rc.soft_hash_probs(q, k, v, planes_T, protos_T, L, Kb, 1); del q, k
    C = rcc.fwd_chunk(T); return lambda: up.race_fused_fwd(pK, pQ, V2, EPS, C)
def m_up_e2e(T):
    q, k, v = qkv(T, torch.float32); return lambda: up_mod(q, k, v)
def m_cumsum(T):
    q, k, v = qkv(T, torch.float32); return lambda: cs_mod(q, k, v)
def m_ours_fb(T, tensor_cores):
    q, k, v = qkv(T, torch.bfloat16, grad=True)
    beta_p = beta.clone().to(dev).requires_grad_()
    go = torch.randn(B, H, T, d, device=dev).to(torch.bfloat16)
    def f():
        q.grad = k.grad = v.grad = beta_p.grad = None
        ops.race_causal_attention(q, k, v, W, beta_p, tensor_cores=tensor_cores).backward(go)
    return f
def m_ours_v2a_fb(T): return m_ours_fb(T, False)
def m_ours_v2b_fb(T): return m_ours_fb(T, True)
def m_up_e2e_fb(T):
    q, k, v = qkv(T, torch.float32, grad=True)
    go = torch.randn(B, H, T, d, device=dev)
    def f():
        q.grad = k.grad = v.grad = None
        up_mod(q, k, v).backward(go)
    return f
def m_up_kernel_fb(T):
    q, k, v = qkv(T, torch.float32)
    pK, pQ, V2, _ = rc.soft_hash_probs(q, k, v, planes_T, protos_T, L, Kb, 1); del q, k
    pK.requires_grad_(); pQ.requires_grad_(); V2.requires_grad_()
    go = torch.randn(1 * BH, T, d, device=dev)
    def f():
        pK.grad = pQ.grad = V2.grad = None
        rcc.RaceCausalFn.apply(pK, pQ, V2, EPS).backward(go)
    return f
def m_cumsum_fb(T):
    q, k, v = qkv(T, torch.float32, grad=True); go = torch.randn(B, H, T, d, device=dev)
    def f():
        q.grad = k.grad = v.grad = None
        cs_mod(q, k, v).backward(go)
    return f

METHODS = ({"ours_v2a_fwdbwd": m_ours_v2a_fb, "ours_v2b_fwdbwd": m_ours_v2b_fb,
            "up_e2e_fwdbwd": m_up_e2e_fb, "up_kernel_fwdbwd": m_up_kernel_fb, "cumsum_fwdbwd": m_cumsum_fb}
           if FWDBWD else
           {"ours_v2a": m_v2a, "ours_v2b": m_v2b, "up_kernel": m_up_kernel, "up_e2e": m_up_e2e, "cumsum": m_cumsum})
dead = set()   # methods that ran out of memory at a smaller T
res = []
for lg in range(lo, hi + 1):
    T = 1 << lg; per = {m: [] for m in METHODS}; mem = {}
    for rnd in range(3):
        for name, mk in METHODS.items():
            if name in dead: continue
            gc.collect(); torch.cuda.empty_cache()
            try:
                fn = mk(T); torch.cuda.synchronize()
                base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record(); fn(); e.record(); torch.cuda.synchronize(); t1 = s.elapsed_time(e)
                warm = 2 if t1 < 500 else 0
                for _ in range(warm): fn()
                n = max(3, min(20, int(400 / max(t1, 1e-3)))) if t1 < 2000 else 1
                ts = []
                for _ in range(n):
                    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
                per[name].append(statistics.median(ts))
                mem[name] = dict(inputs_MiB=base / 2**20, extra_peak_MiB=(torch.cuda.max_memory_allocated() - base) / 2**20)
            except torch.OutOfMemoryError:
                per[name] = None; dead.add(name); mem[name] = "OOM"
            fn = None; gc.collect(); torch.cuda.empty_cache()
    row = dict(d=d, T=T, log2T=lg, P=Kb, L=L, B=B, H=H)
    for m in METHODS:
        v = per.get(m)
        if v:
            med = statistics.median(v); row[m] = dict(ms=med, spread=(max(v) - min(v)) / med, rounds=v, mem=mem.get(m))
        else:
            row[m] = "OOM" if m in mem and mem[m] == "OOM" else "skipped(OOM at smaller T)"
    res.append(row); print(json.dumps(row), flush=True)
    json.dump(res, open(outp, "w"), indent=1)
