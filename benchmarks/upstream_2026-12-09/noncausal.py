"""Non-causal: ours (ops.race_attention, bf16 kernels, global norm) vs upstream scaling/benchmark_time.py
BatchedACE + race_attention (plain PyTorch, per-bucket norm, fp32). B=1, H=8, d=64, P=K=4, L=4, M=1."""
import sys, types, math, json, statistics, gc, torch
from common import *
try: import matplotlib  # noqa
except ImportError:
    m = types.ModuleType("matplotlib"); m.pyplot = types.ModuleType("matplotlib.pyplot")
    sys.modules["matplotlib"] = m; sys.modules["matplotlib.pyplot"] = m.pyplot
ops = load_ours_noncausal()
sys.path.insert(0, str(UP / "scaling")); import benchmark_time as bt
d, Kb, L, BH, dev = 64, 4, 4, 8, "cuda"
torch.manual_seed(0)
ace = bt.BatchedACE(d_k=d, K=Kb, L=L, M=1, device=dev) if "d_k" in bt.BatchedACE.__init__.__code__.co_varnames else None
print("ace init vars", bt.BatchedACE.__init__.__code__.co_varnames[:12])
planes_T = ace.planes_T[0] if ace.planes_T.dim() == 3 else ace.planes_T  # [d, L*K]; share_planes=False default -> [M, d, L*K]
W = planes_T.T.reshape(L, Kb, d).contiguous().float()
beta1 = torch.tensor(1.0)   # their scale = exp(logit_temp) = 1 at init -> beta = 1
def qkv(N, dtype, grad=False):
    g = torch.Generator(device=dev).manual_seed(N)
    xs = [torch.randn(1, BH, N, d, device=dev, generator=g).to(torch.bfloat16).to(dtype) for _ in range(3)]
    if grad: [x.requires_grad_() for x in xs]
    return xs
# correctness sanity at N = 4096: ours (global) vs theirs (per-bucket) / L, same planes, beta = 1
q, k, v = qkv(4096, torch.float32)
o_up = bt.race_attention(q, k, v, ace).double()
o_ours = ops.race_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), W, beta1).double()
a = (o_ours - o_up / L).abs(); print(json.dumps(dict(check="noncausal ours vs up/L, beta=1", max_abs=a.max().item(),
      rel_max=(a.max() / (o_up / L).abs().max()).item(), ratio_mean_abs=(o_up.abs().mean() / o_ours.abs().mean()).item())), flush=True)
del q, k, v, o_up, o_ours
def mk(name, N):
    if name.startswith("ours"):
        q, k, v = qkv(N, torch.bfloat16, grad=name.endswith("fb")); tc = "tc" in name
        go = torch.randn(1, BH, N, d, device=dev).bfloat16()
        if name.endswith("fb"):
            def f():
                q.grad = k.grad = v.grad = None; ops.race_attention(q, k, v, W, beta1, tensor_cores=tc).backward(go)
            return f
        return lambda: ops.race_attention(q, k, v, W, beta1, tensor_cores=tc)
    q, k, v = qkv(N, torch.float32, grad=name.endswith("fb")); go = torch.randn(1, BH, N, d, device=dev)
    if name.endswith("fb"):
        def f():
            q.grad = k.grad = v.grad = None; bt.race_attention(q, k, v, ace).backward(go)
        return f
    return lambda: bt.race_attention(q, k, v, ace)
names = ["ours_fwd", "ours_tc_fwd", "up_fwd", "ours_fb", "up_fb"]
res = []
for lg in (14, 16, 18, 20):
    N = 1 << lg; per = {n: [] for n in names}; mem = {}
    for rnd in range(3):
        for n in names:
            gc.collect(); torch.cuda.empty_cache()
            try:
                fn = mk(n, N); torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
                for _ in range(2): fn()
                s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); ts = []
                for _ in range(10):
                    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
                per[n].append(statistics.median(ts)); mem[n] = (torch.cuda.max_memory_allocated() - base) / 2**20
            except torch.OutOfMemoryError:
                mem[n] = "OOM"
            fn = None
    row = dict(N=N, **{n: dict(ms=statistics.median(per[n]), spread=(max(per[n]) - min(per[n])) / statistics.median(per[n]), extra_peak_MiB=mem[n]) if per[n] else "OOM" for n in names})
    res.append(row); print(json.dumps(row), flush=True)
json.dump(res, open("noncausal.json", "w"), indent=1)
