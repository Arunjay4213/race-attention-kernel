"""fp64: how far the per-bucket form (upstream) is from global normalization (ours) as beta grows."""
import sys, math, json, torch
from common import *
sys.path.insert(0, str(OURS / "src" / "causal_v2")); import reference as ref
d, L, Kb, T = 64, 4, 4, 2048
g = torch.Generator().manual_seed(0)
q, k, v = (torch.randn(1, 8, T, d, generator=g, dtype=torch.float64).cuda() for _ in range(3))
W = torch.randn(L, Kb, d, generator=torch.Generator().manual_seed(0)).double().cuda()
for b in (1 / math.sqrt(d), 0.5, 1.0, 2.0, 4.0, 8.0):
    beta = torch.tensor(b, dtype=torch.float64)
    gl = ref.race_causal_reference(q, k, v, W, beta); pb = ref.race_causal_perbucket_reference(q, k, v, W, beta) / L
    print(json.dumps(dict(beta=b, rel_rms_gap=((gl - pb).pow(2).mean().sqrt() / gl.pow(2).mean().sqrt()).item(),
                          rel_max_gap=((gl - pb).abs().max() / gl.abs().max()).item())), flush=True)
