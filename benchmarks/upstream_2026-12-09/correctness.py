import sys, math, json, torch
from common import *
ext = load_ours_causal(); up, rc, rcc = load_up()
sys.path.insert(0, str(OURS / "src" / "causal_v2")); import reference as ref
dev = "cuda"; Kb = L = 4; EPS = 1e-6
def err(x, r):
    x = x.double(); r = r.double(); a = (x - r).abs()
    return dict(max_abs=a.max().item(), rel_max=(a.max() / r.abs().max()).item(),
                rel_rms=((a.pow(2).mean().sqrt()) / r.pow(2).mean().sqrt()).item())
rows = []
for d, T in [(64, 1024), (64, 8192), (128, 4096), (64, 65536), (64, 262144)]:
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 8, T, d, device=dev).to(torch.bfloat16) for _ in range(3))
    planes_T, protos_T = rc.build_planes_protos(d, Kb, L, 1, device=dev, seed=0)  # [d, L*K]
    W = planes_T.T.reshape(L, Kb, d).contiguous()                                  # [L, P, d] = randn(L,K,d)
    beta = torch.tensor(1.0 / math.sqrt(d))                                          # upstream divides tanh by sqrt(d)
    # upstream kernel on the same (bf16-exact) values in fp32, with their chunk heuristic
    pK, pQ, V2, N = rc.soft_hash_probs(q.float(), k.float(), v.float(), planes_T, protos_T, L, Kb, 1)
    o_up = up.race_fused_fwd(pK, pQ, V2, EPS, rcc.fwd_chunk(T)).view(1, 8, T, d); del pK, pQ, V2
    o_up2 = up.race_fused_fwd(*rc.soft_hash_probs(q.float(), k.float(), v.float(), planes_T, protos_T, L, Kb, 1)[:3], EPS, rcc.fwd_chunk(T)).view(1, 8, T, d)
    o_a = ext.forward(q, k, v, W, beta)
    o_b = ext.forward(q, k, v, W, beta, tensor_cores=True)
    q64, k64, v64, W64, b64 = q.double(), k.double(), v.double(), W.double(), beta.double()
    g_ref = ref.race_causal_reference(q64, k64, v64, W64, b64)            # ours: global normalization, fp64
    pb_ref = ref.race_causal_perbucket_reference(q64, k64, v64, W64, b64, eps=EPS)  # ours: per-bucket form, fp64
    row = dict(d=d, T=T, fwd_chunk=rcc.fwd_chunk(T))
    if T <= 8192:  # upstream's own fp64 cumsum spec (materializes [N,T,S,D])
        # rc.soft_hash_probs casts the softmax to fp32 (race_common.py:71-72); same math kept in fp64 here
        def probs64(x):
            lg = ((x.reshape(8, T, d) @ planes_T.double()).view(8, T, L, Kb).tanh() / math.sqrt(d)) @ protos_T.double()
            return torch.softmax(lg, -1).reshape(8, T, L * 2**Kb)
        p64 = (probs64(k64), probs64(q64), v64.reshape(8, T, d))
        up_ref = rc.race_prefix_ref(p64[0], p64[1], p64[2], EPS)[0].view(1, 8, T, d)
        row["bridge_ourPerBucketRef_vs_upCumsumRef"] = err(pb_ref, up_ref)
        # global normalization computed from upstream's own fp64 probabilities
        pk, pq, vv = p64[:3]; A = pk.cumsum(1); Bp = (pk.unsqueeze(-1) * vv.unsqueeze(2)).cumsum(1)
        num = torch.einsum("nts,ntsd->ntd", pq, Bp); den = (pq * A).sum(-1, keepdim=True)
        row["bridge_ourGlobalRef_vs_globalFromUpProbs"] = err(g_ref, (num / den).view(1, 8, T, d))
        del A, Bp, num, p64
    else:
        up_ref = pb_ref  # bridge shown equal at T<=8192; blocked fp64, fits any T
    F = (up_ref.to(torch.bfloat16).double() - up_ref).abs().max().item()
    row["bf16_floor_F_of_ref"] = F
    row["up_kernel_vs_up_ref"] = err(o_up, up_ref)
    row["up_kernel_run_to_run_maxabs"] = (o_up - o_up2).abs().max().item()
    row["ours_v2a_vs_global_ref"] = err(o_a, g_ref)
    row["ours_v2b_vs_global_ref"] = err(o_b, g_ref)
    row["ours_v2a_vs_up_ref (math gap)"] = err(o_a, up_ref)
    row["ours_v2a_vs_up_ref_div_L"] = err(o_a, up_ref / L)
    row["globalRef_vs_upRef_div_L"] = err(g_ref, up_ref / L)
    row["ratio_mean_abs_upRef_over_globalRef"] = (up_ref.abs().mean() / g_ref.abs().mean()).item()
    rows.append(row); print(json.dumps(row), flush=True)
    del q, k, v, o_up, o_up2, o_a, o_b, g_ref, pb_ref, up_ref; torch.cuda.empty_cache()
json.dump(rows, open("correctness.json", "w"), indent=1)
