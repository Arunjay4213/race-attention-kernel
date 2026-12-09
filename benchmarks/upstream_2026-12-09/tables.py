import json, sys
def ms(r, k):
    v = r.get(k); return v["ms"] if isinstance(v, dict) else None
def fmt(x): return "OOM" if x is None else (f"{x:.3f}" if x < 10 else f"{x:.1f}")
def mem(r, k):
    v = r.get(k)
    if not isinstance(v, dict): return "OOM"
    m = v.get("mem"); return f"{m['inputs_MiB']:.0f} + {m['extra_peak_MiB']:.0f}" if isinstance(m, dict) else "?"
def fwd(path):
    rows = json.load(open(path)); out = []
    out.append("| T | ours v2a ms | ours v2b ms | up race_fused_fwd ms (probs given) | up RaceCausalCuda ms (soft-hash + kernel) | up cumsum ms | up kernel / v2b | up e2e / v2b | up e2e / v2a | max round spread |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        a, b, k, e, c = (ms(r, x) for x in ("ours_v2a", "ours_v2b", "up_kernel", "up_e2e", "cumsum"))
        rat = lambda x, y: f"{x / y:.1f}x" if x and y else "-"
        sp = max(v["spread"] for v in r.values() if isinstance(v, dict) and "spread" in v)
        out.append(f"| 2^{r['log2T']} | {fmt(a)} | {fmt(b)} | {fmt(k)} | {fmt(e)} | {fmt(c)} | {rat(k, b)} | {rat(e, b)} | {rat(e, a)} | {sp:.3f} |")
    out.append("")
    out.append("Peak memory, MiB: inputs held + extra peak during the call (workspace, intermediates, output)")
    out.append("")
    out.append("| T | ours v2a | ours v2b | up kernel (inputs = probsK, probsQ, V fp32) | up e2e (inputs = Q, K, V fp32) | up cumsum |")
    out.append("|---|---|---|---|---|---|")
    for r in rows:
        out.append(f"| 2^{r['log2T']} | " + " | ".join(mem(r, k) for k in ("ours_v2a", "ours_v2b", "up_kernel", "up_e2e", "cumsum")) + " |")
    return "\n".join(out)
def fb(path):
    rows = json.load(open(path)); out = []
    out.append("| T | up RaceCausalCuda fwd+bwd ms (from Q, K, V) | up RaceCausalFn fwd+bwd ms (probs given) | up cumsum fwd+bwd ms | extra peak MiB (e2e / kernel / cumsum) |")
    out.append("|---|---|---|---|---|")
    for r in rows:
        ks = ("up_e2e_fwdbwd", "up_kernel_fwdbwd", "cumsum_fwdbwd")
        out.append(f"| 2^{r['log2T']} | " + " | ".join(fmt(ms(r, k)) for k in ks) + " | " + " / ".join(mem(r, k) for k in ks) + " |")
    return "\n".join(out)
if __name__ == "__main__":
    kind, p = sys.argv[1], sys.argv[2]; print(fwd(p) if kind == "fwd" else fb(p))
