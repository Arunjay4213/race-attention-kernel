"""Shared loaders for the OURS vs UPSTREAM comparison (run on the VM from ~/race-cmp/scripts)."""
import os, sys, pathlib
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
ROOT = pathlib.Path.home() / "race-cmp"
# RACE_OURS points at another checkout of our repo (the causal backward run used ~/race-bwd).
OURS = pathlib.Path(os.environ.get("RACE_OURS", ROOT / "ours"))
UP = ROOT / "up"

def load_ours_causal():
    sys.path.insert(0, str(OURS / "src" / "causal_v2"))
    import build as b
    ext = b.load_extension()
    sys.path.pop(0); sys.modules.pop("build", None)
    return ext

def load_ours_causal_ops():
    """src/causal_v2/ops.py (race_causal_attention, the autograd wrapper with the causal backward)."""
    sys.path.insert(0, str(OURS / "src" / "causal_v2"))
    sys.modules.pop("build", None)
    import ops
    sys.path.pop(0)
    return ops

def load_ours_noncausal():
    sys.path.insert(0, str(OURS / "src" / "noncausal"))
    sys.modules.pop("build", None)
    import ops
    return ops

def load_up():
    # Same sources and flags as kernels/gpu/race_cuda_build.py, except the
    # hard-coded -gencode sm_90 (Hopper only) is replaced by sm_89 so it runs on the L4.
    from torch.utils.cpp_extension import load
    g = UP / "kernels" / "gpu"
    ext = load(name="race_cuda_up_sm89",
               sources=[str(g / "forward_kernel.cu"), str(g / "backward_kernels.cu"), str(g / "race_cuda_binding.cpp")],
               extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_89,code=sm_89"], verbose=False)
    sys.path.insert(0, str(UP / "scaling"))
    import race_common, race_causal_cuda
    return ext, race_common, race_causal_cuda
