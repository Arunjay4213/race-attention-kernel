"""JIT build of the race_causal_v2 CUDA extension (kernels/ + torch binding).

RACE_CAUSAL_ARCHS (for example "89") limits the build to those sm_XX targets
and names the extension after them, so a quick single-architecture build
never replaces the full one in the cache. The default builds every target.

Usage:
    from build import load_extension
    race = load_extension()
    o = race.forward(q, k, v, W, beta)

Running this file builds the extension and prints where it was loaded from.
torch caches the build under ~/.cache/torch_extensions and rebuilds when a
source file or a build flag changes. Its version check hashes the listed
sources but not included headers, so a hash of the headers (including the
non-causal ones the kernels include) is passed as a define to make header
edits trigger a rebuild too.

RACE_CAUSAL_PRECISE_CARRY=0 in the environment builds v2b with the single
bf16 carry (docs/causal_v2_design.md section 6.3) as a separate extension,
race_causal_v2_single_carry, so the two builds never replace each other in
the cache. The default is the hi/lo carry.
"""
from __future__ import annotations

import functools
import hashlib
import os
import pathlib
from types import ModuleType

KERNEL_DIR = pathlib.Path(__file__).resolve().parent / "kernels"
NONCAUSAL_KERNEL_DIR = pathlib.Path(__file__).resolve().parents[1] / "noncausal" / "kernels"
SOURCES = [
    KERNEL_DIR / "torch_binding.cpp",
    KERNEL_DIR / "race_causal_fwd.cu",
    KERNEL_DIR / "race_causal_fwd_tc.cu",
    KERNEL_DIR / "race_causal_bwd.cu",
]
HEADERS = [
    KERNEL_DIR / "race_causal_fwd.h",
    KERNEL_DIR / "race_causal_bwd.h",
    KERNEL_DIR / "race_causal_internal.cuh",
    NONCAUSAL_KERNEL_DIR / "race_common.cuh",
    NONCAUSAL_KERNEL_DIR / "race_internal.cuh",
    NONCAUSAL_KERNEL_DIR / "race_fwd.h",
]

# No explicit -std: torch.utils.cpp_extension adds the standard its own headers need.
CXX_FLAGS = ["-O3"]
CUDA_FLAGS = [
    "-O3",
    "-lineinfo",
    "-Xptxas",
    "-v",
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_90,code=sm_90",
    # PTX for the oldest target so a GPU outside this list can still JIT a kernel image.
    "-gencode=arch=compute_80,code=compute_80",
]


def _headers_digest() -> str:
    digest = hashlib.sha256()
    for header in HEADERS:
        digest.update(header.read_bytes())
    return digest.hexdigest()[:16]


@functools.cache
def load_extension(verbose: bool = True) -> ModuleType:
    """Compiles (if needed) and imports the extension; cached per process."""
    from torch.utils.cpp_extension import load

    precise_carry = os.environ.get("RACE_CAUSAL_PRECISE_CARRY", "1") != "0"
    defines = [
        f"-DRACE_HEADERS_DIGEST={_headers_digest()}",
        f"-DRACE_CAUSAL_PRECISE_CARRY={int(precise_carry)}",
    ]
    name = "race_causal_v2" if precise_carry else "race_causal_v2_single_carry"
    cuda_flags = CUDA_FLAGS
    archs = os.environ.get("RACE_CAUSAL_ARCHS", "").split()
    if archs:
        cuda_flags = [flag for flag in CUDA_FLAGS if not flag.startswith("-gencode")]
        cuda_flags += [f"-gencode=arch=compute_{arch},code=sm_{arch}" for arch in archs]
        name += "_sm" + "_".join(archs)
    return load(
        name=name,
        sources=[str(source) for source in SOURCES],
        extra_cflags=CXX_FLAGS + defines,
        extra_cuda_cflags=cuda_flags + defines,
        extra_include_paths=[str(KERNEL_DIR)],
        verbose=verbose,
    )


if __name__ == "__main__":
    module = load_extension(verbose=True)
    print(f"loaded {module.__name__} from {module.__file__}")
