"""GPU tests of how beta reaches the causal kernels.

Skipped without a CUDA device. A CPU beta (fp32 or fp64) must give the same
bits as a CUDA beta for both variants, and must not synchronize the stream
(checked with torch.cuda.set_sync_debug_mode("error"), which raises on any
synchronizing torch call).
"""
from __future__ import annotations

import pytest
import torch

from causal_numerics import make_bf16_inputs

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

VARIANTS = ["v2a", "v2b"]
BETA = 0.9


@pytest.fixture(scope="module")
def race():
    from build import load_extension

    return load_extension(verbose=False)


@pytest.fixture(params=VARIANTS)
def variant(request) -> str:
    return request.param


def tensor_cores(variant: str) -> bool:
    return variant == "v2b"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("head_dim, num_planes, num_tables", [(64, 2, 2), (128, 4, 4)])
def test_cpu_beta_matches_cuda_beta(race, variant, head_dim, num_planes, num_tables, dtype):
    tc = tensor_cores(variant)
    if not race.fits_on_device(head_dim, num_planes, num_tables, tc):
        pytest.skip(f"{variant} output pass does not fit this GPU's shared memory")
    q, k, v, W = make_bf16_inputs(40, 1, 2, 3000, head_dim, num_tables, num_planes)
    on_gpu = race.forward_debug(q, k, v, W, torch.tensor(BETA, device="cuda"), tensor_cores=tc)
    on_cpu = race.forward_debug(q, k, v, W, torch.tensor(BETA, dtype=dtype), tensor_cores=tc)
    for expected, got in zip(on_gpu, on_cpu, strict=True):
        if isinstance(expected, torch.Tensor):
            assert torch.equal(got, expected)
        else:
            assert got == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_beta_does_not_sync(race, variant, dtype):
    q, k, v, W = make_bf16_inputs(41, 1, 2, 3000, 64, 2, 2)
    beta = torch.tensor(BETA, dtype=dtype)
    tc = tensor_cores(variant)
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        race.forward(q, k, v, W, beta, tensor_cores=tc)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
