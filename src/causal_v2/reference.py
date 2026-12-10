"""Reference implementations of causal RACE Attention and a CPU model of the v2 kernels.

Ground truth (docs/causal_v2_design.md section 2.3): paper Algorithm 1 made causal,
with one global normalization per query:

    O_i = sum_{j<=i} k_ij v_j / sum_{j<=i} k_ij,   k_ij = <Phi(q_i), Phi(k_j)>

where Phi(x) in R^S (S = L * R) concatenates the L tables' corner
probabilities phi_l(x) = softmax_r(beta * <tanh(W_l x), c_r>), table-major.
The paper's 1/L factors multiply numerator and denominator and cancel.

Three functions compute causal outputs:

  - race_causal_reference: Algorithm 1 from its prefix-sum definition,
        B_i = sum_{j<=i} Phi_K,j (x) v_j,   A_i = sum_{j<=i} Phi_K,j,
        O_i = (Phi_Q,i . B_i) / (Phi_Q,i . A_i),
    evaluated with torch.cumsum in blocks of tokens so memory stays
    O(block * S * d) at any T. It uses the direct length-R softmax for phi, so
    a kernel test against it also checks the Bernoulli product factorization.
  - race_causal_dense_reference: the same estimator as a masked T x T matrix,
    for tiny T only. It exists to check race_causal_reference independently.
  - race_causal_perbucket_reference: the repo's per-bucket normalization,
        O_i = sum_s Phi_Q,i,s B_i,s / (A_i,s + eps)   (no 1/L),
    which is what src/race_baseline.py computes. It is the "bridge": matching
    race_baseline in fp64 proves this module uses the repo's planes, corner
    order and beta convention (beta = 1/scale, the repo freezes 1/sqrt(d)).

race_causal_chunked_emulation models the kernels' decomposition (plan section
3.3): K1 tile totals over tiles of `tile_tokens`, K2 exclusive scan over tiles
in order, K3 per tile walking sub-chunks of `chunk_tokens` with an exclusive
carry, a causal mask that includes the diagonal, and a state update after each
sub-chunk. It follows the kernels' summation structure (not their exact fp32
operation order) and returns the per-tile prefix states the debug binding
exposes, so the design can be tested on CPU and the GPU states compared.

Layouts: q, k, v are [B, H, T, d]; W is [L, P, d] (plane t of table l is
W[l, t]); beta is a 0-dim tensor. Corner r has +1 on plane t iff bit
(P - 1 - t) of r is set, the itertools.product([-1, +1]) order the repo uses.

A zero denominator (only possible after fp underflow at very large beta)
gives an output row of 0, the convention of the non-causal kernels.
"""
from __future__ import annotations

import importlib.util
import pathlib
from typing import NamedTuple

import torch


def _load_noncausal_reference():
    # The non-causal reference defines the corner probabilities; load it by
    # path under a distinct module name so it never collides with this file,
    # which is also called reference.py.
    path = pathlib.Path(__file__).resolve().parents[1] / "noncausal" / "reference.py"
    spec = importlib.util.spec_from_file_location("race_noncausal_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_noncausal = _load_noncausal_reference()
corner_probs_softmax = _noncausal.corner_probs_softmax
corner_probs_bernoulli = _noncausal.corner_probs_bernoulli

DEFAULT_BLOCK_TOKENS = 256
PERBUCKET_EPS = 1e-6  # the eps of src/race_baseline.py


def features(x: torch.Tensor, W: torch.Tensor, beta: torch.Tensor, *, bernoulli: bool = False) -> torch.Tensor:
    """Phi(x): [..., d] -> [..., S], the L tables' corner probabilities, table-major."""
    probs = corner_probs_bernoulli(x, W, beta) if bernoulli else corner_probs_softmax(x, W, beta)
    return probs.flatten(-2)


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """numerator / denominator row by row, 0 where the denominator is exactly 0."""
    empty = denominator == 0
    safe = torch.where(empty, torch.ones_like(denominator), denominator)
    return torch.where(empty, torch.zeros_like(numerator), numerator / safe)


def _prefix_states(phi_k: torch.Tensor, v: torch.Tensor, block_tokens: int):
    """Yields (begin, end, A_prefix [.., n, S], B_prefix [.., n, S, d]) block by block.

    A_prefix[..., t, :] and B_prefix[..., t, :, :] are the inclusive prefix
    states after token begin + t, built as a carried total plus a cumsum over
    the block, which is the definition of the prefix sum.
    """
    seq_len = phi_k.shape[-2]
    carry_mass = phi_k.new_zeros(*phi_k.shape[:-2], phi_k.shape[-1])
    carry_values = phi_k.new_zeros(*phi_k.shape[:-2], phi_k.shape[-1], v.shape[-1])
    for begin in range(0, seq_len, block_tokens):
        end = min(seq_len, begin + block_tokens)
        block_phi = phi_k[..., begin:end, :]
        block_values = v[..., begin:end, :]
        mass = carry_mass.unsqueeze(-2) + torch.cumsum(block_phi, dim=-2)
        weighted = block_phi.unsqueeze(-1) * block_values.unsqueeze(-2)
        values = carry_values.unsqueeze(-3) + torch.cumsum(weighted, dim=-3)
        yield begin, end, mass, values
        carry_mass = mass[..., -1, :]
        carry_values = values[..., -1, :, :]


def race_causal_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, beta: torch.Tensor,
    block_tokens: int = DEFAULT_BLOCK_TOKENS,
) -> torch.Tensor:
    """Causal Algorithm 1 (global normalization) from the prefix-sum definition.

    Args:
        q, k, v: [B, H, T, d]. W: [L, P, d], same dtype. beta: 0-dim tensor.
        block_tokens: tokens per cumsum block; memory is O(B*H*block*S*d).

    Returns:
        o: [B, H, T, d].
    """
    phi_q = features(q, W, beta)
    phi_k = features(k, W, beta)
    out = torch.empty_like(v)
    for begin, end, mass, values in _prefix_states(phi_k, v, block_tokens):
        query = phi_q[..., begin:end, :]
        numerator = torch.einsum("...ts,...tsd->...td", query, values)
        denominator = torch.einsum("...ts,...ts->...t", query, mass).unsqueeze(-1)
        out[..., begin:end, :] = _safe_divide(numerator, denominator)
    return out


def race_causal_dense_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Causal Algorithm 1 as masked attention with kernel k_ij = <Phi_Q,i, Phi_K,j>.

    O(T^2) memory; for tiny T only. The mask keeps j <= i, diagonal included.
    """
    scores = features(q, W, beta) @ features(k, W, beta).transpose(-1, -2)
    seq_len = q.shape[-2]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).tril()
    scores = torch.where(causal, scores, torch.zeros_like(scores))
    return _safe_divide(scores @ v, scores.sum(-1, keepdim=True))


def race_causal_perbucket_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, beta: torch.Tensor,
    eps: float = PERBUCKET_EPS, block_tokens: int = DEFAULT_BLOCK_TOKENS,
) -> torch.Tensor:
    """The repo's per-bucket causal normalization (src/race_baseline.py), the bridge.

    O_i = sum_l sum_r phi_l(q_i)[r] * B_i,l,r / (A_i,l,r + eps), with no 1/L.
    Equals BatchedACE.forward when beta = 1/sqrt(d) and W is its planes.
    """
    phi_q = features(q, W, beta)
    phi_k = features(k, W, beta)
    out = torch.empty_like(v)
    for begin, end, mass, values in _prefix_states(phi_k, v, block_tokens):
        normalized = values / (mass.unsqueeze(-1) + eps)
        out[..., begin:end, :] = torch.einsum("...ts,...tsd->...td", phi_q[..., begin:end, :], normalized)
    return out


class ChunkedEmulation(NamedTuple):
    """Outputs of race_causal_chunked_emulation, shaped like the debug binding's.

    out:           [B, H, T, d]
    prefix_mass:   [B, H, tiles, L, R]     exclusive prefix A at each tile start (after K2)
    prefix_values: [B, H, tiles, L, R, d]  exclusive prefix B at each tile start
    final_mass:    [B, H, L, R]            A over all T tokens
    final_values:  [B, H, L, R, d]         B over all T tokens
    """

    out: torch.Tensor
    prefix_mass: torch.Tensor
    prefix_values: torch.Tensor
    final_mass: torch.Tensor
    final_values: torch.Tensor


def race_causal_chunked_emulation(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor, beta: torch.Tensor,
    tile_tokens: int, chunk_tokens: int,
) -> ChunkedEmulation:
    """The v2 kernels' decomposition in PyTorch, in the dtype of the inputs.

    K1: per tile, A_t = sum Phi_K and B_t = Phi_K^T V over the tile's tokens.
    K2: exclusive scan over tiles in index order: prefix_t = sum_{t' < t} (A, B)_t'.
    K3: every tile starts from its prefix and walks its sub-chunks in order.
        For a sub-chunk with rows Phi_Q, Phi_K, V (C rows each):
            G   = tril(Phi_Q Phi_K^T)               (diagonal included)
            Den = Phi_Q A + rowsum(G)
            Num = Phi_Q B + G V
            O   = Num * (1 / Den)
            A  += colsum(Phi_K),   B += Phi_K^T V   (sub-chunk partial, then added)
    Rows past T contribute Phi_K = 0 and v = 0, as the kernels arrange; zero
    keys are not enough because phi(0) = 1/R per corner, not 0.

    All tiles run their sub-chunk loops in lockstep here (vectorized over the
    tile axis), which is equivalent because tiles are independent once their
    prefixes are known.
    """
    if tile_tokens <= 0 or chunk_tokens <= 0 or tile_tokens % chunk_tokens != 0:
        raise ValueError("tile_tokens must be a positive multiple of chunk_tokens")
    batch, heads, seq_len, head_dim = q.shape
    num_tables, num_planes = W.shape[0], W.shape[1]
    corners = 1 << num_planes
    num_tiles = max(1, -(-seq_len // tile_tokens))
    padded = num_tiles * tile_tokens

    def pad_rows(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, padded - seq_len))

    def by_tile(x: torch.Tensor) -> torch.Tensor:
        # [B, H, padded, n] -> [B, H, tiles, tile_tokens, n]
        return x.reshape(batch, heads, num_tiles, tile_tokens, x.shape[-1])

    phi_q = by_tile(pad_rows(features(q, W, beta, bernoulli=True)))
    phi_k = by_tile(pad_rows(features(k, W, beta, bernoulli=True)))  # zero past T
    values = by_tile(pad_rows(v))

    # K1: tile totals.
    tile_mass = phi_k.sum(dim=-2)                                   # [B, H, tiles, S]
    tile_values = phi_k.transpose(-1, -2) @ values                  # [B, H, tiles, S, d]

    # K2: exclusive scan over tiles, sequential in tile order.
    prefix_mass = torch.empty_like(tile_mass)
    prefix_values = torch.empty_like(tile_values)
    running_mass = torch.zeros_like(tile_mass[:, :, 0])
    running_values = torch.zeros_like(tile_values[:, :, 0])
    for tile in range(num_tiles):
        prefix_mass[:, :, tile] = running_mass
        prefix_values[:, :, tile] = running_values
        running_mass = running_mass + tile_mass[:, :, tile]
        running_values = running_values + tile_values[:, :, tile]

    # K3: sub-chunk loop per tile, all tiles at once.
    mass = prefix_mass.clone()
    weighted = prefix_values.clone()
    causal = torch.ones(chunk_tokens, chunk_tokens, dtype=torch.bool, device=q.device).tril()
    out = torch.empty(batch, heads, num_tiles, tile_tokens, head_dim, dtype=v.dtype, device=v.device)
    for begin in range(0, tile_tokens, chunk_tokens):
        rows = slice(begin, begin + chunk_tokens)
        chunk_q, chunk_k, chunk_v = phi_q[..., rows, :], phi_k[..., rows, :], values[..., rows, :]
        gram = chunk_q @ chunk_k.transpose(-1, -2)
        gram = torch.where(causal, gram, torch.zeros_like(gram))
        denominator = (chunk_q @ mass.unsqueeze(-1)).squeeze(-1) + gram.sum(-1)
        numerator = chunk_q @ weighted + gram @ chunk_v
        inverse = torch.where(denominator == 0, torch.zeros_like(denominator), 1.0 / denominator)
        out[..., rows, :] = numerator * inverse.unsqueeze(-1)
        mass = mass + chunk_k.sum(dim=-2)
        weighted = weighted + chunk_k.transpose(-1, -2) @ chunk_v

    out = out.reshape(batch, heads, padded, head_dim)[:, :, :seq_len]
    return ChunkedEmulation(
        out=out,
        prefix_mass=prefix_mass.reshape(batch, heads, num_tiles, num_tables, corners),
        prefix_values=prefix_values.reshape(batch, heads, num_tiles, num_tables, corners, head_dim),
        final_mass=running_mass.reshape(batch, heads, num_tables, corners),
        final_values=running_values.reshape(batch, heads, num_tables, corners, head_dim),
    )


# ---------------------------------------------------------------------------
# Backward (BACKWARD_DERIVATION.md)
# ---------------------------------------------------------------------------

soft_hash = _noncausal.soft_hash
hash_backward = _noncausal.hash_backward


class CausalBackward(NamedTuple):
    """Outputs of race_causal_backward_reference and race_causal_backward_emulation.

    dq, dk, dv: shapes of q, k, v. dbeta: 0-dim.
    inv_den, grad_den: [B, H, T], the per-token weights 1 / Den_i and
        dL/dDen_i = -(g_i . Num_i) / Den_i^2 (0 where Den_i = 0).
    h_q, h_k: [B, H, T, L, P], h_t = sum_r phi[r] dphi[r] c_{r,t} per side.
    h_q_scale, h_k_scale: same shapes, the h of the absolute values of the two
        terms of each dphi (None unless return_scales); the tests derive the
        fp32 error scale of dq, dk and d beta from them.
    """

    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor
    dbeta: torch.Tensor
    inv_den: torch.Tensor
    grad_den: torch.Tensor
    h_q: torch.Tensor
    h_k: torch.Tensor
    h_q_scale: torch.Tensor | None
    h_k_scale: torch.Tensor | None


def _suffix_states(phi_q: torch.Tensor, weighted: torch.Tensor, weights: torch.Tensor,
                   block_tokens: int):
    """Yields (begin, end, ZA [.., n, S], ZB [.., n, S, d]) block by block from the end.

    ZA[..., t, :] = sum_{i >= begin + t} phi_q[i] * weights[i] and
    ZB[..., t, :, :] = sum_{i >= begin + t} phi_q[i] (x) weighted[i]: the
    inclusive suffix states, a carried total plus a reversed cumsum per block.
    """
    seq_len = phi_q.shape[-2]
    carry_mass = phi_q.new_zeros(*phi_q.shape[:-2], phi_q.shape[-1])
    carry_values = phi_q.new_zeros(*phi_q.shape[:-2], phi_q.shape[-1], weighted.shape[-1])
    last_begin = ((seq_len - 1) // block_tokens) * block_tokens
    for begin in range(last_begin, -1, -block_tokens):
        end = min(seq_len, begin + block_tokens)
        block_phi = phi_q[..., begin:end, :]
        block_mass = block_phi * weights[..., begin:end, None]
        block_values = block_phi.unsqueeze(-1) * weighted[..., begin:end, :].unsqueeze(-2)
        mass = carry_mass.unsqueeze(-2) + block_mass.flip(-2).cumsum(-2).flip(-2)
        values = carry_values.unsqueeze(-3) + block_values.flip(-3).cumsum(-3).flip(-3)
        yield begin, end, mass, values
        carry_mass = mass[..., 0, :]
        carry_values = values[..., 0, :, :]


def _split_tables(x: torch.Tensor, num_tables: int) -> torch.Tensor:
    """[..., S] -> [..., L, R]."""
    return x.unflatten(-1, (num_tables, x.shape[-1] // num_tables))


def _hash_both_sides(grad_phi_q, grad_phi_k, grad_phi_q_scale, grad_phi_k_scale,
                     q, k, W, beta):
    """hash_backward for queries and keys; returns dq, dk, dbeta, h_q, h_k and the h scales."""
    num_tables = W.shape[0]
    results = []
    for x, grad_phi, grad_phi_scale in ((q, grad_phi_q, grad_phi_q_scale),
                                        (k, grad_phi_k, grad_phi_k_scale)):
        phi, u, prob_plus, prob_minus = soft_hash(x, W, beta)
        scale = None if grad_phi_scale is None else _split_tables(grad_phi_scale, num_tables)
        out = hash_backward(_split_tables(grad_phi, num_tables), phi, u, prob_plus, prob_minus,
                            W, beta, scale)
        results.append((u, *out))
    (u_q, dq, h_q, *h_q_scale), (u_k, dk, h_k, *h_k_scale) = results
    dbeta = (u_q * h_q).sum() + (u_k * h_k).sum()
    return dq, dk, dbeta, h_q, h_k, (h_q_scale or [None])[0], (h_k_scale or [None])[0]


def _token_weights(den: torch.Tensor, grad_num_dot: torch.Tensor):
    """(1 / Den, dL/dDen = -(g . Num) / Den^2), both 0 where Den = 0."""
    empty = den == 0
    inv_den = torch.where(empty, torch.zeros_like(den), 1.0 / torch.where(empty, 1.0, den))
    return inv_den, -(grad_num_dot * inv_den) * inv_den


def race_causal_backward_reference(
    grad_o: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
    beta: torch.Tensor, block_tokens: int = DEFAULT_BLOCK_TOKENS, return_scales: bool = False,
) -> CausalBackward:
    """Vector-Jacobian product of race_causal_reference from its prefix and suffix states.

    With g_i = grad_o[i], the inclusive prefix states (A_i, B_i) of the
    forward and the inclusive suffix states
        ZB_j = sum_{i >= j} Phi_Q,i (x) g_i / Den_i,   ZA_j = sum_{i >= j} Phi_Q,i dDen_i:
      query side  y_i = B_i g_i,  Den_i = Phi_Q,i . A_i,  gNum_i = Phi_Q,i . y_i,
                  dDen_i = -gNum_i / Den_i^2,  dPhi_Q,i = y_i / Den_i + A_i dDen_i
      key side    dv_j = ZB_j^T Phi_K,j,  dPhi_K,j = ZB_j v_j + ZA_j
    then both sides through hash_backward (the non-causal reference's chain
    rule through phi, tanh and the planes). Queries whose Den is exactly 0
    have output 0 and no gradient, as in the forward's torch.where.
    Memory is O(B * H * block * S * d) at any T.
    """
    phi_q = features(q, W, beta, bernoulli=True)
    phi_k = features(k, W, beta, bernoulli=True)
    seq_len = q.shape[-2]
    batch_shape = q.shape[:-2]
    inv_den = q.new_empty(*batch_shape, seq_len)
    grad_den = q.new_empty(*batch_shape, seq_len)
    grad_phi_q = torch.empty_like(phi_q)
    grad_phi_q_scale = torch.empty_like(phi_q) if return_scales else None
    for begin, end, mass, values in _prefix_states(phi_k, v, block_tokens):
        query = phi_q[..., begin:end, :]
        y = torch.einsum("...tsd,...td->...ts", values, grad_o[..., begin:end, :])
        den = torch.einsum("...ts,...ts->...t", query, mass)
        block_inv, block_grad_den = _token_weights(den, torch.einsum("...ts,...ts->...t", query, y))
        inv_den[..., begin:end] = block_inv
        grad_den[..., begin:end] = block_grad_den
        value_term = y * block_inv[..., None]
        mass_term = mass * block_grad_den[..., None]
        grad_phi_q[..., begin:end, :] = value_term + mass_term
        if return_scales:
            grad_phi_q_scale[..., begin:end, :] = value_term.abs() + mass_term.abs()

    dv = torch.empty_like(v)
    grad_phi_k = torch.empty_like(phi_k)
    grad_phi_k_scale = torch.empty_like(phi_k) if return_scales else None
    scaled_grad = grad_o * inv_den[..., None]
    for begin, end, mass, values in _suffix_states(phi_q, scaled_grad, grad_den, block_tokens):
        key = phi_k[..., begin:end, :]
        dv[..., begin:end, :] = torch.einsum("...ts,...tsd->...td", key, values)
        value_term = torch.einsum("...tsd,...td->...ts", values, v[..., begin:end, :])
        grad_phi_k[..., begin:end, :] = value_term + mass
        if return_scales:
            grad_phi_k_scale[..., begin:end, :] = value_term.abs() + mass.abs()

    dq, dk, dbeta, h_q, h_k, h_q_scale, h_k_scale = _hash_both_sides(
        grad_phi_q, grad_phi_k, grad_phi_q_scale, grad_phi_k_scale, q, k, W, beta)
    return CausalBackward(dq, dk, dv, dbeta, inv_den, grad_den, h_q, h_k, h_q_scale, h_k_scale)


def race_causal_backward_emulation(
    grad_o: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: torch.Tensor,
    beta: torch.Tensor, tile_tokens: int, chunk_tokens: int,
) -> CausalBackward:
    """The backward kernels' decomposition in PyTorch, in the dtype of the inputs.

    Forward K1 + K2 give the exclusive prefix (A, B) at every tile start (the
    workspace the training forward saves). Then, per stream:
      B3a  every tile walks its sub-chunks in order from its prefix. For a
           sub-chunk with rows Phi_Q, Phi_K, V, g (C rows each):
               Y     = g B^T + tril(g V^T) Phi_K         (y_i = B_i g_i)
               A_inc = A + tril(1) Phi_K                 (A_i, inclusive)
               Den   = rowsum(Phi_Q * A_inc),  gNum = rowsum(Phi_Q * Y)
               dDen  = -gNum / Den^2,  dPhi_Q = Y / Den + A_inc dDen
               A += colsum(Phi_K),  B += Phi_K^T V
           and writes the per-token weights (1 / Den, dDen).
      B1   per tile, ZB_t = Phi_Q^T (g / Den) and ZA_t = Phi_Q^T dDen.
      B2   exclusive scan over tiles from the end: tile t starts from the sum
           of tiles t + 1 .. last.
      B3b  every tile walks its sub-chunks in reverse order from that suffix:
               E     = tril(ghat V^T) + tril(dDen 1^T)    (E_ij = <ghat_i, vhat_j>)
               G     = tril(Phi_Q Phi_K^T)
               dPhi_K = V ZB^T + 1 ZA^T + E^T Phi_Q
               dV    = Phi_K ZB + G^T ghat              (ghat = g / Den)
               ZB += Phi_Q^T ghat,  ZA += Phi_Q^T dDen
    Rows past T contribute nothing (Phi_K = 0, g = 0, weights 0).
    All tiles run in lockstep (vectorized over the tile axis), which is
    equivalent because tiles are independent once their states are known.
    """
    if tile_tokens <= 0 or chunk_tokens <= 0 or tile_tokens % chunk_tokens != 0:
        raise ValueError("tile_tokens must be a positive multiple of chunk_tokens")
    batch, heads, seq_len, head_dim = q.shape
    num_tiles = max(1, -(-seq_len // tile_tokens))
    padded = num_tiles * tile_tokens

    def pad_rows(x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(x, (0, 0, 0, padded - seq_len))

    def by_tile(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(batch, heads, num_tiles, tile_tokens, x.shape[-1])

    phi_q = by_tile(pad_rows(features(q, W, beta, bernoulli=True)))
    phi_k = by_tile(pad_rows(features(k, W, beta, bernoulli=True)))  # zero past T
    values = by_tile(pad_rows(v))
    grads = by_tile(pad_rows(grad_o))                                 # zero past T

    def exclusive_scan(totals: torch.Tensor, reverse: bool) -> torch.Tensor:
        out = torch.empty_like(totals)
        running = torch.zeros_like(totals[:, :, 0])
        order = range(num_tiles - 1, -1, -1) if reverse else range(num_tiles)
        for tile in order:
            out[:, :, tile] = running
            running = running + totals[:, :, tile]
        return out

    # Forward K1 + K2: the saved workspace.
    prefix_mass = exclusive_scan(phi_k.sum(dim=-2), reverse=False)
    prefix_values = exclusive_scan(phi_k.transpose(-1, -2) @ values, reverse=False)

    chunks = range(0, tile_tokens, chunk_tokens)
    causal = torch.ones(chunk_tokens, chunk_tokens, dtype=torch.bool, device=q.device).tril()
    lower = causal.to(q.dtype)

    def masked(x: torch.Tensor) -> torch.Tensor:
        return torch.where(causal, x, torch.zeros_like(x))

    # B3a: query side, sub-chunks in order.
    mass, weighted = prefix_mass.clone(), prefix_values.clone()
    grad_phi_q = torch.empty_like(phi_q)
    grad_phi_q_scale = torch.empty_like(phi_q)
    inv_den = q.new_empty(batch, heads, num_tiles, tile_tokens)
    grad_den = q.new_empty(batch, heads, num_tiles, tile_tokens)
    for begin in chunks:
        rows = slice(begin, begin + chunk_tokens)
        chunk_q, chunk_k, chunk_v, chunk_g = (x[..., rows, :] for x in (phi_q, phi_k, values, grads))
        y = chunk_g @ weighted.transpose(-1, -2) + masked(chunk_g @ chunk_v.transpose(-1, -2)) @ chunk_k
        mass_inclusive = mass.unsqueeze(-2) + lower @ chunk_k
        block_inv, block_grad_den = _token_weights((chunk_q * mass_inclusive).sum(-1),
                                                   (chunk_q * y).sum(-1))
        inv_den[..., rows], grad_den[..., rows] = block_inv, block_grad_den
        value_term = y * block_inv[..., None]
        mass_term = mass_inclusive * block_grad_den[..., None]
        grad_phi_q[..., rows, :] = value_term + mass_term
        grad_phi_q_scale[..., rows, :] = value_term.abs() + mass_term.abs()
        mass = mass + chunk_k.sum(dim=-2)
        weighted = weighted + chunk_k.transpose(-1, -2) @ chunk_v

    # B1 + B2: tile totals of the suffix state, scanned from the end.
    scaled_grads = grads * inv_den[..., None]
    suffix_mass = exclusive_scan((phi_q * grad_den[..., None]).sum(dim=-2), reverse=True)
    suffix_values = exclusive_scan(phi_q.transpose(-1, -2) @ scaled_grads, reverse=True)

    # B3b: key side, sub-chunks in reverse order.
    grad_phi_k = torch.empty_like(phi_k)
    grad_phi_k_scale = torch.empty_like(phi_k)
    dv = torch.empty_like(values)
    for begin in reversed(chunks):
        rows = slice(begin, begin + chunk_tokens)
        chunk_q, chunk_k, chunk_v, chunk_g = (
            x[..., rows, :] for x in (phi_q, phi_k, values, scaled_grads))
        chunk_grad_den = grad_den[..., rows]
        # E[i, j] = ghat_i . v_j + dDen_i for j <= i.
        e = masked(chunk_g @ chunk_v.transpose(-1, -2) + chunk_grad_den[..., None])
        gram = masked(chunk_q @ chunk_k.transpose(-1, -2))
        carry_term = chunk_v @ suffix_values.transpose(-1, -2) + suffix_mass.unsqueeze(-2)
        intra_term = e.transpose(-1, -2) @ chunk_q
        grad_phi_k[..., rows, :] = carry_term + intra_term
        # The scale takes the two terms of dPhi_K = ZB v + ZA in absolute
        # value, the same split as the reference (it is only a tolerance).
        value_scale = (chunk_v @ suffix_values.transpose(-1, -2)
                       + masked(chunk_g @ chunk_v.transpose(-1, -2)).transpose(-1, -2) @ chunk_q)
        grad_phi_k_scale[..., rows, :] = value_scale.abs() + (carry_term + intra_term - value_scale).abs()
        dv[..., rows, :] = chunk_k @ suffix_values + gram.transpose(-1, -2) @ chunk_g
        suffix_mass = suffix_mass + (chunk_q * chunk_grad_den[..., None]).sum(dim=-2)
        suffix_values = suffix_values + chunk_q.transpose(-1, -2) @ chunk_g

    def unpad(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(batch, heads, padded, *x.shape[4:])[:, :, :seq_len]

    dq, dk, dbeta, h_q, h_k, h_q_scale, h_k_scale = _hash_both_sides(
        unpad(grad_phi_q), unpad(grad_phi_k), unpad(grad_phi_q_scale), unpad(grad_phi_k_scale),
        q, k, W, beta)
    inv_den = inv_den.reshape(batch, heads, padded)[:, :, :seq_len]
    grad_den = grad_den.reshape(batch, heads, padded)[:, :, :seq_len]
    return CausalBackward(dq, dk, unpad(dv), dbeta, inv_den, grad_den, h_q, h_k, h_q_scale, h_k_scale)
