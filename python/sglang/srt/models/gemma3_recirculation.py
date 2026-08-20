"""Recirculation for Gemma3 (see RECIRCULATION.md).

Recirculation adds no weights.  For each decoded token ``t`` it re-runs the upper
part of the stack for token ``t-1`` from a slightly perturbed residual stream and
lets that pass **overwrite** token ``t-1``'s K/V, so that token ``t`` -- and every
later token -- attends to a refined history.

The step is two ordinary single-query-row forwards, pass 2 then pass 1; see the
design note for why that avoids sglang's multi-token machinery entirely.

Enable by pointing the checkpoint's ``architectures`` at
``Gemma3RecirculationForCausalLM`` (or via ``SGLANG_EXTERNAL_MODEL_PACKAGE``) and
setting:

    SGLANG_RECIRC_SOURCE=11 SGLANG_RECIRC_DEST=4 SGLANG_RECIRC_ALPHA=0.16

Requires ``--disable-radix-cache`` (pass 2 mutates history, which must not be
shared) and ``--disable-cuda-graph`` (the two-pass step is not captured yet).
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Optional

import einops
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.models.gemma3_causal import Gemma3ForCausalLM

logger = logging.getLogger(__name__)

_EPS = 1e-6


def mix_convex_ratio(
    source: torch.Tensor, dest: torch.Tensor, alpha: float
) -> torch.Tensor:
    """``(1-alpha) * dest + alpha * (|dest|/|source|) * source``.

    The norm ratio matters because residual norms grow steeply with depth, so an
    unscaled deep activation would swamp a shallow one.  Kept numerically
    identical to ``recirc.mixing.mix(..., "convex_ratio")`` in the reference
    implementation, including the fp32 intermediate, so parity is exact.
    """
    s, d = source.float(), dest.float()
    ratio = d.norm(dim=-1, keepdim=True).clamp_min(_EPS) / s.norm(
        dim=-1, keepdim=True
    ).clamp_min(_EPS)
    return ((1.0 - alpha) * d + alpha * ratio * s).to(dest.dtype)


def mix_nonconvex_ratio(
    source: torch.Tensor, dest: torch.Tensor, alpha: float
) -> torch.Tensor:
    s, d = source.float(), dest.float()
    ratio = d.norm(dim=-1, keepdim=True).clamp_min(_EPS) / s.norm(
        dim=-1, keepdim=True
    ).clamp_min(_EPS)
    return (d + alpha * ratio * s).to(dest.dtype)


SCHEMES = {
    "convex_ratio": mix_convex_ratio,
    "nonconvex_ratio": mix_nonconvex_ratio,
}


class RecirculationConfig:
    def __init__(self):
        self.source = int(os.environ.get("SGLANG_RECIRC_SOURCE", "-1"))
        self.dest = int(os.environ.get("SGLANG_RECIRC_DEST", "-1"))
        self.alpha = float(os.environ.get("SGLANG_RECIRC_ALPHA", "0.0"))
        self.scheme = os.environ.get("SGLANG_RECIRC_SCHEME", "convex_ratio")
        # Snapshotting the last prompt token lets the first decode step
        # recirculate, but that token's K/V was written by a wide batched extend
        # while pass 2 recomputes it as a single decode row -- different kernels
        # and tiling, so the rewrite is not bit-identical even at alpha=0.
        # Turning this off confines pass 2 to tokens written by identical
        # single-row decode passes, which is what makes the alpha=0 parity check
        # exact.
        self.from_prefill = os.environ.get("SGLANG_RECIRC_FROM_PREFILL", "1") != "0"
        # Report how much pass 2 actually changes the K/V it overwrites.  This is
        # the quantity the whole method rests on, and unlike end-to-end
        # log-probabilities it separates "rounding" from "wrong slot": a bad slot
        # index or position gives an O(1) change even at alpha=0.
        self.debug_kv = os.environ.get("SGLANG_RECIRC_DEBUG_KV", "0") != "0"

    @property
    def enabled(self) -> bool:
        return self.source > self.dest >= 0

    def validate(self, num_layers: int) -> None:
        if not self.enabled:
            return
        if not 0 <= self.dest < self.source < num_layers:
            raise ValueError(
                f"need 0 <= dest < source < num_layers, got dest={self.dest}, "
                f"source={self.source}, num_layers={num_layers}"
            )
        if self.scheme not in SCHEMES:
            raise ValueError(f"unknown scheme {self.scheme!r}, have {sorted(SCHEMES)}")

    def __repr__(self) -> str:
        return (
            f"RecirculationConfig(source={self.source}, dest={self.dest}, "
            f"alpha={self.alpha}, scheme={self.scheme!r}, "
            f"from_prefill={self.from_prefill})"
        )


class ResidualSnapshots:
    """Per-request residual-stream values captured during pass 1.

    Indexed by ``req_pool_indices`` so entries survive batch reshuffling, which
    sglang does freely between steps.  ``valid`` guards the first decode step of a
    request, where there is no previous token to recirculate.

    Gemma3 carries the residual stream as a *pair* (`hidden`, `residual`) that the
    next layer's fused add-RMSNorm sums.  Both halves are kept, so pass 2 can
    re-enter layer ``dest+1`` through that same fused kernel; re-entering with a
    pre-summed tensor would take the plain-norm path instead and round
    differently, which is enough to break exact parity at ``alpha=0``.
    """

    def __init__(self, size: int, hidden_size: int, device, dtype):
        self.hidden = torch.zeros(size, hidden_size, device=device, dtype=dtype)
        self.residual = torch.zeros(size, hidden_size, device=device, dtype=dtype)
        self.source = torch.zeros(size, hidden_size, device=device, dtype=dtype)
        self.valid = torch.zeros(size, device=device, dtype=torch.bool)

    def store(self, req_indices, hidden, residual, source):
        self.hidden[req_indices] = hidden
        self.residual[req_indices] = residual
        self.source[req_indices] = source
        self.valid[req_indices] = True


class Gemma3RecirculationForCausalLM(Gemma3ForCausalLM):
    """Gemma3 with recirculation during decode.

    Only the layer loop and the per-step orchestration change; weights, loading
    and the logits processor are inherited untouched.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recirc = RecirculationConfig()
        self.recirc.validate(len(self.model.layers))
        self._snapshots: Optional[ResidualSnapshots] = None
        if self.recirc.enabled:
            logger.info("recirculation enabled: %s", self.recirc)

    # ------------------------------------------------------------------ helpers
    def _rope(self, hidden_states: torch.Tensor, positions: torch.Tensor):
        if positions.dim() == 1:
            positions = einops.rearrange(positions, "s -> 1 s")
        return (
            self.model.rotary_emb(hidden_states, positions),
            self.model.rotary_emb_local(hidden_states, positions),
            positions,
        )

    def _run_layers(
        self,
        lo: int,
        hi: int,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        capture: tuple[int, ...] = (),
    ):
        """Run layers ``lo..hi-1``, returning ``(hidden, residual, captured)``.

        ``captured[i]`` is the *residual stream* leaving layer ``i``.  Gemma3
        keeps the stream split across two tensors and adds them inside the next
        layer's fused add-RMSNorm, so the stream's value at a boundary is
        ``hidden + residual``; it is cloned because that add is done in place.
        """
        rope_g, rope_l, positions = self._rope(hidden_states, positions)
        captured: dict[int, torch.Tensor] = {}
        for i in range(lo, hi):
            hidden_states, residual = self.model.layers[i](
                positions=positions,
                position_embeddings_global=rope_g,
                position_embeddings_local=rope_l,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                residual=residual,
            )
            if i in capture:
                captured[i] = (
                    hidden_states.clone(),
                    None if residual is None else residual.clone(),
                )
        return hidden_states, residual, captured

    def _pass2_batch(self, forward_batch: ForwardBatch) -> ForwardBatch:
        """A one-row-per-sequence decode batch aimed at the *previous* token.

        ``seq_lens`` is one shorter than the live batch, which is what keeps pass
        2 from attending to token ``t``'s slot (not yet written this step), and
        ``out_cache_loc`` is the slot token ``t-1`` already occupies, so the write
        overwrites rather than appends.
        """
        fb = copy.copy(forward_batch)
        fb.positions = forward_batch.positions - 1
        fb.seq_lens = forward_batch.seq_lens - 1
        fb.seq_lens_cpu = (
            None
            if forward_batch.seq_lens_cpu is None
            else forward_batch.seq_lens_cpu - 1
        )
        fb.seq_lens_sum = int(forward_batch.seq_lens_sum - forward_batch.batch_size)
        req_to_token = get_req_to_token_pool().req_to_token
        # seq_lens still counts token t, so t-1 sits at index seq_lens - 2.
        fb.out_cache_loc = req_to_token[
            forward_batch.req_pool_indices, forward_batch.seq_lens - 2
        ].to(forward_batch.out_cache_loc.dtype)
        fb.return_logprob = False
        return fb

    def _read_kv(self, loc: torch.Tensor) -> dict[int, torch.Tensor]:
        pool = get_token_to_kv_pool()
        out = {}
        for i in range(self.recirc.dest + 1, len(self.model.layers)):
            layer = self.model.layers[i].self_attn.attn
            out[i] = pool.get_key_buffer(layer.layer_id)[loc].clone()
        return out

    def _report_kv(self, before: dict[int, torch.Tensor], loc: torch.Tensor) -> None:
        pool = get_token_to_kv_pool()
        worst = 0.0
        for i, old in before.items():
            layer = self.model.layers[i].self_attn.attn
            new = pool.get_key_buffer(layer.layer_id)[loc]
            denom = old.float().abs().max().clamp_min(1e-6)
            rel = ((new.float() - old.float()).abs().max() / denom).item()
            worst = max(worst, rel)
        self._kv_steps = getattr(self, "_kv_steps", 0) + 1
        self._kv_worst = max(getattr(self, "_kv_worst", 0.0), worst)
        logger.warning(
            "recirc pass2 step %d: max relative K change over rewritten layers "
            "= %.3e (running max %.3e)", self._kv_steps, worst, self._kv_worst
        )

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        **kwargs,
    ):
        if not self.recirc.enabled:
            return super().forward(input_ids, positions, forward_batch, input_embeds, **kwargs)

        cfg = self.recirc
        if self._snapshots is None:
            self._snapshots = ResidualSnapshots(
                get_req_to_token_pool().req_to_token.shape[0],
                self.config.hidden_size,
                device=self.model.embed_tokens.weight.device,
                dtype=self.model.embed_tokens.weight.dtype,
            )
        snaps = self._snapshots
        is_decode = forward_batch.forward_mode.is_decode()
        backend = get_attn_backend()

        # ---- pass 2: refine token t-1's K/V, for requests that have a t-1 ----
        if is_decode:
            live = snaps.valid[forward_batch.req_pool_indices]
            if bool(live.all()):
                pass2 = self._pass2_batch(forward_batch)
                rows = forward_batch.req_pool_indices
                h_d, r_d = snaps.hidden[rows], snaps.residual[rows]
                stream = h_d + r_d
                # The whole perturbation goes into the residual half, so pass 2
                # re-enters the stack exactly as pass 1 did and alpha=0 leaves
                # the arithmetic untouched.
                delta = SCHEMES[cfg.scheme](snaps.source[rows], stream, cfg.alpha) - stream
                # Attention metadata is planned per forward, so pass 2 needs its
                # own plan and pass 1 needs the original restored afterwards.
                backend.init_forward_metadata(pass2)
                before = self._read_kv(pass2.out_cache_loc) if cfg.debug_kv else None
                self._run_layers(
                    cfg.dest + 1,
                    len(self.model.layers),
                    h_d,
                    r_d + delta,
                    pass2.positions,
                    pass2,
                )
                if before is not None:
                    self._report_kv(before, pass2.out_cache_loc)
                backend.init_forward_metadata(forward_batch)
            elif bool(live.any()):
                # Mixed batch: some requests are on their first decode step.  Not
                # handled yet -- sglang may batch them together, so bail loudly
                # rather than silently skipping recirculation for the batch.
                raise NotImplementedError(
                    "recirculation prototype needs every request in a decode batch "
                    "to have a previous token; run with one request or "
                    "--max-running-requests 1"
                )

        # ---- pass 1: the ordinary forward, snapshotting the two layers ----
        hidden_states = (
            self.model.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        hidden_states, residual, captured = self._run_layers(
            0,
            len(self.model.layers),
            hidden_states,
            None,
            positions,
            forward_batch,
            capture=(cfg.dest, cfg.source),
        )
        hidden_states, _ = self.model.norm(hidden_states, residual)

        # Remember this token's streams for the next step's pass 2.  During
        # prefill that is the last token of each sequence.
        if is_decode:
            rows = torch.arange(forward_batch.batch_size, device=hidden_states.device)
        else:
            rows = forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
        if is_decode or cfg.from_prefill:
            h_d, r_d = captured[cfg.dest]
            h_s, r_s = captured[cfg.source]
            snaps.store(
                forward_batch.req_pool_indices,
                h_d[rows],
                (torch.zeros_like(h_d) if r_d is None else r_d)[rows],
                (h_s if r_s is None else h_s + r_s)[rows],
            )

        return self.logits_processor(
            input_ids, hidden_states, self.model.embed_tokens, forward_batch, None
        )


EntryClass = Gemma3RecirculationForCausalLM
