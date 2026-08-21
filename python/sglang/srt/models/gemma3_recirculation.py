"""Recirculation for Gemma3 (see RECIRCULATION.md).

Recirculation adds no weights.  For each input step ``t`` it re-runs the upper
part of the stack for token ``t-1`` from a slightly perturbed residual stream and
lets that pass **overwrite** token ``t-1``'s K/V, so that token ``t`` -- and every
later token -- attends to a refined history.

Every step, in prefill and in decode alike, is two ordinary single-query-row
forwards, pass 2 then pass 1; see the design note for why that avoids sglang's
multi-token machinery entirely.  Prefill therefore walks the prompt one token at
a time.  Layers ``0..dest`` are never refined, so they may still be computed for
the whole prompt in one batched extend pass; that is what
``SGLANG_RECIRC_PREFILL=batched_lower`` (the default) does.
``SGLANG_RECIRC_PREFILL=fused`` goes further and folds the two passes of a prompt
token into a single two-row extend forward, which halves the launches at the
price of the bit-exact rewrite -- see the design note.

Enable by pointing the checkpoint's ``architectures`` at
``Gemma3RecirculationForCausalLM`` (or via ``SGLANG_EXTERNAL_MODEL_PACKAGE``) and
setting:

    SGLANG_RECIRC_SOURCE=11 SGLANG_RECIRC_DEST=4 SGLANG_RECIRC_ALPHA=0.16

Requires ``--disable-radix-cache`` (pass 2 mutates history, which must not be
shared) and ``--disable-cuda-graph`` (the two-pass step is not captured yet).
Recirculated prefill additionally needs one request at a time and an unchunked,
uncached prompt.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from typing import Optional

import einops
import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.models.gemma3_causal import Gemma3ForCausalLM

logger = logging.getLogger(__name__)

_EPS = 1e-6

# Prefill strategies.  Both walk the prompt token by token above the destination
# layer; they differ only in where layers 0..dest are computed.
PREFILL_OFF = "off"
PREFILL_SEQUENTIAL = "sequential"
PREFILL_BATCHED_LOWER = "batched_lower"
PREFILL_FUSED = "fused"
PREFILL_STRATEGIES = (
    PREFILL_OFF,
    PREFILL_SEQUENTIAL,
    PREFILL_BATCHED_LOWER,
    PREFILL_FUSED,
)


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
        self.prefill = os.environ.get("SGLANG_RECIRC_PREFILL", PREFILL_BATCHED_LOWER)
        # Only consulted when the prompt itself is not recirculated.  Snapshotting
        # the last prompt token then lets the first decode step recirculate, but
        # that token's K/V was written by a wide batched extend while pass 2
        # recomputes it as a single decode row -- different kernels and tiling, so
        # the rewrite is not bit-identical even at alpha=0.  A recirculated
        # prefill has no such seam: it wrote that token from a single decode row
        # too.
        self.from_prefill = os.environ.get("SGLANG_RECIRC_FROM_PREFILL", "1") != "0"
        # Report how much pass 2 actually changes the K/V it overwrites.  This is
        # the quantity the whole method rests on, and unlike end-to-end
        # log-probabilities it separates "rounding" from "wrong slot": a bad slot
        # index or position gives an O(1) change even at alpha=0.
        self.debug_kv = os.environ.get("SGLANG_RECIRC_DEBUG_KV", "0") != "0"
        self.debug_kv_every = int(os.environ.get("SGLANG_RECIRC_DEBUG_KV_EVERY", "1"))

    def refresh(self, num_layers: int) -> None:
        """Re-read the run's settings from the file ``SGLANG_RECIRC_CONFIG`` names.

        Loading the checkpoint takes minutes on a busy machine, so a harness that
        wants several configurations rewrites that file between requests rather
        than restarting the engine.  Only prefill re-reads it, which is also the
        only safe point: the settings must not change under a request that is
        already decoding against K/V written under the old ones.
        """
        path = os.environ.get("SGLANG_RECIRC_CONFIG")
        if not path:
            return
        with open(path) as f:
            over = json.load(f)
        before = repr(self)
        for key in ("source", "dest", "debug_kv_every"):
            if key in over:
                setattr(self, key, int(over[key]))
        for key in ("scheme", "prefill"):
            if key in over:
                setattr(self, key, str(over[key]))
        if "alpha" in over:
            self.alpha = float(over["alpha"])
        for key in ("from_prefill", "debug_kv"):
            if key in over:
                setattr(self, key, bool(over[key]))
        self.validate(num_layers)
        if repr(self) != before:
            logger.warning("recirculation reconfigured: %s", self)

    @property
    def enabled(self) -> bool:
        return self.source > self.dest >= 0

    @property
    def recirculates_prefill(self) -> bool:
        return self.prefill != PREFILL_OFF

    @property
    def snapshot_last_prompt_token(self) -> bool:
        return self.recirculates_prefill or self.from_prefill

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
        if self.prefill not in PREFILL_STRATEGIES:
            raise ValueError(
                f"unknown prefill strategy {self.prefill!r}, "
                f"have {list(PREFILL_STRATEGIES)}"
            )

    def __repr__(self) -> str:
        return (
            f"RecirculationConfig(source={self.source}, dest={self.dest}, "
            f"alpha={self.alpha}, scheme={self.scheme!r}, "
            f"prefill={self.prefill!r}, from_prefill={self.from_prefill})"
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
    """Gemma3 with recirculation during prefill and decode.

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

        ``captured[i]`` is the residual-stream *pair* leaving layer ``i``; the
        halves are cloned because the next layer's fused add-RMSNorm sums them in
        place.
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

    def _snaps(self) -> ResidualSnapshots:
        if self._snapshots is None:
            self._snapshots = ResidualSnapshots(
                get_req_to_token_pool().req_to_token.shape[0],
                self.config.hidden_size,
                device=self.model.embed_tokens.weight.device,
                dtype=self.model.embed_tokens.weight.dtype,
            )
        return self._snapshots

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

    def _prompt_token_batch(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        idx: int,
        kv_lens: torch.Tensor,
        kv_lens_cpu: Optional[torch.Tensor],
    ) -> ForwardBatch:
        """A decode-shaped batch holding prompt token ``idx`` alone.

        Both passes of the prompt walk use this, so pass 2 of token ``idx``
        rebuilds *exactly* the batch pass 1 of token ``idx`` ran with -- same
        positions, same ``seq_lens``, same slot.  At ``alpha=0`` that makes the
        rewrite a bit-identical recomputation rather than merely a close one.
        """
        fb = copy.copy(forward_batch)
        fb.forward_mode = ForwardMode.DECODE
        fb.input_ids = (
            None if forward_batch.input_ids is None
            else forward_batch.input_ids[idx : idx + 1]
        )
        fb.positions = positions[idx : idx + 1]
        fb.seq_lens = kv_lens[idx : idx + 1]
        fb.seq_lens_cpu = None if kv_lens_cpu is None else kv_lens_cpu[idx : idx + 1]
        fb.seq_lens_sum = idx + 1
        fb.out_cache_loc = forward_batch.out_cache_loc[idx : idx + 1]
        fb.extend_seq_lens = None
        fb.extend_prefix_lens = None
        fb.extend_start_loc = None
        fb.extend_seq_lens_cpu = None
        fb.extend_prefix_lens_cpu = None
        fb.extend_logprob_start_lens_cpu = None
        fb._attn_output = None
        fb.return_logprob = False
        return fb

    def _prompt_window_batch(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_cpu: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
        row_counts: torch.Tensor,
        start_loc: torch.Tensor,
        lo: int,
        hi: int,
    ) -> ForwardBatch:
        """An extend batch whose fresh rows are prompt tokens ``lo..hi-1``.

        The prefix stops at ``lo``, which is the point: token ``lo`` then sits in
        the current chunk rather than in the cached prefix, and the extend
        kernel's own causal mask over the chunk is exactly the mask a fused
        two-row step needs.
        """
        rows = hi - lo
        fb = copy.copy(forward_batch)
        fb.input_ids = (
            None
            if forward_batch.input_ids is None
            else forward_batch.input_ids[lo:hi]
        )
        fb.positions = positions[lo:hi]
        fb.seq_lens = kv_lens[hi - 1 : hi]
        fb.seq_lens_cpu = None if kv_lens_cpu is None else kv_lens_cpu[hi - 1 : hi]
        fb.seq_lens_sum = hi
        fb.out_cache_loc = forward_batch.out_cache_loc[lo:hi]
        fb.extend_prefix_lens = prefix_lens[lo : lo + 1]
        fb.extend_prefix_lens_cpu = [lo]
        fb.extend_seq_lens = row_counts[rows : rows + 1]
        fb.extend_seq_lens_cpu = [rows]
        fb.extend_start_loc = start_loc
        fb.extend_num_tokens = rows
        fb.extend_logprob_start_lens_cpu = None
        # Copied from the whole-prompt batch, where it is sized for the entire
        # prompt; the extend path writes attention output straight into it, so a
        # stale buffer is the wrong shape.
        fb._attn_output = None
        fb.return_logprob = False
        return fb

    def _read_kv(self, loc: torch.Tensor) -> dict[int, torch.Tensor]:
        pool = get_token_to_kv_pool()
        out = {}
        for i in range(self.recirc.dest + 1, len(self.model.layers)):
            layer = self.model.layers[i].self_attn.attn
            out[i] = pool.get_key_buffer(layer.layer_id)[loc].clone()
        return out

    def _kv_delta(self, before: dict[int, torch.Tensor], loc: torch.Tensor) -> float:
        pool = get_token_to_kv_pool()
        worst = 0.0
        for i, old in before.items():
            layer = self.model.layers[i].self_attn.attn
            new = pool.get_key_buffer(layer.layer_id)[loc]
            denom = old.float().abs().max().clamp_min(1e-6)
            rel = ((new.float() - old.float()).abs().max() / denom).item()
            worst = max(worst, rel)
        return worst

    def _note_kv(self, worst: float) -> None:
        self._kv_steps = getattr(self, "_kv_steps", 0) + 1
        self._kv_worst = max(getattr(self, "_kv_worst", 0.0), worst)
        every = max(1, self.recirc.debug_kv_every)
        if self._kv_steps <= 4 or self._kv_steps % every == 0:
            logger.warning(
                "recirc pass2 step %d: max relative K change over rewritten layers "
                "= %.3e (running max %.3e)",
                self._kv_steps,
                worst,
                self._kv_worst,
            )

    def _mix_delta(
        self, hidden: torch.Tensor, residual: torch.Tensor, source: torch.Tensor
    ) -> torch.Tensor:
        """The perturbation to add to the ``residual`` half of the stream.

        All of it goes into ``residual`` so that pass 2 re-enters the stack
        through the same fused add-RMSNorm pass 1 used; handing the next layer a
        pre-summed tensor takes the plain-norm path instead and rounds
        differently, which is enough to break exact parity at ``alpha=0``.
        """
        stream = hidden + residual
        return SCHEMES[self.recirc.scheme](source, stream, self.recirc.alpha) - stream

    def _pass2(
        self,
        batch: ForwardBatch,
        hidden: torch.Tensor,
        residual: torch.Tensor,
        source: torch.Tensor,
    ) -> None:
        """Rewrite the K/V of the token ``batch`` points at, from a mixed stream."""
        cfg = self.recirc
        delta = self._mix_delta(hidden, residual, source)
        before = self._read_kv(batch.out_cache_loc) if cfg.debug_kv else None
        self._run_layers(
            cfg.dest + 1,
            len(self.model.layers),
            hidden.clone(),
            residual + delta,
            batch.positions,
            batch,
        )
        if before is not None:
            self._note_kv(self._kv_delta(before, batch.out_cache_loc))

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
        if forward_batch.forward_mode.is_extend():
            self.recirc.refresh(len(self.model.layers))
        if not self.recirc.enabled:
            return super().forward(
                input_ids, positions, forward_batch, input_embeds, **kwargs
            )
        if (
            forward_batch.forward_mode.is_extend()
            and self.recirc.recirculates_prefill
        ):
            return self._forward_recirculated_prefill(
                input_ids, positions, forward_batch, input_embeds
            )
        return self._forward_one_row_per_sequence(
            input_ids, positions, forward_batch, input_embeds
        )

    def _forward_one_row_per_sequence(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ):
        """Decode (and non-recirculated prefill): pass 2 for `t-1`, then pass 1."""
        cfg = self.recirc
        snaps = self._snaps()
        is_decode = forward_batch.forward_mode.is_decode()

        if is_decode:
            live = snaps.valid[forward_batch.req_pool_indices]
            if bool(live.all()):
                pass2 = self._pass2_batch(forward_batch)
                rows = forward_batch.req_pool_indices
                # Attention metadata is planned per forward, so pass 2 needs its
                # own plan and pass 1 needs the original restored afterwards.
                backend = get_attn_backend()
                backend.init_forward_metadata(pass2)
                self._pass2(
                    pass2, snaps.hidden[rows], snaps.residual[rows], snaps.source[rows]
                )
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
        if is_decode or cfg.snapshot_last_prompt_token:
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

    def _walk_fused(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_cpu: Optional[torch.Tensor],
        z_hidden: torch.Tensor,
        z_residual: torch.Tensor,
        finals: torch.Tensor,
    ):
        """One two-row extend forward per prompt token instead of two one-row ones.

        Row 0 is token ``t-1`` (pass 2, rewriting the slot it already owns), row 1
        is token ``t`` (pass 1).  The extend kernel's ordinary causal mask over
        the current chunk is already exactly right -- row 0 sees the prefix and
        itself, row 1 additionally sees row 0 -- so no custom mask is needed, and
        row 1 reads row 0's refined K/V straight out of the chunk rather than out
        of the cache.  The order is forced by that mask and cannot be swapped.

        What this gives up is the bit-exact rewrite: the kernel splits a token's
        history between the cached prefix and the current chunk, and that split
        is not the same on the step that first computes a token as on the step
        that rewrites it, so the two evaluations round differently.
        """
        cfg = self.recirc
        backend = get_attn_backend()
        num_layers = len(self.model.layers)
        n = positions.shape[0]
        # Pre-built so each step's batch is a slice rather than one of several
        # thousand one-element allocations on the critical path.
        prefix_lens = torch.arange(
            n,
            dtype=forward_batch.extend_prefix_lens.dtype,
            device=positions.device,
        )
        row_counts = torch.arange(
            3,
            dtype=forward_batch.extend_seq_lens.dtype,
            device=positions.device,
        )
        start_loc = torch.zeros(
            1,
            dtype=forward_batch.extend_start_loc.dtype,
            device=positions.device,
        )

        source = None
        for t in range(n):
            batch = self._prompt_window_batch(
                forward_batch,
                positions,
                kv_lens,
                kv_lens_cpu,
                prefix_lens,
                row_counts,
                start_loc,
                max(t - 1, 0),
                t + 1,
            )
            backend.init_forward_metadata(batch)
            if t == 0:
                # No predecessor to recirculate, so this step is one plain row.
                hidden = z_hidden[0:1].clone()
                residual = z_residual[0:1].clone()
                before = None
            else:
                delta = self._mix_delta(
                    z_hidden[t - 1 : t], z_residual[t - 1 : t], source
                )
                hidden = torch.cat((z_hidden[t - 1 : t], z_hidden[t : t + 1]))
                residual = torch.cat(
                    (z_residual[t - 1 : t] + delta, z_residual[t : t + 1])
                )
                before = (
                    self._read_kv(batch.out_cache_loc[:1])
                    if cfg.debug_kv
                    else None
                )
            hidden, residual, captured = self._run_layers(
                cfg.dest + 1,
                num_layers,
                hidden,
                residual,
                batch.positions,
                batch,
                capture=(cfg.source,),
            )
            if before is not None:
                self._note_kv(self._kv_delta(before, batch.out_cache_loc[:1]))
            out, _ = self.model.norm(hidden, residual)
            finals[t : t + 1] = out[-1:]
            h_s, r_s = captured[cfg.source]
            source = (h_s if r_s is None else h_s + r_s)[-1:]

        return z_hidden[n - 1 : n], z_residual[n - 1 : n], source

    def _forward_recirculated_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ):
        """Walk the prompt one token at a time, recirculating as decode does.

        Layers ``0..dest`` are never rewritten by pass 2, so under
        ``batched_lower`` and ``fused`` they are computed for the whole prompt in
        one extend pass -- bit-identical to the stock engine -- and only layers
        ``dest+1..L-1`` are walked.  ``sequential`` walks every layer instead and
        exists as the simpler reference for that shortcut.  ``fused`` then walks
        with one two-row forward per token rather than two one-row ones; see
        ``_walk_fused``.
        """
        cfg = self.recirc
        snaps = self._snaps()
        backend = get_attn_backend()
        num_layers = len(self.model.layers)

        if forward_batch.batch_size != 1:
            raise NotImplementedError(
                "recirculated prefill walks one request at a time; run with "
                "--max-running-requests 1"
            )
        prefix = forward_batch.extend_prefix_lens_cpu
        if prefix is not None and any(int(p) != 0 for p in prefix):
            # A cached or previously-chunked prefix was written by some other
            # forward, so this walk cannot own the whole history it refines.
            raise NotImplementedError(
                "recirculated prefill needs the whole prompt in one uncached "
                "chunk; run with --disable-radix-cache and "
                "--chunked-prefill-size -1"
            )

        embeds = (
            self.model.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        n = embeds.shape[0]
        kv_lens = (positions + 1).to(forward_batch.seq_lens.dtype)
        kv_lens_cpu = (
            None
            if forward_batch.seq_lens_cpu is None
            else torch.arange(1, n + 1, dtype=forward_batch.seq_lens_cpu.dtype)
        )

        batched_lower = cfg.prefill == PREFILL_BATCHED_LOWER
        fused = cfg.prefill == PREFILL_FUSED
        if batched_lower or fused:
            _, _, captured = self._run_layers(
                0,
                cfg.dest + 1,
                embeds,
                None,
                positions,
                forward_batch,
                capture=(cfg.dest,),
            )
            z_hidden, z_residual = captured[cfg.dest]

        finals = torch.empty_like(embeds)
        if fused:
            prev = self._walk_fused(
                forward_batch,
                positions,
                kv_lens,
                kv_lens_cpu,
                z_hidden,
                z_residual,
                finals,
            )
        else:
            prev = None
            for t in range(n):
                if prev is not None:
                    pass2 = self._prompt_token_batch(
                        forward_batch, positions, t - 1, kv_lens, kv_lens_cpu
                    )
                    backend.init_forward_metadata(pass2)
                    self._pass2(pass2, *prev)

                pass1 = self._prompt_token_batch(
                    forward_batch, positions, t, kv_lens, kv_lens_cpu
                )
                backend.init_forward_metadata(pass1)
                if batched_lower:
                    dest_pair = (
                        z_hidden[t : t + 1].clone(),
                        z_residual[t : t + 1].clone(),
                    )
                    hidden, residual, captured = self._run_layers(
                        cfg.dest + 1,
                        num_layers,
                        dest_pair[0].clone(),
                        dest_pair[1].clone(),
                        pass1.positions,
                        pass1,
                        capture=(cfg.source,),
                    )
                else:
                    hidden, residual, captured = self._run_layers(
                        0,
                        num_layers,
                        embeds[t : t + 1].clone(),
                        None,
                        pass1.positions,
                        pass1,
                        capture=(cfg.dest, cfg.source),
                    )
                    h_d, r_d = captured[cfg.dest]
                    dest_pair = (h_d, torch.zeros_like(h_d) if r_d is None else r_d)
                out, _ = self.model.norm(hidden, residual)
                finals[t : t + 1] = out
                h_s, r_s = captured[cfg.source]
                prev = (
                    dest_pair[0],
                    dest_pair[1],
                    h_s if r_s is None else h_s + r_s,
                )

        # The first decode step's pass 2 recomputes the last prompt token as a
        # single decode row.  Under the one-row walks pass 1 wrote it from an
        # identical decode row, so there is no prefill/decode kernel seam left to
        # cross; under ``fused`` it came out of a two-row extend, so that seam is
        # back for exactly one token.
        snaps.store(forward_batch.req_pool_indices, *prev)
        backend.init_forward_metadata(forward_batch)

        return self.logits_processor(
            input_ids, finals, self.model.embed_tokens, forward_batch, None
        )


EntryClass = Gemma3RecirculationForCausalLM
