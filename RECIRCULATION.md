# Recirculation in sglang

Recirculation is an inference-time change with no new weights.  Pick a
destination layer `d` and a source layer `s > d`.  For each decoded token `t`:

* **pass 2** re-runs layers `d+1..L-1` for the *previous* token `t-1`, starting
  from a residual stream in which a fraction `alpha` of token `t-1`'s layer-`s`
  activation has been mixed into its layer-`d` value.  The K/V this produces
  **overwrites** the cache slot already holding token `t-1`.
* **pass 1** then runs the full stack for token `t` and emits the logits.  Above
  layer `d` it attends to the refined K/V of every earlier token.

The refined K/V is the only channel through which recirculation changes the
output.

## Why two single-row forwards, not one fused two-row step

Pass 2 must complete before pass 1, because pass 1 has to read the K/V that pass
2 writes.  Given that ordering, neither pass ever needs more than one query row
per sequence, so the whole thing fits sglang's ordinary decode shape and needs
none of the multi-token machinery:

| | pass 2 | pass 1 |
| --- | --- | --- |
| layers | `d+1 .. L-1` | `0 .. L-1` |
| `positions` | `t-1` | `t` |
| `seq_lens` | `t` (token `t` is not written yet, so it cannot be attended) | `t+1` |
| `out_cache_loc` | the **existing** slot of `t-1`, read from `req_to_token` | the new slot for `t` |
| logits | discarded | used |

A fused two-row step would have to change query width in the middle of the
stack, which sglang cannot do: attention metadata is planned once per forward,
`out_cache_loc` is one tensor for all layers, and Gemma3's RoPE is computed once
from `positions`.  It would also need `TARGET_VERIFY` and a custom mask.  Fusing
is a later optimisation, worth roughly one kernel-launch wave per step; it is not
needed for correctness.

## Why overwriting a used KV slot is safe here

`MHATokenToKVPool.set_kv_buffer` is a scatter by token index
(`k_cache[indices] = k`) with no "slot must be unused" check, so writing to an
already-populated index simply replaces that token's K/V.  Pass 2 must reuse the
index already recorded in `req_to_token[req, t-1]`; allocating a fresh slot would
leave the page table pointing at the stale one.

Two ordering facts make this work:

* on the torch_native, triton and flashinfer-**paged** paths `set_kv_buffer` runs
  *before* attention inside the same layer call, so within pass 1 the refined
  `t-1` entry is already visible;
* pass 2 runs with `seq_lens = t`, so it cannot see token `t`'s slot, which at
  that moment holds the previous step's data.

FlashInfer's *ragged* extend path stores K/V after attending, so the prototype
avoids it.

## Prefix sharing must be off

Overwriting `t-1`'s K/V mutates history.  If the radix cache has that slot shared
with another request, the mutation is visible to it.  Run the prototype with
`--disable-radix-cache`.  Making the two compatible means treating recirculated
K/V as request-private, which is future work.

## Prefill

Recirculation is inherently sequential -- pass 2 of `t-1` precedes pass 1 of `t` --
so a recirculated prefill cannot be one batched matmul over the prompt and is
much slower than a normal prefill.  The prototype therefore prefills normally and
recirculates only during decode, snapshotting the residual stream of each
sequence's last prompt token so the first decode step has something to recirculate.

This makes the sglang numbers differ from `recirc/gemma3.py`, which recirculates
from the first token.  The parity test below sidesteps that by using a
single-token prompt, after which the two are doing exactly the same thing.

## Parity test

With a one-token prompt, HuggingFace and sglang must agree token by token:

1. run `recirc/gemma3.py` on a 1-token prompt, greedy, N steps, recording each
   step's log-probabilities;
2. run sglang with the same `(s, d, alpha)`, `--disable-radix-cache`,
   `--disable-cuda-graph`, `--attention-backend triton`, and
   `return_logprob=True`;
3. require the same token ids and log-probs within bf16 tolerance.

Then repeat with `alpha=0`, which must reproduce the *unmodified* sglang engine
exactly -- the strongest check, since pass 2 is then a pure recomputation and any
error in slot indexing, positions or masking shows up as a mismatch.

## Status

Implemented: `python/sglang/srt/models/gemma3_recirculation.py`
(`Gemma3RecirculationForCausalLM`), configured by environment variables
`SGLANG_RECIRC_{SOURCE,DEST,ALPHA,SCHEME}`.

Not yet done: CUDA-graph capture of the two-pass step (needs eager mode for now),
recirculated prefill, radix-cache compatibility, Gemma4 (whose K/V sharing means
only `dest < 14` can have any effect at all), and throughput measurement.
