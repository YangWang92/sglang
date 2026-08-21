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

## Why two single-row forwards for decode

Pass 2 must complete before pass 1, because pass 1 has to read the K/V that pass
2 writes.  In decode that forces two separate forwards: neither pass ever needs
more than one query row per sequence, so the whole thing fits sglang's ordinary
decode shape and needs none of the multi-token machinery:

| | pass 2 | pass 1 |
| --- | --- | --- |
| layers | `d+1 .. L-1` | `0 .. L-1` |
| `positions` | `t-1` | `t` |
| `seq_lens` | `t` (token `t` is not written yet, so it cannot be attended) | `t+1` |
| `out_cache_loc` | the **existing** slot of `t-1`, read from `req_to_token` | the new slot for `t` |
| logits | discarded | used |

A fused two-row *decode* step would have to change query width in the middle of
the stack, which sglang cannot do: attention metadata is planned once per
forward, `out_cache_loc` is one tensor for all layers, and Gemma3's RoPE is
computed once from `positions`.  Prefill is different -- see below.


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
so a recirculated prompt cannot be one batched matmul.  It is, however, nothing
more than the decode step above, aimed at a prompt token instead of a freshly
sampled one, so the prompt is walked one token at a time using exactly the same
two single-row passes:

| | pass 2 | pass 1 |
| --- | --- | --- |
| target | token `t-1` | token `t` |
| `positions` | `t-1` | `t` |
| `seq_lens` | `t` | `t+1` |
| `out_cache_loc` | the slot of `t-1` | the slot of `t` |

Prompt slots need no allocation: the scheduler fills `req_to_token[req, 0:T]`
before the forward runs, so `out_cache_loc[t]` is already the slot token `t` owns
and pass 2 can simply address it again.

One helper builds both passes from a token index alone, which is the point rather
than a convenience: pass 2 of token `t-1` reconstructs *precisely* the batch pass 1
of `t-1` ran with -- same position, same `seq_lens`, same slot, same kernel, and,
because every earlier rewrite was itself exact, the same K/V to attend to.  At
`alpha=0` the rewrite is therefore bit-identical rather than merely close, which
is what the instrumentation below confirms.

The prompt's last token is snapshotted for the first decode step as before, but
now it was written by a single-row decode pass rather than by a wide batched
extend, so the prefill/decode kernel seam that made `SGLANG_RECIRC_FROM_PREFILL`
inexact simply is not there any more: the first decode step's rewrite is exact too.

### Layers below the destination stay batched

Pass 2 only ever rewrites layers `d+1..L-1`; the K/V of layers `0..d` is written
once by pass 1 and never refined.  Those layers can therefore be computed for the
whole prompt in one ordinary extend pass and only the upper part walked, which is
what `SGLANG_RECIRC_PREFILL` selects:

* `batched_lower` (**the default**) -- layers `0..d` batched, `d+1..L-1`
  walked as two one-row decode forwards per token.  This is the same split as
  `_prefill_lower` in `recirc/gemma3.py`, and it leaves layers `0..d`
  bit-identical to the stock engine.  The one-window numbers in Prefill
  verification use this strategy.
* `fused` -- same batched lower stack, then one two-row *extend* forward per
  prompt token instead of two one-row decode forwards.  About 2x the walking
  rate; gives up the bit-exact rewrite (see below).
* `sequential` -- every layer walked, one token at a time.  Simpler, and the
  reference against which the shortcut was checked; 7% slower at `d=4`, and it
  pushes layers `0..d` through the decode kernel as well.
* `off` -- the earlier behaviour: prefill normally, recirculate from the first
  decode step.

### What a recirculated prefill requires

The walk rewrites history, so it has to own all of it: the whole prompt in one
uncached chunk (`--disable-radix-cache`, `--chunked-prefill-size -1`).  A
non-zero prefix is rejected unless every request is a one-token chunk, which
is the scheduler doing the walk for us and is handled as decode.  Prompts in
one batch must be equal length.  Sliding-window layers need no special
handling -- the backend re-derives the window from `seq_lens` at each
metadata plan, and the layer's own `is_sliding` flag still picks the local
RoPE -- and the first token, having no predecessor, simply skips pass 2.

## Fused two-row prefill

During prefill a fused step *is* possible, unlike in decode.  A two-row extend
batch with `extend_seq_lens=2` and prefix `t-1` already has the causal mask the
two passes need: row 0 is token `t-1` (pass 2, rewriting the slot it already
owns), row 1 is token `t` (pass 1).  Row 1 reads row 0's refined K/V out of the
current chunk rather than out of the cache, so no custom mask and no
`TARGET_VERIFY` are required.  Layers `0..dest` stay in the one batched extend
that `batched_lower` already uses.

What this gives up is the bit-exact rewrite.  The extend kernel splits a
token's history between the cached prefix and the current chunk, and that split
is not the same on the step that first computes a token as on the step that
rewrites it, so the two evaluations round differently even at `alpha=0`.  The
one-row walks keep the rewrite exact because both evaluations use the same
decode kernel and the same `seq_lens`.  Quality is judged on aggregate
perplexity either way.

`SGLANG_RECIRC_PREFILL=fused` selects this.  `batched_lower` remains the
default and the strategy the verification tables use.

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

## Verification results

Measured on `gemma-3-1b-pt`, triton backend, bf16, greedy, 16 new tokens
(`scripts/sglang_parity.py` in the Recirculation repo):

| run | sum logprob | max per-token abs diff vs stock engine |
| --- | --- | --- |
| stock `Gemma3ForCausalLM` | -20.904766 | -- |
| `alpha=0`, recirculating from the first decode step only | **-20.904766** | **0.0** |
| `alpha=0`, also recirculating the last prompt token | -21.368195 | 2.16 |
| `alpha=0.16` | -20.796144 | 0.18 |

The second row is the check that matters: with `alpha=0` pass 2 is a pure
recomputation, so reproducing the unmodified engine *bit for bit* over every
token exercises the slot overwrite, the positions, the masks and the
metadata replan at once.

Instrumenting the rewrite itself (`SGLANG_RECIRC_DEBUG_KV=1`) shows how the
third row arises.  The relative change pass 2 makes to the K it overwrites, at
`alpha=0`:

| pass-2 step | rewrites a token last written by | relative K change |
| --- | --- | --- |
| 1 | the batched prefill (extend kernel) | 7.6e-3 |
| 2, 3, 4 | a single-row decode pass | **0.0** |

So the rewrite is exact whenever it recomputes through the same kernel, and
differs at bf16 rounding scale across the prefill/decode kernel boundary.  That
tiny difference is enough to flip a greedy token, after which the two
continuations diverge and per-token differences stop being comparable -- which is
what the 2.16 above really measures.  Two consequences:

* recirculating the last prompt token is left off for that test
  (`SGLANG_RECIRC_FROM_PREFILL=0`), and only matters at all when the prompt itself
  is not recirculated -- a recirculated prefill writes that token from a decode
  row, so there is no seam to cross;
* token-level parity across different kernel paths is not attainable in bf16, so
  quality must be judged on aggregate perplexity over many tokens, as the
  HuggingFace sweeps do, not on individual continuations.

For the same reason pass 2 re-enters layer `dest+1` with the *pair*
(`hidden`, `residual`) that pass 1 left, pushing the whole perturbation into the
residual half.  Re-entering with a pre-summed tensor takes Gemma3's plain-norm
path instead of its fused add-norm path; that alone cost exact parity at
`alpha=0` (the earlier version differed by ~1.2e-2 relative on every rewrite).

## Prefill verification

All prefill numbers below: `gemma-3-1b-pt`, bf16, triton backend, `dest=4`,
`source=11`, `scheme=convex_ratio`, one 1024-token arXiv window from
`data_cache/arxiv__train__1024__2__4734481c__doc__512.pt` fed to the engine as
raw `input_ids`, scored with `return_logprob=True, logprob_start_len=0`, which
yields 1023 predicted tokens -- exactly the quantity `recirc/gemma3.py` returns.
Harnesses: `scripts/sglang_parity.py`, `scripts/compare_logprobs.py` and
`scripts/hf_window_nll.py` in the Recirculation repo.

### The rewrite is exact at alpha=0

`SGLANG_RECIRC_DEBUG_KV=1` measures what pass 2 actually does to the K it
overwrites, which separates "rounding" from "wrong slot": a bad slot index,
position or mask gives an O(1) change even at `alpha=0`.  On a 32-token prompt:

| `alpha` | pass-2 rewrites instrumented | max relative K change |
| --- | --- | --- |
| 0 | 32 (31 prompt tokens + the first decode step) | **0.000e+00 on every one** |
| 0.16 | 32 | 1.1e-1 .. 3.8e-1 |

Exactly zero, thirty-two times over, is the strongest single statement available
about the walk: the positions, the `seq_lens`, the sliding-window masks, the slot
indices and the two metadata plans per token must all be right, and the previous
rewrites must have been exact too, or the recomputation would not land on the same
bits.  It also settles the seam noted for decode: step 32 is the *first decode
step*, and it is now exact as well, where with an ordinary prefill it changed K by
7.6e-3.

### Prompt log-probabilities against the stock engine

Window 0, 1023 scored tokens.  `identical` counts tokens whose reported
log-probability is bit-for-bit equal to the stock engine's.

| prefill | mean NLL | ppl | delta mean NLL | max per-token delta | identical |
| --- | --- | --- | --- | --- | --- |
| stock `Gemma3ForCausalLM` | 2.345830 | 10.4419 | -- | -- | -- |
| `off`, `alpha=0` | 2.345830 | 10.4419 | **0.0** | **0.0** | **1023 / 1023** |
| `sequential`, `alpha=0` | 2.344193 | 10.4249 | -1.64e-3 | 2.4e-1 | 1 / 1023 |
| `batched_lower`, `alpha=0` | 2.344624 | 10.4294 | -1.21e-3 | 1.8e-1 | 0 / 1023 |
| `sequential`, `alpha=0.16` | 2.368440 | 10.6807 | +2.26e-2 | 2.0 | 0 / 1023 |
| `batched_lower`, `alpha=0.16` | 2.369370 | 10.6907 | +2.35e-2 | 1.9 | 0 / 1023 |

The second row is a real check and it passes exactly: with `prefill=off` the
prompt is an ordinary batched extend forward, so the reimplemented layer loop,
the residual-pair capture and the snapshot store together change nothing at all.
Any difference there would have been a bug in the plumbing rather than in
recirculation.

A recirculated prompt is *not* bit-exact against the stock engine, and cannot be.
Above the destination layer the walk asks for attention with one query row and a
`seq_lens`-long K/V index list, which dispatches the **decode** kernel: a
split-KV reduction whose partial results are merged by log-sum-exp.  The stock
prefill asks for the same numbers with 1024 query rows and dispatches the
**extend** kernel, which is ragged and two-stage -- prefix from the paged cache,
current chunk from the freshly computed K/V, then merged.  Different tiling,
different reduction order, therefore different bf16 rounding, and the difference
compounds through 21 layers and 1024 positions.  This is the same
extend-versus-decode boundary the decode experiments found at the last prompt
token, now applied to every token; `1.2e-3` nats per token is its size on this
window.  `sequential` differs slightly more (`1.6e-3`) because it pushes layers
`0..dest` through the decode kernel as well, while `batched_lower` leaves them
bit-identical.

That the two walking strategies land within `4e-4` nats of each other is the
check that batching layers `0..dest` is a legitimate shortcut and not a change of
model.

The `alpha=0` walk is *better* than the batched prefill by 1.2e-3 nats here, not
worse, and the HuggingFace reference shows the same thing at the same size:
its own `alpha=0` sequential control scores 2.343579 against 2.345371 for its
parallel forward, i.e. -1.8e-3.  Sequentialising the upper stack is mildly
favourable in bf16 on this window, in both implementations independently.  That is
why the sweeps quote recirculation against the sequential `alpha=0` control and
not only against the parallel baseline.

### Against the HuggingFace reference

Same token ids, `recirc/gemma3.py` in sequential mode (`token_nll`) versus
sglang's `batched_lower` prefill.  Both are bf16 but share no kernel: HF uses
`scaled_dot_product_attention` and eager RMSNorm, sglang uses triton attention and
a fused add-RMSNorm.

| window | run | HF reference | sglang | delta (nats) | delta % | max per-token |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `alpha=0.16` | 2.366233 | 2.369370 | +3.14e-3 | +0.13% | 5.7e-1 |
| 0 | `alpha=0` | 2.343579 | 2.344624 | +1.05e-3 | +0.04% | 8.7e-1 |
| 0 | *no recirculation* | 2.345371 | 2.345830 | +4.6e-4 | +0.02% | 8.1e-1 |
| 1 | `alpha=0.16` | 2.577203 | 2.585072 | +7.87e-3 | +0.31% | 6.7e-1 |
| 1 | `alpha=0` | 2.661882 | 2.665381 | +3.50e-3 | +0.13% | 6.1e-1 |
| 2 | `alpha=0.16` | 2.188406 | 2.189786 | +1.38e-3 | +0.06% | 8.3e-1 |
| 2 | `alpha=0` | 2.166351 | 2.165696 | -6.55e-4 | -0.03% | 2.0e-1 |

The third row is the calibration that makes the others readable: with *no*
recirculation anywhere, sglang's stock engine and HuggingFace's ordinary forward
already differ by 4.6e-4 nats per token in the mean and by 0.81 nats on the worst
single token.  The recirculated runs differ by 1e-3 to 8e-3 in the mean and by at
most 0.87 on a single token -- the same order as the disagreement the two
implementations have before recirculation is switched on.  Per-token agreement
finer than that is not available in bf16: a token whose top logits nearly tie
moves by O(1) nats under any rounding difference, which is exactly why quality is
judged on aggregate perplexity.

What must agree, and does, is the *effect* of recirculation, which is the
difference between the two alphas within each implementation:

| window | HF effect | sglang effect | agreement |
| --- | --- | --- | --- |
| 0 | +0.02265 | +0.02475 | 9% of the effect |
| 1 | **-0.08468** | **-0.08031** | 5% of the effect |
| 2 | +0.02206 | +0.02409 | 9% of the effect |

Both implementations agree on the sign on all three windows, including window 1
where recirculation helps substantially and windows 0 and 2 where it hurts, and on
the size to within 5-9%.  Per-window variance of this magnitude around a +6%
average perplexity reduction is expected: the tuned configuration was selected on
484 windows, not on three.

## Prefill cost

Same 1024-token prompt, `max_new_tokens=1`, best of three requests, measured
inside one process so the two rows share their conditions.  The machine was
running four unrelated jobs throughout, so treat the absolute rates as a floor
and the ratio as the number of interest.

| 1024-token prompt | s | prompt tok/s | vs batched prefill |
| --- | --- | --- | --- |
| `prefill=off` (an ordinary batched extend) | 0.110 | 9309 | 1.00x |
| `batched_lower`, `alpha=0.16` | 59.8 | 17.1 | **543x slower** |
| `sequential`, `alpha=0.16` | 64.1 | 16.0 | 583x slower |
| `fused`, `alpha=0.16` | 29.8 | **34.4** | **271x slower** |
| `fused`, `alpha=0` | 33.0 | 31.0 | 300x slower |

The stock engine, in its own process, prefills the same prompt in 0.115 s (8908
tok/s), which is the same number and confirms the in-process baseline.

543x looks alarming and is not really a surprise: the walk performs 47 layer
evaluations per token -- the 21 above the destination twice, plus the 5 below it
once -- against the batched prefill's 26, so only 1.8x of it is arithmetic.  The
other ~300x is batch size 1.  A batched
prefill saturates the GPU with one wide GEMM per layer; the walk issues 2048
single-row forwards, each one launch-bound and each one re-planning attention
metadata twice.  The per-token rate makes this concrete: 17.1 tok/s of walking
against 13.7 tok/s of recirculated *decode* measured earlier -- the walk simply
runs at decode speed, which is what it is, and slightly faster because pass 1
skips the five batched layers below the destination.

Batching layers `0..dest` buys 7%, close to the 5/47 = 11% of layer evaluations it
removes.  Fusing the two passes halves the remaining launches and metadata
plans and lands at 34.4 tok/s -- 2.0x `batched_lower`, still 271x a stock
batched prefill.  The leftover at B=1 is still 1024 two-row forwards, each
one launch-bound; that is what multi-request batching removes.

Fused times above are one 1024-token arXiv window (window 0); windows 1 and 2
at `alpha=0.16` were 32.5 and 33.7 tok/s.  `alpha=0` is a few tok/s slower
because the mix is a no-op but the two-row forward still runs.

## Engine perplexity, 48 windows

Same arXiv cache, first 48 windows, 1023 scored tokens each.  sglang baseline
is `prefill=off, alpha=0` (bit-identical to the stock engine); HuggingFace
baseline is the ordinary parallel forward.  Recirculation is
`dest=4, source=11, alpha=0.16, scheme=convex_ratio`.

| | baseline ppl | recirc ppl | reduction | 95% paired CI | wins |
| --- | --- | --- | --- | --- | --- |
| HuggingFace | 16.0485 | 15.0405 | **+6.28%** | [3.73, 8.93] | -- |
| sglang `batched_lower` | 16.0474 | 15.0381 | **+6.29%** | [3.74, 8.97] | -- |

Paired difference HF − sglang: **−0.008%**, CI [−0.14, +0.12].  The engine
reproduces the HuggingFace effect to well inside window noise.  The fused
strategy was not the arm on this 48-window run -- `batched_lower` is the
verified default -- but three fused windows at `alpha=0.16` already agreed
with `batched_lower` on the *effect* of recirculation to the same order as
the two implementations agree with each other.

## Decode cost

`gemma-3-1b-pt`, one request, 256 new tokens, triton backend, eager (CUDA graphs
are off for both sides, so the absolute rates are well below a normal sglang
deployment; the ratio is the meaningful number):

| | tok/s | vs stock |
| --- | --- | --- |
| stock engine | 27.6 | 1.00x |
| recirculation, dest=4 source=11 | 13.7 | **2.02x slower** |

Pass 2 re-runs 21 of the 26 layers, so the floor for this destination is
47/26 = 1.81x.  At B=1 the extra 12% was the per-step metadata replan; once
several requests share that replan the ratio sits on the floor (1.80x at
B=1 in the batching sweep below, 1.84x at B=16).  dest=4 is the most
expensive useful setting -- cost falls as the destination deepens, while the
quality gain also falls, so the trade-off is tunable.  Capturing the
two-pass step in a CUDA graph is the remaining single-request win.

## Multi-request batching

Decode already had one query row per sequence.  The only change is that pass
2 is no longer all-or-nothing: it runs on the sub-batch of sequences whose
snapshot is valid (they have a token `t-1`), and pass 1 still runs on
everyone.  Snapshots stay keyed by `req_pool_index`.

Prefill advances B equal-length windows together.  Each step is a B-row
1-token chunk -- the same shape the scheduler would assemble if it chunked
one token per request -- or, under `fused`, a B-request 2-token extend.
Layers `0..dest` stay one batched extend across all B prompts.

`alpha=0`, `fused`, four 64-token arXiv windows: a B=4 forward matched four
B=1 forwards to max |dNLL| = 1.5e-2 (bf16; the known extend/decode seam),
and the four windows took the same wall time as one (1.87 s vs 1.84 s).

Throughput, 256-token windows, `fused` `alpha=0`, dest=4, eager triton,
GPU 3, best of two.  Decode generates 64 new tokens from an 8-token prefix
so prefill is not on the clock.

| B | recirc prefill | stock prefill | recirc decode | stock decode |
| --- | --- | --- | --- | --- |
| 1 | 37.4 | 3628 | 16.5 | 29.7 |
| 4 | 148.1 | 13954 | 63.3 | 115.3 |
| 8 | 293.8 | 27836 | 125.8 | 233.8 |
| 16 | **585.2** | 40996 | **250.3** | 460.8 |

Prefill 15.6x and decode 15.2x from B=1 to B=16 -- essentially linear.
Decode vs stock is 1.80-1.84x, the arithmetic floor.  Prefill vs stock is
still 70-97x because stock is one wide GEMM; B only amortises the walk's
launches, it does not make the walk a GEMM.

TP=2 on `gemma-3-1b-pt` was not run: only GPU 3 was free (27B held 0-2;
GPU 4 had 31 GiB occupied and no process).  sglang refused
`CUDA_VISIBLE_DEVICES=3,4` at the TP memory-balance check.

## Status

Implemented: `python/sglang/srt/models/gemma3_recirculation.py`
(`Gemma3RecirculationForCausalLM`), configured by environment variables
`SGLANG_RECIRC_{SOURCE,DEST,ALPHA,SCHEME,PREFILL,FROM_PREFILL,DEBUG_KV}`.
`SGLANG_RECIRC_CONFIG` may name a JSON file re-read at every prefill, which lets
one process sweep configurations; loading the checkpoint took twenty minutes on a
contended machine, so this is what made the verification above affordable.

Prefill strategies: `off`, `sequential`, `batched_lower` (default), `fused`.

Multi-request batching is in: decode sub-batches pass 2, prefill walks B
equal-length prompts together.  At B=16, fused prefill is 585 tok/s and
decode is 250 tok/s (1.84x stock, the arithmetic floor).

Not yet done: CUDA-graph capture of the two-pass decode step, recirculating
a radix-cached or unequal-length / wide-chunked prompt, TP (blocked on a
second free GPU), and Gemma4 (whose K/V sharing means only `dest < 14` can
have any effect at all).
