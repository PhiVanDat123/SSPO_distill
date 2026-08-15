# SSPO → TRL v1 Port: Scoping Document

**Goal**: replace the in-training-loop HF `generate()` (the SSPO bottleneck) with TRL v1's
colocated vLLM engine, so every future SSPO run gets 3–5× faster online generation without
changing the method's math.

**Baseline being ported**: the current LLaMA-Factory fork (`src_sspo/`), as run on 2026-08-14
(student `vukien2301/qwen3-1.7b-deita-sft-student`, teacher `vukien2301/qwen3-8b-ultrafeedback-dpo-teacher`,
config `examples/train/qwen3_pair/sspo_qwen3_8b_to_1p7b.yaml`, measured 24.2s/step on 4×H200).

---

## 1. Why this is now feasible

Two ecosystem changes since this fork was built (trl 0.9.6, mid-2024):

1. **TRL v1.x ships `VLLMGeneration`** (`trl/generation/vllm_generation.py`) — a *reusable*
   component that owns the entire hard part: colocated vLLM engine init
   (`distributed_executor_backend="external_launcher"`), per-step weight sync
   (`sync_weights()`, with DDP/FSDP/DeepSpeed/PEFT handling via
   `load_weights([(name, param)])` on the colocated engine), sleep mode
   (`llm.sleep(level=2)` after generation, `wake_up(tags=["weights"|"kv_cache"])` before),
   and cross-rank prompt gather/slice. We do not subclass GRPO — we instantiate this class
   directly inside a custom trainer.
2. **vLLM's transformers modeling backend** (`model_impl="transformers"`) removes any
   architecture-support question — anything transformers-compatible runs in vLLM at
   near-native speed (relevant if we move to exotic students later; Qwen3 has native
   vLLM support anyway).

TRL's own vLLM-backed trainers (GRPO, RLOO, OnlineDPO, NashMD, XPO) prove the pattern in
production. SSPO doesn't match any of them exactly (mixed offline-labeled + online-unlabeled
batches), so we write `SSPOTrainer` but reuse their plumbing.

## 2. SSPO component inventory and porting disposition

| # | Component | Where it lives today (`src_sspo/llamafactory/`) | Port action |
|---|-----------|--------------------------------------------------|-------------|
| 1 | Mixed labeled/unlabeled dataset + 3-way collator (`num_chosen/num_rejected/num_unlabeled`) | `data/collator.py:191-257`, `data/processors/pairwise.py` | Rewrite small: plain `Dataset` over the existing `ultra_combined_fb*.json` (keep preprocessing as-is) + a ~80-line collator |
| 2 | SimPO-base labeled preference loss | `train/dpo/trainer.py:200` (`simpo_loss`) | Port verbatim (pure tensor code) |
| 3 | Fixed teacher scorer: seq-logps on labeled pairs → EMA-normalized threshold → u-loss with prior | `train/dpo/trainer.py:375-474` (`sspo_loss`) | Port verbatim; teacher = plain HF model, `eval()`, bf16, replicated per rank |
| 4 | **Online generation** of unlabeled completions (greedy, `max_new_tokens=128`) | `train/dpo/trainer.py:298-372` (HF `generate` via `unwrap_model_for_generation`) | **Replace with `VLLMGeneration.generate()`** — this is the whole point |
| 5 | Student forward on generated seqs (grad-bearing logps) | same method, line 358 | Unchanged — must stay a training-side forward (vLLM logprobs carry no grad) |
| 6 | SRKL distillation vs teacher logits on generated seqs | `train/dpo/trainer.py:248-296` (`_compute_generated_srkl`) | Port verbatim (teacher forward + log-mix + reverse KL) |
| 7 | Gamma scheduler (1.0 → n_L/(n_L+n_U), exp decay) | `train/dpo/trainer.py:389` | Trivial |

Everything except #4 is engine-agnostic tensor code. The port is mostly *relocation*, not
*reinvention*.

## 3. Target architecture

New standalone package (do **not** fork LLaMA-Factory again):

```
sspo_trl/
  config.py    # SSPOConfig(TrainingArguments): sspo_* fields + vllm_* fields
  data.py      # dataset over ultra_combined json + SSPOCollator
  trainer.py   # SSPOTrainer(transformers.Trainer)
  losses.py    # simpo_loss, sspo_loss, srkl — ported verbatim, unit-tested
train_sspo.py  # entry point
tests/
  test_loss_parity.py   # golden tests vs the old fork (see §6)
```

`SSPOTrainer.training_step` sketch:

```python
# once, in __init__:
self.vllm = VLLMGeneration(model=self.model, accelerator=self.accelerator,
                           processing_class=tokenizer, mode="colocate",
                           gpu_memory_utilization=0.2, enable_sleep_mode=True,
                           tensor_parallel_size=1)

# per step, unlabeled prompts only:
#   (wake_up + sync_weights happen inside generate() when sleeping)
prompt_ids, completion_ids, _, _ = self.vllm.generate(prompts, num_generations=1)
# greedy parity with today's run: temperature=0
# then exactly as today: student forward on prompt+completion (grads),
# teacher forward (no grad) for SRKL, labeled forward, sspo_loss(...)
```

Carry-over lessons from this week's debugging (all still apply in the new stack):
`ddp_broadcast_buffers=False`, guard zero-labeled-row micro-batches before any forward,
finite `ddp_timeout`, non-reentrant checkpointing if checkpointing is enabled.

## 4. GPU / memory layout (4×H200, colocate)

Per GPU: student train state ~27GB + frozen teacher ~16GB + fp32-logits transients
~40–60GB peak (unchanged from today) + **vLLM slice ~20–28GB** (`gpu_memory_utilization≈0.15–0.2`;
a 1.7B student needs 3.4GB weights + tiny KV for ≤10 seqs × ~1.2k tokens).
With `enable_sleep_mode=True` (level 2) the vLLM weights+KV are offloaded during the
train compute phase, so the *simultaneous* peak stays close to today's ~115GB.
DDP across 4 ranks; `vllm_tensor_parallel_size=1` (no TP needed at 1.7B).

Fallback if colocate contention bites: server mode with 3 train GPUs + 1 vLLM GPU
(worse throughput; only if colocate proves unstable).

## 5. Environment (fresh env — never touch the current training env)

- Fresh venv, Python 3.11/3.12: `pip install "trl[vllm]"` — TRL's supported vLLM window is
  0.17.0–0.26.0 and the extra pins a compatible set (torch 2.8/2.9-era, current transformers).
- Training side can start on SDPA attention; vLLM brings its own kernels.
- Same HF token / checkpoints; preprocessing output (`data/ultra_combined_*.json`) reused unchanged.

## 6. Verification plan (the part that keeps the science intact)

1. **Golden loss parity**: fixed synthetic batch (labeled + unlabeled rows) → old fork's
   `sspo_loss`/`simpo_loss`/SRKL vs ported `losses.py` must agree to fp tolerance.
2. **Generation parity**: vLLM greedy (temperature=0) vs HF greedy on 50 prompts —
   expect occasional tie-break divergence (kernel nondeterminism); assert ≥~90% exact-match
  and spot-check the rest are argmax-ties, not bugs.
3. **Curve overlay**: 100-step run new-stack vs old-stack, same data/seed schedule —
   loss / rewards/accuracies / gamma trajectories should overlay within noise.
4. **A/B final**: full run on the new stack vs the 2026-08-14 checkpoint on the same
   eval suite before adopting for real experiments.

## 7. Effort & expected win

| Phase | Work | Est. |
|-------|------|------|
| 0 | Fresh env; validate TRL GRPO + colocate vLLM quickstart on 1 GPU | 0.5 d |
| 1 | Data + trainer skeleton with HF generate; golden loss-parity tests green | 1 d |
| 2 | Swap in `VLLMGeneration` colocate + sleep; generation parity; step-time benchmark | 0.5 d |
| 3 | 4-GPU DDP smoke (100 steps); curve overlay vs old stack | 0.5 d |
| 4 | Full A/B run + adoption call | (GPU time) |

**Expected**: generation segment (~40–50% of today's 24s step) drops 3–5× → step ~15–17s,
i.e. **~1.4–1.6× end-to-end** at today's settings — and the gap widens for longer
`max_new_tokens`, sampled (non-greedy) generation, more unlabeled data, or bigger students,
which is the direction SSPO experiments naturally go.

## 8. Open questions for Dat

- Greedy vs sampled generation for the unlabeled completions going forward? (vLLM makes
  sampled rollouts cheap; the method might benefit — but that's a science change.)
- Keep `max_new_tokens=128` or raise once generation is cheap?
- Is bit-exact greedy parity required for the paper's ablations, or is curve-overlay enough?
