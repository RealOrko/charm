# Next-session prompt — CHARM scale-up

Paste the block below into a fresh Claude Code session (with `/home/gavin/code/charm/` as cwd) to pick up where we left off.

---

I'm scaling up a CHARM time-series embedding model (paper: **arXiv 2505.14543**, "Time to Embed: Unlocking Foundation Models for Time Series with Channel Descriptions") that's already fully implemented at toy scale in this repo. **The pipeline matches the whitepaper.** I need to take it from ~5M params + 3 epochs of toy ETT pretraining to paper-quality 77M params with proper foundation pretraining, and reproduce the headline benchmarks.

## What's already built

- `src/charm/tcn.py` — Contextual TCN: hypernet kernels (low-rank basis `W[c] = Σ_r α(d_c)_r · B_r` via grouped conv) and per-layer kernel gating from descriptions.
- `src/charm/attention.py` — Custom MHA with RoPE, QK-norm, SwiGLU. `LaggedChannelAttention` does cross-channel attention over lags ∈ [−L, L] with description-aware gate (cosine sim + learnable τ) and symmetric lag tensor `A[i,j,Δ] = A[j,i,−Δ]`. Uses `unfold` + flat (C, C·W) bias — correct but materialises a `(B, nh, T, C, C·W)` score tensor that dominates memory at paper scale. **This is the main bottleneck.**
- `src/charm/jepa.py` — JEPA: online + EMA target + predictor, multi-resolution L1 (fine/mid/coarse), R₁ pushes τ→1, R₂ regularises lag tensor.
- `src/charm/data.py` — `SyntheticMultivariate`, `UEADataset`, `ETTDataset` (canonical splits + train-stat normalisation), `MixedLoader` for foundation-style multi-source training, `make_mask` with `{causal, smoothing, channel_subset, mixed}`.
- `src/charm/text.py` — frozen sentence-transformers MiniLM for channel descriptions.
- `scripts/pretrain.py`, `scripts/eval_{classification,forecasting,anomaly}.py` — CLIs.
- `tests/test_charm.py` — 7 tests (shape, lag symmetry, channel-order invariance, JEPA loss decreases, all 4 mask kinds, kernel-gating effect, mixer rotation). All passing.

Last-session results, toy scale (h=64, 4 TCN, 3 attn, n_lags=2, 3 epochs ETTh1 only, CPU):
- ETTh1 forecasting MSE @ {96, 192, 336, 720} = **0.996 / 1.139 / 1.234 / 1.343** (SOTA ≈ 0.37 / 0.41 / 0.43 / 0.45)
- BasicMotions classification 1.000 (trivially separable)
- ssl loss 0.25 → 0.04 over 3 epochs, R₁ τ moving toward 1 as the paper specifies

Numbers are 2.5–3× off SOTA because we trained ~5M params for 3 epochs on one dataset on CPU. The architecture is correct.

## Scale-up plan, in order

### 1. Confirm GPU + reinstall deps with CUDA
Need ≥ one A100 / 4090. Verify `torch.cuda.is_available()`. If torch is the CPU build, reinstall: `pip install torch --index-url https://download.pytorch.org/whl/cu121`. Re-run `pytest tests/` to confirm everything still passes on the new machine.

### 2. Replace the cross-channel attention with flex_attention
Current `LaggedChannelAttention` materialises `(B, nh, T, C, C·(2L+1))` scores. At paper scale (B=64, nh=8, T=192, C=7…50, L=4) that's many GB per layer. Move to `torch.nn.attention.flex_attention` (PyTorch ≥ 2.5):
- Reshape keys/values so the key axis indexes (channel, lag_offset) jointly.
- `score_mod(score, b, h, q_idx, k_idx)` decodes `(ch_q, ch_k, lag)` from indices and adds `A[ch_q, ch_k, lag] + log G[ch_q, ch_k]`.
- `mask_mod` returns False when `(t + lag)` is out of range, replacing the additive −∞ mask.
- Keep `LagBias.forward`'s symmetrisation unchanged.
- The unit tests `test_lag_symmetry` and `test_channel_order_invariance` must still pass.

If flex_attention turns out to be flaky, fallback options in priority order:
- chunked attention over the channel axis (simpler, slower)
- stay on the current unfold path and rely on gradient checkpointing + smaller batch size

### 3. Add gradient checkpointing
Wrap each `TemporalBlock` and `ChannelBlock` in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Cuts activation memory ~3×.

### 4. Scale the model to ~77M params
Try `hidden=384`, `tcn_layers=8`, `tcn_rank=12`, `attn_layers=6`, `n_heads=8`, `n_lags=4`. Verify with `sum(p.numel() for p in encoder.parameters())` and tweak rank/depth to land near 77M.

### 5. Build the multi-source mix
Beyond ETT + a couple UEA archives, add:
- All standard UEA classification archives (~30, via `aeon`)
- ECL / Traffic / Weather / Exchange — the standard long-horizon forecasting CSVs. Same pattern as `ETTDataset`; well-known column names → easy descriptions.
- Monash repository (`aeon.datasets.load_forecasting`) if time permits.

Each one becomes a `Dataset` + a `descriptions: list[str]`. Drop them all into `MixedLoader` with weights proportional to size (or uniform if you want every source equal voice).

### 6. Real pretraining run
- `batch_size=128`, `lr=5e-4`, AdamW, cosine schedule + warmup
- `mask_kind=mixed` (already wired)
- 30k–100k steps, EMA decay 0.996
- Checkpoint every 5k steps, save descriptions alongside
- Log: ssl loss, τ value, R₂ magnitude, mean gate `sigmoid(α(s−τ))`

Estimate: 3–10 h on a single A100.

### 7. Stronger downstream heads
The current linear probe undersells the encoder. For forecasting, build either:
- 2–3 layer MLP on mean-pooled embeddings, OR
- A small transformer decoder that consumes the full `(B, C, T_ctx, H)` and emits `(B, C, horizon)`.

Optionally fine-tune the encoder for the final few epochs (paper unclear; both probe-only and FT are common). Classification probe stays linear (standard frozen-encoder protocol).

### 8. Verify against paper benchmarks
- UEA classification: paper claims **78.8%** mean accuracy over 30 archives.
- SKAB anomaly: paper claims **F1 = 0.86** — write a loader for `https://github.com/waico/SKAB/raw/master/data/` (CSVs, labelled anomalies).
- ETT forecasting: parity with PatchTST (~0.37 MSE @ h=96).

If any benchmark is far off, the gap is usually in (a) decoder/head architecture, (b) pretraining data mix, (c) fine-tuning protocol — not the pipeline itself. Don't rewrite the encoder.

## Decision points to surface before acting

- flex_attention not behaving → chunked-channel fallback ok.
- SKAB / ECL data hard to access → ask before scraping; expand within UEA + ETT first.
- Don't refactor tested code unless a test fails.

## Useful commands

```bash
cd /home/gavin/code/charm
.venv/bin/python -m pytest tests/ -q
.venv/bin/python scripts/pretrain.py --help
.venv/bin/python scripts/eval_forecasting.py --help
```

Start by surveying the current code and confirming `pytest` is green on the new machine, then propose the scaling order based on whether GPU + flex_attention are available.
