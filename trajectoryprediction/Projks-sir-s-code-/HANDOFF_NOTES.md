# Vessel ETA Prediction — Handoff Notes (2026-07-01)

## Project
Transformer encoder-decoder predicting future vessel lat/lon + trajectory class from AIS data (Strait of Gibraltar ferry routes: Ceuta, Tanger, Algeciras). Input: 30 steps of [LON, LAT, Vx, Vy]. Output: 20 steps of [LON, LAT] + a trajectory-class label. Two working folders:
- `og_vessel_eta_prediction - Copy` — the fixed/active version (all work below happened here).
- `og_vessel_eta_prediction - real og` — untouched original, kept as a baseline reference. Do not fix bugs in this one; it's there specifically to show "what the original code did."

## Scope caveat (unresolved, worth revisiting)
`InputPipeline.py`/`inpipeline_config.json` hardcode exactly 4 origin-destination pairs and auto-filter trajectories by DTW-similarity to one sample trajectory per pair. The wider AIS dataset (visibly showing many more routes when plotted) is being narrowed to just this strait crossing, with non-matching trajectories dumped into an "unknown" class. Confirmed this is deliberate design, not a bug — but never explicitly re-confirmed with the user whether that's the intended scope going forward.

## Bugs found and fixed (all in the "Copy" folder)
1. `Training.py`: `val_loss` was computed from stale training-loop variables instead of validation ones — invalidated checkpoint selection.
2. `VesselModel.py` `MultiHeadCrossAttention`: computed `q = self.q_layer(y)` then immediately overwrote it with raw unprojected `y` — q_layer was never actually used/trained.
3. `Losses.py` `MultiTaskLoss`: reparameterized sigma→log_var (Kendall et al. uncertainty weighting) to remove a NaN risk from unconstrained sigma going negative.
4. `SeriesToSupervised.py`: vectorized the windowing function (was a slow per-row Python loop with pandas `.iloc` calls); verified bit-exact against the old logic on synthetic data.
5. `MiscFunctions.py` `get_data_loader`: was building a Python list of ~1M individual numpy-array tuples then handing it to `DataLoader(num_workers=10)` — forced 10 processes to each duplicate the whole in-memory dataset. **This was the real cause of "won't even finish one epoch, laptop gets slow."** Replaced with `TensorDataset` + `num_workers=0`.
6. `Losses.py` `haversine_loss`: lat/lon columns were swapped (data is `[LON, LAT, ...]`, code read col0 as lat). Verified against actual csv headers before fixing — this wasn't just a relabeling, it used cos(longitude) where the formula needs cos(latitude).
7. `Inference.py`: inverse-scaling used `scaler.var_` (variance) instead of `scaler.scale_` (std dev) — corrupted visualized coordinates.
8. **Big one** — decoder answer-leakage: decoder input at output-timestep *i* was the ground-truth value being predicted at that same timestep (not shifted), so the model could just copy it through residual connections. Fixed by shifting the teacher-forcing input right by one step (`MiscFunctions.shift_decoder_input`) and adding `Model.generate()` for real autoregressive inference (feeds its own predictions back in). `Inference.py` and `Evaluate.py` now use `generate()`; `Training.py` uses the shifted input for teacher-forced train/val loss.
9. `VesselModel.py`: removed a per-batch, per-sample Python loop (`create_masks`) that rebuilt always-empty padding masks on every forward call, every batch (this dataset has zero padding — fixed-length sequences only). Replaced with one causal mask precomputed at init. This plus #5 took epoch time from ~13-17 min to ~90s (confirmed with real timing, not just theory — see instrumentation added to `Training.py`).

## Infra added
- `Evaluate.py` — aggregate test-set evaluation (mean haversine error per output step + classification accuracy), autoregressive, no leakage. Didn't exist before.
- `PlotComparison.py` — saves a PNG grid of 6 random test trajectories: history / ground-truth future / predicted future, autoregressive, each labeled with its own haversine error.
- `Training.py` — added epoch/batch timing instrumentation, resume-from-checkpoint (loads model+optimizer+loss_fn state, not just weights), and early stopping (config: `EARLY_STOPPING_PATIENCE`).
- `config_files/train_config.json` — `batch_size: 512` (was 64 — 64 was too small for this tiny model, mostly paying per-batch overhead), `EPOCHS: 200` (ceiling, not a target), `RESUME_TRAINING: true`, `EARLY_STOPPING_PATIENCE: 20`.
- `og_vessel_eta_prediction - real og/EvaluateOriginal.py` — baseline eval using the ORIGINAL untouched code + its own `model.pth`/`scaler.pkl`. Important caveat baked into the script and printed at runtime: it reproduces the original's own (leaked, teacher-forced) evaluation style, so its number is not apples-to-apples with the fixed model's `Evaluate.py`.

## Current status as of last update
- Training resumed and running past epoch 38 (started fresh at epoch 1, then resumed via checkpoint). Train loss1 (haversine, teacher-forced) ≈ 2.18nm, plateauing slowly. Classification loss (loss2) still improving, train/val tracking closely (no overfitting divergence, unlike the original architecture which showed a large train/val gap by epoch 3 — a good sign the fixes changed training dynamics for the better).
- `EvaluateOriginal.py` run on the original model returned **2.176nm flat across all 20 output steps** — flagged this as a red flag, not a real number: a perfectly flat per-step error curve is the signature of leakage (model just copies the answer through), not evidence the original model was accurate.
- Important open point: don't equate teacher-forced training/val loss with real accuracy. Only `Evaluate.py`/`PlotComparison.py` (autoregressive) numbers should be trusted as "real" performance. Earlier autoregressive check (15-epoch checkpoint) showed per-sample errors of 2.18-2.90nm across 6 random test samples — reasonably close to the teacher-forced number at the time, which is encouraging (suggests this model doesn't degrade catastrophically from teacher-forced to real rollout) but should be re-checked at the current (epoch 38+) checkpoint before trusting it.
- Given the horizon (~20 steps × 0.33-0.75hr intervals ≈ 6-15 hours), a 2-3nm autoregressive error would be competitive with TrAISformer's published <10nm/10hr benchmark — but only 6 samples were checked, not the full test set aggregate.

## Reference architectures (for the "start fresh with a paper" direction)
- **TrAISformer** — closest match. Decoder-only, GPT-style (built on minGPT), autoregressive, discretized/binned AIS representation. Paper: arxiv.org/abs/2109.03958. Code: github.com/CIA-Oceanix/TrAISformer. Reports <10nm error up to ~10 hours.
- MSTFormer — github.com/simple316/mstformer, motion-inspired spatial-temporal transformer.
- TPTrans (MDPI 2024) — transformer encoder + separate lat/lon prediction channels.
- "Short-term Inland Vessel Trajectory Prediction with Encoder-Decoder Models" (arxiv 2406.02770) — directly compares transformer vs LSTM encoder-decoder on this task; notably found plain LSTM beat transformer for their data, and framing as classification (discretized bins) beat regression. Worth reading before committing to a rewrite.
- Survey: arxiv.org/pdf/2505.07374.

## User preferences / working style
- Wants concise, direct answers; advisor tone (challenge assumptions first, confidence-tag claims, no reflexive agreement).
- Prefers verifying claims (timing, syntax, math) rather than taking assertions on faith — has called this out explicitly when I asserted things without checking.
- Comfortable with technical detail; iterates by running things and reporting back raw output for interpretation.

## Sandbox quirk (not a code issue)
My sandbox's view of the user's OneDrive-mounted folder occasionally lags behind what's actually on disk (files temporarily appear truncated when checked via `bash`/`wc -l`/`py_compile`, even though the Read tool shows the correct, complete, current content). When this happened, I fell back to writing copies into a native scratch directory to verify syntax. Worth knowing if a future session hits the same appearance of "corrupted" files — check via Read first before concluding something's actually wrong.
