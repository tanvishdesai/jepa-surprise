# PLANNING.md — JEPA-Surprise

**Latent Prediction Error from a Frozen Video World Model as a Generalizing Deepfake Signal**

> Living design document. Single source of truth for vision, architecture, constraints, and success criteria. Day-to-day work lives in `TASK.md`.

---

## 1. One-paragraph vision

A self-supervised video world model (V-JEPA 2) learns to predict masked portions of video **in latent space**, building an internal model of how real video normally behaves. When shown content that violates those regularities — subtle temporal incoherence, off cross-modal timing, unnatural micro-motion — its latent **prediction error ("surprise") spikes**. JEPA-Surprise turns this native, frozen, training-light signal into a deepfake detector. The bet that makes it interesting: because surprise flags "unusual" rather than "matches a known fake fingerprint," it should **generalize to manipulation types it has never seen** better than supervised detectors, which is precisely the axis the deepfake field cares about most.

## 2. Why this is novel (and the honest risk)

- **Cross-field transfer.** Imports the JEPA world-model "violation-of-expectation / surprise quantification" paradigm into **deepfake forensics**. V-JEPA's prediction error has been used for physical-plausibility judging; using it as a forgery detector — especially for **cross-generator generalization** and (in the AV extension) **cross-modal** inconsistency — is not established.
- **The risk, stated plainly.** Surprise may fire on *anything* unusual — compression artifacts, lighting, fast head motion — not specifically on fakes, giving mushy real/fake separation. This is the core scientific risk and it is real. Secondary risks: video storage/preprocessing overhead, and a crowded AV-deepfake field where "frozen features + small head" reads as incremental unless cross-dataset numbers are decisively strong.
- **Minimum viable contribution.** A zero-/few-shot, surprise-based detector that **beats supervised baselines on unseen-generator transfer**, with the world-model-surprise interpretation as the novelty; bonus if temporal surprise **localizes** manipulated segments.

## 3. Target venue & timeline

- **Primary:** AAAI-27 Main Technical Track (abstract 2026-07-20, paper 2026-07-27, AoE; confirm CFP). Realistically this is the **more ambitious of the three**; AAAI-28 is a very acceptable fallback given the preprocessing overhead.
- Strong fit also for AI-for-Social-Impact framing (media integrity).

## 4. Constraints & resource profile

- One ~16 GB T4 per notebook; 6–7 Kaggle accounts; Colab; large Drive; $100/mo/model inference (largely irrelevant — this is a vision pipeline).
- **V-JEPA stays FROZEN.** No fine-tuning of the encoder/predictor (that would exceed comfortable compute). We train at most a tiny logistic / conformal head on cached features.
- **Storage and preprocessing are the binding constraints, not GPU.** Mandatory pattern: **extract V-JEPA features ONCE, cache to Drive, then run all experiments on cached tensors.** Video decoding is slow; never decode twice.
- Use **compressed / subsampled** video. Avoid full DFDC (~470 GB). Parallelize feature extraction across accounts by dataset shard.

## 5. Models (all open, all frozen)

| Role | Model | HF repo (verify) | Fits T4? | Notes |
|---|---|---|---|---|
| Video world model (primary) | V-JEPA 2 ViT-L (300M) + predictor | `facebook/vjepa2-vitl-fpc64-256` | Yes, frozen, easily | Day-one `transformers` support; main encoder/predictor for surprise |
| Video world model (scale check) | V-JEPA 2 ViT-g (1B) | `facebook/vjepa2-vitg-*` | Yes, frozen | Confirm signal isn't tied to one size |
| Audio encoder (AV extension) | Whisper (base/small) | `openai/whisper-*` | Yes | Reuse from prior CertAV work; audio features for cross-modal surprise |
| Supervised baselines | Xception / EfficientNet-B4 / ViT | via DeepfakeBench | Yes | Standard detectors for transfer comparison |

## 6. Datasets (DFDC-free, all tractable)

| Dataset | Source | Size | Role |
|---|---|---|---|
| **FaceForensics++ (c23)** | FF++ (request access) / Kaggle mirrors | few GB compressed | Core training/calibration; 4 manipulation types (Deepfakes, Face2Face, FaceSwap, NeuralTextures) |
| **Celeb-DF-v2** | Kaggle `reubensuju/celeb-df-v2` | 590 real / 5,639 fake | **Unseen-generator transfer** target (high-quality face-swap) |
| **FakeAVCeleb** | request access (you already have it) | ~500 real / ~19.5k AV-fake | **AV extension** — cross-modal (lip-sync / voice) surprise; labeled for audio & video |
| **LAV-DF** | request access | ~136k videos, temporal labels | **Temporal localization** — does surprise spike at manipulated segments? |
| DFDC-preview (optional) | Kaggle | subset | Extra cross-dataset point; skip the full 470 GB set |

Note on access: FF++, FakeAVCeleb, LAV-DF require signing usage agreements; budget a few days for access. Celeb-DF-v2 and DFDC-preview are directly on Kaggle.

## 7. Method — the surprise statistic

For a video `v`:
1. Sample fixed-length clips (e.g., 16 frames @ 256², face-cropped) at strided positions.
2. Run frozen V-JEPA 2: the **predictor** predicts masked latent tubelets from visible context.
3. **Innovation / surprise** = distance (L2 / cosine) between predicted and actual latents at masked positions.
4. Aggregate per clip → per video: try {mean, max, high-percentile, temporal-variance} of innovation.
5. Score `s(v)` = chosen aggregate. Threshold zero-shot, or fit a tiny logistic / conformal head on a calibration split.

**Design knobs to ablate:** what to mask (random tubelets vs future frames vs spatial blocks), aggregation function, clip length/stride, encoder size, face-crop vs full-frame.

**AV extension (FakeAVCeleb):** compute a **cross-modal surprise** — predict video latents conditioned on audio embedding alignment (or measure audio-visual timing inconsistency); lip-sync fakes should raise cross-modal innovation even when single-modality surprise is low.

**Temporal extension (LAV-DF):** treat per-window innovation as a time series; test whether spikes align with ground-truth manipulated segments.

## 8. Baselines

- **DeepfakeBench supervised detectors** (Xception, EfficientNet-B4, etc.) evaluated **in cross-dataset transfer** — the honest comparison (their weakness is exactly generalization).
- **Frozen-feature + linear probe** on a non-world-model encoder (e.g., DINOv2, CLIP image features) — isolates whether the *world-model/surprise* aspect matters vs generic frozen features.
- **Reconstruction-error baselines** if available (e.g., autoencoder anomaly scoring).

## 9. Pipeline / execution flow

```
[video v]
   → face-crop + frame sample (cache crops)
   → frozen V-JEPA 2 → latents + predictor innovation per masked tubelet  [EXTRACT ONCE → Drive]
   → aggregate → surprise score s(v)
   → (analysis) AUROC/AP per dataset; cross-dataset transfer
   → (AV) cross-modal surprise on FakeAVCeleb
   → (temporal) spike-vs-segment alignment on LAV-DF
   → tables + figures
```

Feature extraction is the only GPU-heavy step and is embarrassingly parallel across accounts/shards. Everything after reads cached tensors.

## 10. Metrics

- **Primary:** AUROC and Average Precision (AP), per dataset.
- **Headline:** **cross-dataset / cross-manipulation transfer** — calibrate on FF++, evaluate on Celeb-DF (and vice-versa); compare to supervised transfer.
- **AV:** AUROC on FakeAVCeleb split by fake-type (fake-video-real-audio, real-video-fake-audio, both).
- **Temporal (LAV-DF):** localization quality — AP@IoU or correlation between surprise spikes and manipulated intervals.
- **Ablation deltas:** effect of each design knob on transfer AUROC.

## 11. What a "good result" looks like (publishable bar)

- **Transfer win (the headline):** surprise-based zero-/few-shot detector **beats supervised baselines on unseen-generator transfer** (e.g., FF++→Celeb-DF AUROC higher than supervised cross-dataset AUROC by a clear margin).
- **World-model matters:** V-JEPA surprise beats generic frozen-feature probes, showing the prediction-error signal — not just "any frozen encoder" — carries the advantage.
- **AV bonus:** cross-modal surprise detects lip-sync fakes on FakeAVCeleb where single-modality surprise fails.
- **Temporal bonus:** surprise spikes localize manipulated segments on LAV-DF above chance.
- **Stretch:** the transfer advantage holds across both ViT-L and ViT-g.

## 12. Key risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Surprise fires on compression/lighting/motion, not fakes | **High (core risk)** | Phase-1 gate: does surprise separate real/fake at all in-domain? Add nuisance controls (same-compression real/fake); kill early if mushy |
| Video storage / decode overhead | Medium-high | Compressed video only; cache features once; subsample frames; DFDC-free |
| "Frozen features + head" reads as incremental | Medium | Make the cross-dataset transfer win decisive; add the generic-encoder control to prove world-model specificity |
| Dataset access delays (FF++/FakeAVCeleb/LAV-DF) | Medium | Request access day 1; start on Celeb-DF-v2 (already on Kaggle) |
| Predictor masking ill-suited to anomaly scoring | Medium | Ablate masking strategy early; consider future-frame prediction as the cleanest "surprise" |

## 13. Tech stack

- PyTorch, HuggingFace `transformers` (V-JEPA 2 + Whisper), `torchcodec`/`decord` (video decode), `facenet-pytorch`/MTCNN or RetinaFace (face crop), `scikit-learn`, `pandas`/`pyarrow`, `matplotlib`.
- DeepfakeBench for supervised baselines + standardized splits.
- Repo layout: `src/extract/` (feature caching), `src/surprise/`, `src/av/`, `src/temporal/`, `src/eval/`, `notebooks/`, `features/` (Drive), `paper/`.

## 14. Definition of done

A 7-page AAAI paper with: (1) the surprise method, (2) the cross-dataset transfer table that beats supervised baselines, (3) the generic-encoder control proving world-model specificity, (4) at least one of {AV cross-modal, temporal localization} extensions, (5) ablations, (6) released feature-extraction + scoring code. Go/no-go gates in `TASK.md` decide escalation vs pivot.
