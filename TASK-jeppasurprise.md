# TASK.md — JEPA-Surprise

> Working tracker. `[ ]` todo, `[~]` in progress, `[x]` done, `[!]` blocked. Log surprises under "Discovered mid-process." Pair with `PLANNING.md`.

**Current phase:** Phase 0 — access, setup, feature caching
**Headline bet:** surprise beats supervised detectors on unseen-generator transfer (decided at Phase 2)
**Core risk to disprove early:** surprise tracks fakes, not just "anything unusual" (Phase 1 gate)
**Hard deadline:** AAAI-27 paper 2026-07-27 (fallback AAAI-28 — realistic given preprocessing)

---

## Milestones (decision gates)

- **M0 — Pipeline live.** V-JEPA 2 feature extraction running; features cached to Drive for Celeb-DF-v2 + FF++.
- **M1 — Signal exists.** In-domain real/fake separation on FF++.
  - **GO/NO-GO #1 (core):** Does surprise give in-domain AUROC ≥ ~0.75 **after** controlling for compression/motion nuisances? If surprise can't beat a same-compression nuisance control, the premise fails → pivot.
- **M2 — TRANSFER VERDICT (pivot point).** FF++→Celeb-DF (and reverse) transfer vs supervised baselines.
  - **GO/NO-GO #2 (decisive):** Does surprise beat supervised cross-dataset transfer AUROC by a clear margin AND beat a generic frozen-encoder probe? **YES → this is the paper. NO → demote/pivot.**
- **M3 — Extensions.** At least one of {AV cross-modal on FakeAVCeleb, temporal localization on LAV-DF} works above chance.
- **M4 — Ablations + scale.** Design-knob ablations done; signal confirmed on ViT-g.
- **M5 — Paper.** Tables, figures, code, draft complete.

---

## Phase 0 — Access, setup, feature caching
- [ ] Request access **today**: FaceForensics++, FakeAVCeleb, LAV-DF (lead time).
- [ ] Attach Celeb-DF-v2 (Kaggle `reubensuju/celeb-df-v2`) — start here while access pending.
- [ ] Env template: transformers (V-JEPA 2), video decode (torchcodec/decord), face-crop (RetinaFace/MTCNN), sklearn, pyarrow.
- [ ] Face-crop + frame-sample pipeline; cache crops to Drive.
- [ ] V-JEPA 2 ViT-L feature + predictor-innovation extraction; **cache features once** per dataset shard, parallel across accounts.
- [ ] Define results schema `{video_id, dataset, label, manip_type, surprise_agg..., split}` → Parquet.

## Phase 1 — Does surprise separate real/fake? (kill-early gate)
- [ ] Implement surprise statistic (innovation = predicted vs actual latent; aggregations {mean,max,p95,temporal-var}).
- [ ] In-domain FF++ AUROC per manipulation type.
- [ ] **Nuisance controls:** same-compression real/fake; static vs high-motion clips; verify surprise isn't just a motion/compression detector. **→ GO/NO-GO #1.**
- [ ] Pick best aggregation + masking strategy (quick ablation).

## Phase 2 — TRANSFER (the decisive experiment)
- [ ] Calibrate threshold/head on FF++; evaluate on Celeb-DF-v2 (unseen generator). Reverse direction too.
- [ ] Run DeepfakeBench supervised baselines in the same cross-dataset protocol.
- [ ] **Generic-encoder control:** DINOv2 / CLIP frozen features + linear probe, same protocol — proves world-model specificity. **→ GO/NO-GO #2 (decisive).**

## Phase 3 — Extensions
- [ ] **AV (FakeAVCeleb):** cross-modal surprise (video latents vs audio/Whisper alignment); AUROC by fake-type (FV-RA / RV-FA / FV-FA).
- [ ] **Temporal (LAV-DF):** per-window surprise time series; alignment of spikes with manipulated intervals (AP@IoU / correlation).

## Phase 4 — Ablations & scale
- [ ] Design-knob ablations: masking strategy, clip length/stride, aggregation, face-crop vs full-frame.
- [ ] Re-run headline transfer with ViT-g to confirm size-independence.
- [ ] Few-shot head vs zero-shot threshold comparison.

## Phase 5 — Paper
- [ ] Draft 7 pages: surprise method → transfer headline → generic-encoder control → extension(s) → ablations.
- [ ] Final literature sweep (AV-deepfake moves fast).
- [ ] Release extraction + scoring code; reproducibility appendix.
- [ ] Internal review; submit abstract (07-20), paper (07-27) — or roll to AAAI-28 if Phase 2 lands late.

---

## Backlog / nice-to-have
- [ ] Add DFDC-preview subset as an extra transfer point.
- [ ] Conformal head for a guaranteed-miss-rate variant (links to Proposal 3 ideas).
- [ ] Surprise-vs-quality stratification (does the advantage shrink on highest-quality fakes?).
- [ ] Visualization: heatmap of where (spatially/temporally) surprise concentrates on fakes.

## Discovered mid-process
- _(log dataset quirks, decode failures, retuned clip params, access timelines here)_

## Open questions
- Which masking objective gives the cleanest forgery signal: random tubelet, future-frame, or spatial-block prediction?
- Does the AV cross-modal surprise need the audio branch at all, or does video-only surprise already catch lip-sync fakes?
- How much does face-cropping vs full-frame matter for the surprise signal's specificity?
