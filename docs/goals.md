# Goals

## Objective
Given one CCTV video and a text query (for example 'a person carrying a bag near the gate'), return the top-k matching time segments, a trimmed clip for each and a score-over-time plot. Zero-shot with a pretrained SigLIP model. No training from scratch.

## Definition of done
- Gradio demo runs end to end on a laptop GPU or free Colab.
- Indexing a 10-minute video takes minutes at most. Repeat queries on the same video answer in about a second because embeddings are cached.
- Metrics on a labelled CCTV set: Recall@1 at IoU 0.3, 0.5, 0.7 and mIoU, reported separately for dev and test.
- An ablation table shows at least two CCTV-specific improvements over the plain baseline.
- Total data under 3 GB.
- Every number in the README or report traces to a file in `results/`.

## Non-goals
Training a model from scratch, live streams, multi-camera search, identity tracking. Multi-video search with FAISS is a stretch goal only.

## CCTV-specific experiments (the contribution)
Each is a config flag, off by default so the baseline stays reproducible.
- E1 motion gating: skip near-identical frames (frame differencing).
- E2 tiling: score 2x2 tiles per frame, combine with the whole-frame score by max.
- E3 detector crops: YOLO person/vehicle/bag crops, embedded and max-pooled with the whole-frame score.
- E4 prompt template: 'a CCTV frame of {query}' versus the bare query.
- E5 background subtraction: subtract the video's median frame embedding before scoring.

Baseline = whole frame, no gating, bare query.

## Phases and acceptance checks

### Phase 0: Scaffold and environment
Deliverable: repo layout, `configs/default.yaml` (fps 1, model google/siglip-base-patch16-224, smooth_window 5, threshold_ratio 0.5, top_k 3, nms_iou 0.5), requirements, .gitignore.
Accept: every module imports, `pytest -q` passes, GPU check prints as expected.

### Phase 1: Data and annotation
Deliverable: 10-20 CCTV videos (1-10 min each, under 2 GB total) and 40-60 queries in `data/annotations/queries.json` (about 40% dev, 60% test), mixed difficulty. Entry format: `{"video": "lot_01.mp4", "query": "...", "start": 12.0, "end": 18.5, "split": "dev"}`.
Accept: `scripts/validate_annotations.py` passes (video exists, start < end <= duration, split valid) and prints counts and total size.

### Phase 2: Video IO and motion gating
Deliverable: `sample_frames(video, fps)` yielding (timestamp, frame), `trim_clip(video, start, end, out)` via ffmpeg, `gate_frames(...)` returning kept indices and percent dropped.
Accept: timestamps accurate within 1/fps; trimmed duration within about 0.2 s of requested; on static footage gating drops a large share of frames without dropping annotated event frames.

### Phase 3: Embeddings and similarity curve
Deliverable: batched fp16 SigLIP image and text embeddings, disk cache keyed by video hash and config, `score_curve(video, query)`, plotting script with the labelled segment shaded.
Accept: a second query on an indexed video does no frame decoding or image embedding; plots show visible peaks for at least 5 easy queries.

### Phase 4: Segment localisation
Deliverable: smoothing, adaptive threshold around the peak, contiguous-region expansion, top-k with temporal NMS, min and max length, returning (start, end, score).
Accept: unit tests on synthetic curves (single peak, two peaks, flat curve, peak at either edge) pass; segments are clipped to video bounds and ranked by score.

### Phase 5: Evaluation harness and baseline
Deliverable: `metrics.py` (temporal IoU, R@1 at 0.3/0.5/0.7, mIoU), `scripts/run_eval.py`, `results/baseline.csv` plus per-query predictions.
Accept: tests cover no overlap, identical and containment; dev and test reported separately; nothing tuned on test.

### Phase 6: CCTV improvements and ablation
Deliverable: E1-E5 as flags, `scripts/run_ablation.py`, `results/ablation.csv` (dev, test, indexing time), `results/failures.md` with at least 5 failure cases analysed from plots.
Accept: best combination chosen on dev, confirmed once on test; explanations in failures.md are supported by the plots.

### Phase 7: Gradio demo
Deliverable: `app.py` with video upload, query box, top-k slider; outputs trimmed clips, a start/end/score table and the shaded score plot, using the final config.
Accept: a fresh upload works; the second query is fast; empty query, no video and non-video files show a friendly message.

### Phase 8 (optional): VLM reranking
Deliverable: `src/rerank.py` behind a flag; a small video-capable VLM answers yes/no on the top-3 segments and reranks by the probability of yes.
Accept: R@1 on test with and without reranking, plus latency and peak GPU memory. A negative result is fine and must be reported as such. Skip if GPU memory is insufficient.

### Phase 9: Report and viva preparation
Deliverable: README and `docs/report.md` built only from `results/` files, with a Mermaid architecture diagram, dataset description, tables, failure analysis, limitations and future work; a 5-minute demo script and likely viva questions.
Accept: no number appears that is not in `results/`.

## Progress
- [x] Phase 0
- [x] Phase 1
- [x] Phase 2
- [x] Phase 3
- [x] Phase 4
- [x] Phase 5
- [x] Phase 6
- [x] Phase 7
- [ ] Phase 8 (optional) — skipped: GPU memory too small for BF16 Qwen2.5-VL-3B, see `results/phase8_skip.md`
- [x] Phase 9
