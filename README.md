# CCTV Moment Retrieval

Zero-shot text-to-video-moment retrieval for CCTV footage with a pretrained SigLIP model.
Given a video and a text query, the system returns the best-matching [start, end] segment(s),
a trimmed clip and a score-over-time plot.

See `docs/goals.md` for phases and acceptance checks, and `docs/rules.md` for constraints and conventions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`ffmpeg` must be on PATH for clip trimming (Phase 2), or install `imageio-ffmpeg` (the code falls back to it).

## Layout

- `src/` library code: `video_io`, `motion`, `embed`, `localize`, `metrics`, `pipeline`, `evaluate`, `demo`
- `scripts/` entry points: `index_videos.py`, `run_eval.py`, `run_ablation.py`, `make_annotation_template.py`, `validate_annotations.py`, `make_synthetic_videos.py`
- `configs/default.yaml` every tunable setting
- `data/annotations/queries.json` labelled queries (dev/test split)
- `results/` tables, plots, logs (every reported number must come from here)
- `app.py` Gradio demo

## Commands

```bash
pytest -q
python scripts/make_synthetic_videos.py      # generate demo data/raw + queries.json
python scripts/validate_annotations.py       # check the annotation file
python scripts/make_annotation_template.py   # skeleton from data/raw
python scripts/index_videos.py
python scripts/plot_curve.py 0 1 5 6 10   # score plots for queries by index
python scripts/run_eval.py                 # baseline metrics -> results/baseline.csv
python scripts/run_ablation.py             # ablation table -> results/ablation.csv, configs/final.yaml
python app.py                              # Gradio demo at http://127.0.0.1:7860
```

## Demo

```bash
python app.py                 # uses configs/final.yaml (falls back to configs/default.yaml)
python app.py --port 7861     # different port
python app.py --share         # optional public link (off by default)
```

Open the local URL, upload a CCTV video, type a query and pick top-k (1-5).
The app shows the score-over-time plot with the predicted segments shaded, a table of
rank, start, end and score, and a trimmed video clip for each segment.
- The first query on a new video indexes it and shows progress. Repeat queries on the same
  video reuse the embedding cache and answer in about a second.
- Empty query, missing video, non-video files and unreadable videos show a short friendly message.
- The app binds to `127.0.0.1` by default.
