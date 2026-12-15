# CCTV Moment Retrieval

Zero-shot text-to-video-moment retrieval for CCTV footage with a pretrained SigLIP model.
Given a video and a text query, the system returns the best-matching [start, end] segment(s),
a trimmed clip and a score-over-time plot.

See `goals.md` for phases and acceptance checks, and `rules.md` for constraints and conventions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`ffmpeg` must be on PATH for clip trimming (Phase 2).

## Layout

- `src/` library code: `video_io`, `motion`, `embed`, `localize`, `metrics`, `pipeline`
- `scripts/` entry points: `index_videos.py`, `run_eval.py`, `run_ablation.py`
- `configs/default.yaml` every tunable setting
- `data/annotations/queries.json` labelled queries (dev/test split)
- `results/` tables, plots, logs (every reported number must come from here)
- `app.py` Gradio demo

## Commands

```bash
pytest -q
python scripts/index_videos.py
python scripts/run_eval.py
python scripts/run_ablation.py
python app.py
```
