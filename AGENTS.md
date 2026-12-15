# CCTV Moment Retrieval

Zero-shot text-to-video-moment retrieval for CCTV footage. Given a video and a text query, return the best-matching [start, end] segment(s), a trimmed clip and a score-over-time plot. Uses a pretrained SigLIP model; nothing is trained from scratch. Demo-scale (under 3 GB of data), built for a university evaluation.

## Read these first
- `docs/goals.md`: objective, success metrics, phases with acceptance checks, progress checklist
- `docs/rules.md`: constraints, conventions, evaluation integrity, when to ask me

Open them when you start a task. Do not rely on this summary alone.

## Layout
- `src/` library code (video_io, motion, embed, localize, metrics, pipeline)
- `scripts/` index, eval and ablation entry points
- `configs/default.yaml` every tunable setting
- `data/annotations/queries.json` labelled queries (dev/test split)
- `results/` tables, plots, logs (every reported number must come from here)
- `app.py` Gradio demo

## Commands
```bash
source .venv/bin/activate
pytest -q                                  # run after every change
python scripts/index_videos.py             # build embedding cache
python scripts/run_eval.py                 # baseline metrics, dev and test
python scripts/run_ablation.py             # ablation table
python app.py                              # Gradio demo
```

## Verifying changes
After any code change run `pytest -q`. Before saying a phase is done, run the acceptance checks for that phase in `docs/goals.md` and show the command output.

## Working agreement
- One phase per session. Name of the phase comes from me.
- Start with a short plan: files to touch, functions, tests. Then implement.
- End with: what changed, command output, what failed, what remains. Tick the checklist in `docs/goals.md` and commit.
- If something is ambiguous, ask one question instead of guessing. Ask before adding dependencies or changing the architecture.
