# Rules

These are guidance for the agent, not enforcement. Git history and review are what actually protect the repo, so commit after every phase.

## Scope and workflow
- Work on the phase named in the prompt only. Do not start the next phase until the current acceptance checks pass.
- Plan first (files, functions, tests), then implement.
- Do not expand scope. Optional phases (8) come last.
- Ask me before adding a dependency, changing the architecture or downloading anything over 1 GB.
- If a request is ambiguous, ask one question rather than guessing.

## Code
- Logic lives in `src/`, entry points in `scripts/`. No logic that exists only in a notebook.
- Small, typed, documented functions.
- Every tunable value lives in `configs/default.yaml`. No magic numbers in code.
- Fixed random seeds. Log the config and git commit with every results file.
- Write a pytest for every pure function (IoU, smoothing, NMS, time conversion, gating).
- Cache expensive work (decoded frames, embeddings) keyed by video hash and config. Never recompute what the cache holds.

## Model specifics
- SigLIP text inputs must use `padding='max_length'`. The model was trained that way and shorter padding changes scores.
- Normalise image and text embeddings before cosine similarity.
- Use fp16 on GPU, fall back to CPU if CUDA is unavailable. On CPU lower the sampling rate.

## Evaluation integrity
- Tune only on the dev split. Run the test split once per final configuration.
- Report poor results honestly. Do not adjust annotations, thresholds or metrics to improve a number.
- Every figure in the README or report must come from a file in `results/`. Do not invent numbers or explanations that the plots do not support.
- State dataset size (videos, queries, split) wherever results appear. This is demo-scale.

## Data and safety
- Never commit videos, caches or API keys. `data/raw/` and `data/cache/` stay gitignored.
- Use public datasets or footage I have permission to use. Do not add footage of identifiable people to public materials.

## Finishing a task
1. Run `pytest -q`.
2. Run the phase acceptance checks from `docs/goals.md` and show the output.
3. Report what changed, what failed and what remains.
4. Tick the checklist in `docs/goals.md` and commit.
