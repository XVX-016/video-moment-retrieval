"""Gradio demo for CCTV moment retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import yaml

ROOT = Path(__file__).resolve().parent
from src.demo import (  # noqa: E402
    DEFAULT_EXCLUDED_PATH,
    DEFAULT_RAW_DIR,
    MAX_TOP_K,
    TABLE_HEADERS,
    demo_video_choices,
    empty_plot,
    resolve_demo_video,
    run_query,
    validate_inputs,
)

DEFAULT_CONFIG_PATH = ROOT / "configs" / "final.yaml"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load the demo config (final config if present, else default)."""
    config_path = Path(path)
    if not config_path.exists() and Path(path) == DEFAULT_CONFIG_PATH:
        config_path = ROOT / "configs" / "default.yaml"
    return yaml.safe_load(config_path.read_text())


def hidden_results(panels: list[Any]) -> list[dict[str, Any]]:
    """Return Gradio updates that hide and clear all result panels."""
    updates: list[dict[str, Any]] = []
    for _panel in panels:
        updates.extend(
            [
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(value=None),
                gr.update(value=None),
            ]
        )
    return updates


def build_demo(
    config: dict[str, Any],
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    excluded_path: str | Path = DEFAULT_EXCLUDED_PATH,
) -> gr.Blocks:
    """Create the Gradio Blocks demo for ``config``."""
    choices = demo_video_choices(raw_dir, excluded_path)
    with gr.Blocks(title="CCTV Moment Retrieval") as demo:
        gr.Markdown(
            "# CCTV Moment Retrieval\n"
            "Pick a pre-indexed video from `data/raw` or upload your own CCTV video, "
            "then type a query. The app returns the top matching segments, a peak "
            "frame and a trimmed clip for each, and the score over time."
        )
        with gr.Row():
            with gr.Column(scale=1):
                video_select = gr.Dropdown(
                    label="Pre-indexed video (no upload needed)",
                    choices=choices,
                    value=None,
                )
                video_in = gr.Video(label="... or upload a CCTV video")
                query_in = gr.Textbox(
                    label="Query",
                    placeholder="a person carrying a bag near the gate",
                )
                top_k_in = gr.Slider(
                    minimum=1,
                    maximum=MAX_TOP_K,
                    value=int(config["top_k"]),
                    step=1,
                    label="Top-k segments",
                )
                run_btn = gr.Button("Search", variant="primary")
                status = gr.Markdown("")
            with gr.Column(scale=2):
                plot_out = gr.Plot(
                    label="Score over time",
                    value=empty_plot("Choose or upload a video and run a query."),
                )
                table_out = gr.Dataframe(
                    headers=TABLE_HEADERS,
                    label="Segments",
                    interactive=False,
                )
                gr.Markdown("### Top results")
                result_panels: list[tuple[Any, Any, Any, Any]] = []
                for index in range(MAX_TOP_K):
                    with gr.Column(visible=False) as panel:
                        result_md = gr.Markdown()
                        result_image = gr.Image(
                            label=f"Peak frame (result {index + 1})",
                            type="numpy",
                            height=220,
                        )
                        result_video = gr.Video(label=f"Trimmed clip (result {index + 1})")
                    result_panels.append((panel, result_md, result_image, result_video))

        def on_search(
            video_upload: str | None,
            selected_video: str | None,
            query: str,
            top_k: float,
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[Any, ...]:
            video_path = resolve_demo_video(
                video_upload, selected_video, raw_dir, excluded_path
            )
            error = validate_inputs(video_path, query)
            if error:
                return (
                    empty_plot("No results yet."),
                    [],
                    *hidden_results(result_panels),
                    f"**{error}**",
                )
            try:
                result = run_query(
                    str(video_path),
                    query.strip(),
                    int(top_k),
                    config,
                    progress=lambda fraction, desc: progress(fraction, desc=desc),
                )
            except Exception as exc:  # show a friendly message instead of a crash
                return (
                    empty_plot("The query failed."),
                    [],
                    *hidden_results(result_panels),
                    f"**Something went wrong while processing this video:** {exc}",
                )
            clips = result["clips"]
            frames = result["frames"]
            peak_times = result["peak_times"]
            table = result["table"]
            result_updates: list[dict[str, Any]] = []
            for index in range(MAX_TOP_K):
                if index < len(clips):
                    rank, start, end, score = table[index]
                    peak_time = peak_times[index] if index < len(peak_times) else start
                    frame = frames[index] if index < len(frames) else None
                    result_updates.extend(
                        [
                            gr.update(visible=True),
                            gr.update(
                                value=(
                                    f"**Result {rank}** - peak frame at {peak_time:.1f} s - "
                                    f"start {start:.2f} s, end {end:.2f} s, score {score:.4f}"
                                )
                            ),
                            gr.update(value=frame),
                            gr.update(value=clips[index]),
                        ]
                    )
                else:
                    result_updates.extend(
                        [
                            gr.update(visible=False),
                            gr.update(value=""),
                            gr.update(value=None),
                            gr.update(value=None),
                        ]
                    )
            cache_note = "cache hit" if result["cache_hit"] else "newly indexed"
            if clips:
                summary = (
                    f"Found **{len(clips)}** segment(s) for this query "
                    f"({cache_note})."
                )
            else:
                summary = (
                    "No clear match was found for this query. "
                    "Try a more specific description."
                )
            return (
                result["figure"],
                result["table"],
                *result_updates,
                summary,
            )

        panel_outputs = [
            component
            for panel in result_panels
            for component in panel
        ]
        outputs = [plot_out, table_out, *panel_outputs, status]
        inputs = [video_in, video_select, query_in, top_k_in]
        run_btn.click(on_search, inputs=inputs, outputs=outputs)
        query_in.submit(on_search, inputs=inputs, outputs=outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--excluded", default=str(DEFAULT_EXCLUDED_PATH))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    args = parser.parse_args()
    config = load_config(args.config)
    demo = build_demo(config, raw_dir=args.raw_dir, excluded_path=args.excluded)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
