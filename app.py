"""Gradio demo for CCTV moment retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gradio as gr
import yaml

ROOT = Path(__file__).resolve().parent
from src.demo import (  # noqa: E402
    MAX_TOP_K,
    TABLE_HEADERS,
    empty_plot,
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


def hidden_clips() -> list[dict[str, Any]]:
    """Return Gradio updates that hide and clear all clip outputs."""
    return [gr.update(visible=False, value=None) for _ in range(MAX_TOP_K)]


def build_demo(config: dict[str, Any]) -> gr.Blocks:
    """Create the Gradio Blocks demo for ``config``."""
    with gr.Blocks(title="CCTV Moment Retrieval") as demo:
        gr.Markdown(
            "# CCTV Moment Retrieval\n"
            "Upload a CCTV video and type a query. The app returns the top matching "
            "segments, a trimmed clip for each, and the score over time."
        )
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="CCTV video")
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
                plot_out = gr.Plot(label="Score over time", value=empty_plot("Upload a video and run a query."))
                table_out = gr.Dataframe(
                    headers=TABLE_HEADERS,
                    label="Segments",
                    interactive=False,
                )
        clip_outputs = [
            gr.Video(label=f"Result {index + 1}", visible=False)
            for index in range(MAX_TOP_K)
        ]

        def on_search(
            video_path: str | None,
            query: str,
            top_k: float,
            progress: gr.Progress = gr.Progress(),
        ) -> tuple[Any, ...]:
            error = validate_inputs(video_path, query)
            if error:
                return (
                    empty_plot("No results yet."),
                    [],
                    *hidden_clips(),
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
                    *hidden_clips(),
                    f"**Something went wrong while processing this video:** {exc}",
                )
            clips = result["clips"]
            clip_updates = [
                gr.update(visible=True, value=clips[index])
                if index < len(clips)
                else gr.update(visible=False, value=None)
                for index in range(MAX_TOP_K)
            ]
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
                *clip_updates,
                summary,
            )

        outputs = [plot_out, table_out, *clip_outputs, status]
        run_btn.click(
            on_search,
            inputs=[video_in, query_in, top_k_in],
            outputs=outputs,
        )
        query_in.submit(
            on_search,
            inputs=[video_in, query_in, top_k_in],
            outputs=outputs,
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a public Gradio link (off by default)")
    args = parser.parse_args()
    config = load_config(args.config)
    demo = build_demo(config)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
