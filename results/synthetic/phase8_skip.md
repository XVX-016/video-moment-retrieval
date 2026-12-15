# Phase 8 (optional): VLM reranking — skipped

Status: skipped, as allowed by `docs/goals.md` ("Skip if GPU memory is insufficient").
The idea is listed as future work.

## Facts checked
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8.0 GB total VRAM, 6.9 GB free at check time.
- Smallest Qwen2.5-VL variant: `Qwen/Qwen2.5-VL-3B-Instruct`.
- BF16 weights on Hugging Face: 7.51 GB in two safetensors files (6.99 GiB of weights alone,
  measured with the Hugging Face API).
- Weights alone already exceed the 6.9 GB free VRAM. The vision tower, activations and KV
  cache need more memory on top, so BF16 inference does not fit this laptop GPU.
- The 3B model download is also over the 1 GB limit in `docs/rules.md`, which needs your
  approval first.

## Options for later
- Run a 4-bit quantized build of Qwen2.5-VL-3B (about 2 GB download, needs a new
  dependency such as bitsandbytes or llama.cpp) on this GPU.
- Run BF16 on a larger GPU (12 GB or more).
- Keep Phase 8 skipped for the report and list VLM reranking as future work.
