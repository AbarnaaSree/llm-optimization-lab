# Environment report, 25 December 2026 (Phase 1 verification)

**No model has been loaded or run. No technique is verified.**

## What has been checked
| Source | Findings | What it is not |
|---|---|---|
| Claude's sandbox | Ubuntu 24.04, Python 3.12.3, 1 core, 3.9 GB RAM, about 9 GB disk, no GPU. 11 mocked unit tests pass | Not your laptop or Colab |
| Google's published Colab image info (github.com/googlecolab/backend-info) | Ubuntu 24.04.5, Python 3.13.18; CPU package list has torch 2.14.1, transformers 5.24.1, accelerate 1.16.0, no flash-attn; GPU system list has CUDA 13.0 libraries | A snapshot, not your session. Says nothing about which GPU you get |
| Dependency resolution (metadata only, wheels only) | requirements.txt resolves for Windows, Python 3.11-3.14. requirements-gpu.txt resolves for Windows and Linux on 3.13. requirements-vllm.txt resolves for Linux 3.13 (torch 2.14.0, transformers 5.25.1) | Not an install or an import |
| Your laptop | Pending | |
| Your Colab session | Pending | |

## Verify on your Windows laptop (PowerShell, in the project folder)
    py --list
    py backend\app\core\hardware.py --out results\local_hardware.json
    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pytest -q

Use `python` if `py` is missing. Python must be 3.11 or newer. No PyTorch or
model is installed. Send local_hardware.json and the last pytest line.

## Verify on Colab (select a GPU runtime first; one notebook cell each)
    from google.colab import files; files.upload()   # choose the zip
    !unzip -oq llm-optimization-lab.zip
    %cd llm-optimization-lab
    !python backend/app/core/hardware.py --out /content/colab_hardware.json
    !nvidia-smi
    !pytest -q
    !pip install --dry-run -r requirements-gpu.txt | tail -n 3
    !pip install -q uv
    !uv pip compile requirements-vllm.txt --only-binary :all: -o /content/vllm-lock.txt -q && grep -E "^(torch|transformers|vllm)==" /content/vllm-lock.txt

Only uv (a small tool) is installed. Send colab_hardware.json and the output of
the last five commands. In the dry run, check whether torch would be replaced.

## Technique compatibility (all unconfirmed until run)
| Technique | Windows laptop | Colab GPU |
|---|---|---|
| KV cache | Likely, CPU is enough | Likely |
| Quantization (INT8/4-bit) | Only with an NVIDIA GPU | Likely |
| Sliding window | Depends on memory for the model | Likely in 4-bit |
| Speculative decoding | Possible, slow on CPU | Likely |
| FlashAttention-2 | Not planned | Only compute capability 8.0+ (not T4) |
| PagedAttention | Not natively (vLLM needs Linux) | Needs 7.5+ and a suitable driver |
| Continuous batching | Not natively | Same as PagedAttention |
| MoE | Unlikely without a large GPU | Likely in 4-bit, size to confirm |
| Tensor parallelism | Needs 2+ GPUs | Needs 2+ GPUs; a single-GPU session cannot |

## Baseline candidates (confirm after hardware results)
| Situation | Model | Weights |
|---|---|---|
| First pipeline check, any machine | HuggingFaceTB/SmolLM2-135M-Instruct | 269 MB |
| Reported baseline, 8 GB+ RAM or a GPU | Qwen/Qwen2.5-0.5B-Instruct | about 1 GB (not re-checked) |
