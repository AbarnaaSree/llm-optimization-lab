# llm-optimization-lab
Run, store and compare LLM inference optimization experiments (Streamlit, FastAPI, SQLite, Transformers, vLLM).

**Status:** no pretrained model has been run and there are no benchmarks. See docs/STATUS.md.

## Run on Windows (PowerShell, project folder)
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-local-inference.txt
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend
In a second window:

    .\.venv\Scripts\python.exe -m streamlit run frontend/app.py
The local model download plus PyTorch needs about 1-2 GB. Start with Baseline.

## Colab (T4)
Open notebooks/colab_experiments.ipynb, run cells in order, then import the JSON files on the History page.

## Method and metric definitions
See docs/BENCHMARKING.md. API docs: http://127.0.0.1:8000/docs

## Limitations
- FlashAttention-2 cannot run on a T4. Tensor parallelism needs 2 GPUs.
- Speculative acceptance rate and output quality scoring are not measured.
- The local API has no authentication; keep it on 127.0.0.1.
- One SQLite table holds each run as JSON.
