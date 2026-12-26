# Financial news triage · is fine-tuning worth it?

An analyst needs to sort financial sentences by sentiment. Compare a low-cost TF-IDF logistic baseline with parameter-efficient transformer tuning on the same held-out sentences.

## Protocol

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) by Malo et al. is used for noncommercial research under the dataset's CC BY-NC-SA terms. Only the unanimous annotation subset is used. Exact duplicates are normalized before a seeded, stratified split. No raw headlines are committed.

The [small BERT encoder](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) uses rank-eight LoRA adapters on query and value projections, a trainable classification head and class-weighted loss. The benchmark merges the adapters, applies dynamic INT8 quantization and compares macro F1. The adapter is written to the disposable container at /tmp/adapter.

A random sentence split cannot rule out publisher or event overlap. A deployment decision needs a future-period test, class-level review and latency measurements on the actual hardware. INT8 inference after training differs from QLoRA. [GPU extension](gpu.py) provides an optional 4-bit training setup for a compatible CUDA environment.

## Reproduce

From this repository, run the same container check as [GitHub Actions](https://github.com/Saksham06/finance-lora/actions). Docker Compose downloads dependencies on first use.

~~~sh
docker compose up --build --abort-on-container-exit --exit-code-from lab
docker compose down -v
~~~

The lab runs [tests](test_lab.py) before the [experiment](run.py). The final JSON in the log records the result. Removing volumes clears only the disposable Compose project state.
