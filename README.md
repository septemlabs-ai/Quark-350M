# Quark-350M

[Hugging Face Weights](https://huggingface.co/septemlabs/Quark-350M) | [SeptemBench Suite](https://huggingface.co/septemlabs) | [SeptemLabs](https://septemlabs.pages.dev) | [X @septemlabs](https://x.com/septemlabs)

**Quark-350M** is a 352M-parameter hybrid latent-recurrent language model trained from scratch on 205B tokens with zero teacher distillation by Ege Kurban at SeptemLabs.

Instead of scaling parameter count or distilling frontier teachers, Quark-350M loops a 168M-parameter shared core three times with `FastRAM` content-gated linear memory, `NoPE-GQA` retrieval, and `HierarchicalModularFFN`, paired with native lossless `MTP-4` multi-token decoding that emits 3.65 exact greedy tokens per pass at **0.19B effective FLOPs/token**. It uses **7.4x fewer parameters** and **14x fewer FLOPs per token** than Gemma-2-2B-it while outperforming it on coding, tool use, and strict JSON routing.

## Evaluation

Deterministic greedy decoding at temperature 0.0 on a single NVIDIA L40S using official Hugging Face chat templates and zero output post-processing. All 250 blind tasks and verifiers are open at [huggingface.co/septemlabs](https://huggingface.co/septemlabs).

| Benchmark | **Quark-350M** | Gemma-2-2B-it | Llama-3.2-1B | SmolLM2-1.7B | Qwen2.5-0.5B | SmolLM2-360M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Parameters | **352M** | 2.61B | 1.24B | 1.71B | 494M | 362M |
| Pretraining | **205B, 0% dist.** | Distilled | 9T, Distilled | 11T | 18T | 4T |
| **SeptemBench Total, 200** | **31 / 200** | 26 / 200 | 26 / 200 | 23 / 200 | 8 / 200 | 8 / 200 |
| SeptemBench-Code, 100 | **15%** | 10% | 9% | 9% | 4% | 0% |
| Raw IDE Completion, 20 | **45%** | 0% | 5% | 0% | 15% | 0% |
| SeptemBench-Route, 100 | 16% | 16% | **17%** | 14% | 4% | 8% |
| Strict Raw JSON Routing, 40 | **97.5%** | 5.0% | 92.5% | 7.5% | 2.5% | 75.0% |
| Concise Technical Q&A, 20 | **75%** | 5% | 0% | 10% | 0% | 30% |
| SeptemBench-AgentOOD, 50 | **52.0%** | 0.0% | 0.0% | 10.0% | 0.0% | 4.0% |
| HumanEval, 164 | **43.9%** | 42.1% | 37.2% | 35.4% | 26.8% | 11.6% |
| MBPP Sanitized, 257 | **51.4%** | 50.6% | 39.7% | 49.0% | 33.1% | 32.7% |
| L40S Speed, Batch 1 | **326.5 tok/s** | 62.7 tok/s | 140.7 tok/s | 102.7 tok/s | 101.1 tok/s | 82.0 tok/s |

Zero-shot greedy GSM8K reaches **26.3%** vs 23.9% 5-shot on Gemma-2-2B and 7.4% 5-shot on SmolLM2-360M. On a single NVIDIA B200 in BF16, SeptemLabs' private Blackwell and native C++ inference stack reaches **1,999 tok/s sustained** and **2,268 tok/s peak** single-stream throughput.

## Architecture

| Component | Specification |
| :--- | :--- |
| Parameters | 352,062,966 total and 295,439,862 non-embedding with tied embeddings |
| Topology | 4 Prelude + 8 Shared Core x 3 loops for 32 effective layers + 4 Coda |
| Sequence Mixers | 2 to 1 hybrid of `FastRAM` linear scan at 2.3 KB state/layer and `NoPE-GQA` at 18Q / 6KV |
| Feed-Forward | `HierarchicalModularFFN` with 1024 shared core + 4x4 gated sub-benches at 5120 total width |
| Decoding Head | Lossless `MTP-4` multi-token speculative verification averaging 3.648 tokens/pass |
| Context & Vocab | 8,192 context length, 49,152 hybrid byte-level BPE |
| Scope | Compact code generation, raw IDE completion, strict JSON routing, and workspace tool use |

## Quickstart

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "septemlabs/Quark-350M"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, trust_remote_code=True).to(device).eval()

messages = [{"role": "user", "content": "Write a Python topological_sort(graph) function that raises ValueError on cycles."}]
input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)

res = model.generate_mtp4(input_ids, max_new_tokens=384, n_loops=3)
print(tokenizer.decode(res["new_tokens"], skip_special_tokens=True))
```

For raw mid-file IDE completion, tokenize code prefixes directly with `add_special_tokens=True` without applying the chat template.

## SeptemBench Datasets

- [SeptemBench-Code](https://huggingface.co/datasets/septemlabs/SeptemBench-Code) covers 100 execution-verified coding, debugging, raw IDE, and workspace agent tasks
- [SeptemBench-Route](https://huggingface.co/datasets/septemlabs/SeptemBench-Route) covers 100 strict JSON routing, format compliance, and grounded technical Q&A tasks
- [SeptemBench-AgentOOD](https://huggingface.co/datasets/septemlabs/SeptemBench-AgentOOD) covers 50 zero-shot out-of-distribution multi-turn tool and injection-resistance tasks

## License & Enterprise Access

Released under the [SeptemLabs Non-Commercial & Anti-Distillation License v1.0](LICENSE) for academic research, personal evaluation, and benchmark verification. Commercial deployment, hosted inference, and model distillation require a commercial license.

For commercial licensing, the private zero-Python C++ and 2,268 tok/s NVIDIA B200 inference runtimes, or custom sovereign model training, request access at [septemlabs.pages.dev](https://septemlabs.pages.dev) or contact [@septemlabs](https://x.com/septemlabs).

## Citation

```bibtex
@misc{kurban2026quark350m,
  title        = {Quark-350M Looped Latent-Recurrent Language Model with Lossless MTP-4 Decoding},
  author       = {Ege Kurban},
  year         = {2026},
  organization = {SeptemLabs},
  url          = {https://huggingface.co/septemlabs/Quark-350M}
}
```
