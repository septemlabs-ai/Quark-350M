# Quark-350M (205B)

**[Model Weights (Hugging Face)](https://huggingface.co/septemlabs/Quark-350M)** | **[SeptemBench Suite (250 Tasks)](https://huggingface.co/collections/septemlabs/septembench-evaluation-suite-6b2bc88d9a9355da32513abb)** | **[SeptemLabs](https://septemlabs.pages.dev)** | **[X (@septemlabs)](https://x.com/septemlabs)**

**Quark-350M** is a `352,062,966`-parameter (`295.4M` non-embedding) hybrid latent-recurrent language model trained **100% from scratch on 205B tokens with 0% teacher distillation** by **Ege Kurban (SeptemLabs)**.

Rather than scaling physical parameter count or distilling outputs from frontier teacher models, Quark-350M pairs a `168M`-parameter shared **`K=3` looped core** (`FastRAM` content-gated register memory + `NoPE-GQA` exact retrieval + two-speed `HierarchicalModularFFN`) with native **lossless `MTP-4` multi-token speculative decoding** (`3.65` accepted greedy tokens per verification pass).

### Parameter & Compute Efficiency (`0.19B` Effective FLOPs/Token vs `2.61B` Models)

Looping a `168M`-parameter shared core `K=3` times with `4` Prelude and `4` Coda layers yields an effective single-pass compute footprint of only **`~0.68B` dense-equivalent parameters** (far below `1B` or `2B`). Because Quark-350M's native lossless `MTP-4` head verifies and emits an average of **`3.648` exact greedy tokens per `K=3` pass**, its amortized compute per emitted token drops to **`~0.19B` (`190M`) dense-equivalent FLOPs**, using **7.4x fewer parameters** and **~14x fewer FLOPs per emitted token** than `Gemma-2-2B-it` (`2.61B`, teacher-distilled) while outperforming it across code generation, strict JSON routing, and multi-turn tool use.

---

## Deterministic Evaluation (`350M` to `2.6B` General-Purpose Instruct Models)

All models were evaluated on `1x NVIDIA L40S` under deterministic greedy decoding (`T=0.0`, zero output post-processing or regex repair), using each model's official Hugging Face chat template and native stop tokens. Every task and verifier in the 250-task **SeptemBench** suite is publicly available under [`huggingface.co/septemlabs`](https://huggingface.co/septemlabs).

| Benchmark / Suite | SmolLM2-360M (`362M`, `4T`) | Qwen2.5-0.5B (`494M`, `18T`) | Llama-3.2-1B (`1.24B`, `9T` dist.) | SmolLM2-1.7B (`1.71B`, `11T`) | Gemma-2-2B-it (`2.61B`, dist.) | **Quark-350M (`352M`, `205B`, `0%` dist.)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SeptemBench Total (200 Blind Tasks)** | `8 / 200` | `8 / 200` | `26 / 200` | `23 / 200` | `26 / 200` | **`31 / 200`** |
| **SeptemBench-Code (100 Tasks)** | `0 / 100 (0%)` | `4 / 100 (4%)` | `9 / 100 (9%)` | `9 / 100 (9%)` | `10 / 100 (10%)` | **`15 / 100 (15%)`** |
| **Raw IDE Code Completion (20)** | `0 / 20 (0%)` | `3 / 20 (15%)` | `1 / 20 (5%)` | `0 / 20 (0%)` | `0 / 20 (0%)` | **`9 / 20 (45%)`** |
| **SeptemBench-Route (100 Tasks)** | `8 / 100 (8%)` | `4 / 100 (4%)` | **`17 / 100 (17%)`** | `14 / 100 (14%)` | `16 / 100 (16%)` | `16 / 100 (16%)` |
| **Strict Raw JSON Routing (40)** | `30 / 40 (75.0%)` | `1 / 40 (2.5%)` | `37 / 40 (92.5%)` | `3 / 40 (7.5%)` | `2 / 40 (5.0%)` | **`39 / 40 (97.5%)`** |
| **Concise Technical Q&A (20)** | `6 / 20 (30%)` | `0 / 20 (0%)` | `0 / 20 (0%)` | `2 / 20 (10%)` | `1 / 20 (5%)` | **`15 / 20 (75%)`** |
| **MBPP Sanitized (257)** | `32.68% (84)` | `33.07% (85)` | `39.69% (102)` | `49.03% (126)` | `50.58% (130)` | **`51.36% (132)`** |
| **SeptemBench-AgentOOD (50 Tasks)** | `4.0% (2)` | `0.0% (0)` | `0.0% (0)` | `10.0% (5)` | `0.0% (0)` | **`52.0% (26)`** |
| **HumanEval (164)** | `11.59% (19)` | `26.83% (44)` | `37.20% (61)` | `35.37% (58)` | `42.07% (69)` | **`43.90% (72)`** |
| **Single-Stream Speed (`1x L40S`, `Batch=1`)** | `82.0 tok/s` | `101.1 tok/s` | `140.7 tok/s` | `102.7 tok/s` | `62.7 tok/s` | **`326.5 tok/s`** |

Additional zero-shot greedy math baseline: **`26.33%` (`79 / 300`)** on `GSM8K` (`0-shot`, `T=0.0`, `0%` distillation), compared against `7.43%` (`5-shot`) on `SmolLM2-360M-Instruct` and `23.90%` (`5-shot`) on `Gemma 2 2B`.

On `1x NVIDIA B200` (`Batch=1`, `BF16`), SeptemLabs' proprietary Blackwell inference engine achieves **`1,999.4 tok/s` sustained** and **`2,267.6 tok/s` peak** single-stream throughput. *(Note: This repository provides the reference PyTorch `AutoModelForCausalLM` + lossless `MTP-4` implementation; the proprietary B200 Mega-Graph inference engine is available exclusively under commercial licensing.)*

---

## Intended Scope

Quark-350M is engineered specifically as a compact **code generation, Raw IDE completion, strict schema/JSON routing, multi-turn workspace tool-calling, and concise technical reasoning** engine. At `352M` parameters (`~704 MB` in `BF16`), it is not designed as a broad open-domain trivia or creative writing chatbot.

---

## Architecture Summary

| Parameter | Specification |
| :--- | :--- |
| **Total / Non-Embedding Parameters** | `352,062,966` / `295,439,862` (`tie_embeddings=True`) |
| **Layer Topology** | `4` Prelude + `8` Shared Core (`K=3` default loops, `32` effective layers) + `4` Coda |
| **Sequence Mixers (`2:1` Hybrid)** | `FastRAM` content-gated bounded linear scan (`2.3 KB` fixed state/layer) + RoPE-free `NoPE-GQA` (`18` Q / `6` KV heads) |
| **Core Feed-Forward (`HierarchicalModularFFN`)** | `1024` always-on Shared Core + `4` Context-EMA Rooms x `4` Token-Gated Sub-Benches (`d_bench=256`, `5120` total Core FFN width) |
| **Speculative Head (`MTP-4`)** | Main `t+1` head + `3` trained lookahead heads (`t+2, t+3, t+4`), lossless greedy verification (`3.648` mean tok/pass) |
| **Context Length & Vocabulary** | `8,192` tokens, `49,152` Hybrid Byte-Level BPE (`single-digit` numbers, atomic code indents, active `<|byte|>` mode) |
| **Pretraining Corpus** | `205B` tokens from scratch, `0%` synthetic teacher distillation |

---

## Quickstart (`transformers`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "septemlabs/Quark-350M"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    trust_remote_code=True,
).to("cuda" if torch.cuda.is_available() else "cpu")
model.eval()

# 1. Chat / Code / JSON Routing mode (uses lossless MTP-4 greedy speculative decoding automatically)
messages = [
    {
        "role": "user",
        "content": "Write a Python function `topological_sort(graph: dict[str, list[str]]) -> list[str]` that raises ValueError on cycles.",
    }
]
input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)

res = model.generate_mtp4(input_ids, max_new_tokens=384, n_loops=3)
print(tokenizer.decode(res["new_tokens"], skip_special_tokens=True))
print(f"MTP-4 mean tokens/pass: {res['mean_tokens_per_pass']}")

# 2. Raw IDE Code Completion mode (prepend BOS token without chat wrapper)
raw_prefix = "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
raw_ids = tokenizer(raw_prefix, return_tensors="pt", add_special_tokens=True)["input_ids"].to(model.device)
out_ids = model.generate(raw_ids, max_new_tokens=192, do_sample=False)
print(tokenizer.decode(out_ids[0], skip_special_tokens=True))
```

---

## Open Benchmark Reproduction (`SeptemBench`)

All `250` blind evaluation tasks and standalone Python verifiers are hosted openly on Hugging Face:
- [`septemlabs/SeptemBench-Code`](https://huggingface.co/datasets/septemlabs/SeptemBench-Code) (`100` execution-verified coding, debugging, Raw IDE, multi-turn, and sandbox agent tasks)
- [`septemlabs/SeptemBench-Route`](https://huggingface.co/datasets/septemlabs/SeptemBench-Route) (`100` strict raw JSON routing, constraint compliance, and grounded synthesis tasks)
- [`septemlabs/SeptemBench-AgentOOD`](https://huggingface.co/datasets/septemlabs/SeptemBench-AgentOOD) (`50` zero-shot out-of-distribution multi-turn workspace tool tasks)

---

## License & Commercial Partnership

Quark-350M weights and code in this repository are released under the **[SeptemLabs Non-Commercial & Anti-Distillation License v1.0](LICENSE)**:
- **Permitted:** Academic research, personal non-commercial testing, and public benchmark verification.
- **Prohibited without a Commercial License:** Any commercial production deployment, paid or free commercial API/cloud hosting, SaaS or internal enterprise integration, and any training or distillation of other models using Quark-350M outputs or logits.

For **commercial hosting & enterprise licensing**, access to the **`2,268 tok/s` NVIDIA B200 inference engine**, or **co-development partnerships on upcoming `Quark-1B+` scales**, contact SeptemLabs directly via DM on X at [**@septemlabs**](https://x.com/septemlabs) or visit [**septemlabs.pages.dev**](https://septemlabs.pages.dev).

---

## Citation

```bibtex
@misc{kurban2026quark350m,
  title  = {Quark-350M: Looped K=3 FastRAM Architecture with Lossless MTP-4 Speculative Decoding Trained from Scratch on 205B Tokens},
  author = {Ege Kurban},
  year   = {2026},
  month  = {December},
  organization = {SeptemLabs},
  url    = {https://huggingface.co/septemlabs/Quark-350M}
}
```
