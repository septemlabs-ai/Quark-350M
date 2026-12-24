from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    repo_id = "septemlabs/Quark-350M"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        dtype=dtype,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    messages = [
        {
            "role": "user",
            "content": 'Classify this support request into strict raw JSON with keys "route" and "priority": "Production worker keeps OOMing on 8K sequences."',
        }
    ]
    input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(device)
    result = model.generate_mtp4(input_ids, max_new_tokens=128, n_loops=3)
    print("Output:", tokenizer.decode(result["new_tokens"], skip_special_tokens=True))
    print(f"MTP-4 mean tokens/pass: {result['mean_tokens_per_pass']:.3f}")


if __name__ == "__main__":
    main()
