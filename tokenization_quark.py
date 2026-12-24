from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]
from tokenizers import Tokenizer
from transformers import BatchEncoding, PreTrainedTokenizer

SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|byte|>",
    "<|/byte|>",
    "[PLAN]",
    "[TOOL_CALL]",
    "[TOOL_RESULT]",
    "[OBSERVATION]",
    "[FINAL]",
    "[ACTION]",
    "<|room|>",
    "<|bench|>",
)
BYTE_OFFSET_ID = 16
_BYTE_SPAN_RE = re.compile(r"<\|byte\|>(.*?)<\|/byte\|>", re.DOTALL)


class QuarkTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "quark_bpe.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        vocab_file: str,
        pad_token: str = "<|pad|>",
        bos_token: str = "<|bos|>",
        eos_token: str = "<|eos|>",
        unk_token: str = "<|pad|>",
        **kwargs: Any,
    ) -> None:
        self.vocab_file = str(vocab_file)
        self._rust_tok = Tokenizer.from_file(self.vocab_file)
        self._vocab_dict: Dict[str, int] = dict(self._rust_tok.get_vocab())
        self._id_to_tok: Dict[int, str] = {int(v): k for k, v in self._vocab_dict.items()}
        self.byte_open_id = int(self._vocab_dict["<|byte|>"])
        self.byte_close_id = int(self._vocab_dict["<|/byte|>"])

        for k in ("pad_token", "bos_token", "eos_token", "unk_token"):
            kwargs.pop(k, None)

        super().__init__(
            pad_token=pad_token,
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._vocab_dict)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._vocab_dict)

    def _encode_byte_span(self, text: str) -> List[int]:
        raw_ids = [BYTE_OFFSET_ID + b for b in text.encode("utf-8")]
        return [self.byte_open_id] + raw_ids + [self.byte_close_id]

    def encode_raw(self, text: str) -> List[int]:
        if not text:
            return []
        if "<|byte|>" not in text:
            return list(self._rust_tok.encode(text, add_special_tokens=False).ids)
        out: List[int] = []
        pos = 0
        for m in _BYTE_SPAN_RE.finditer(text):
            if m.start() > pos:
                out.extend(self._rust_tok.encode(text[pos : m.start()], add_special_tokens=False).ids)
            out.extend(self._encode_byte_span(m.group(1)))
            pos = m.end()
        if pos < len(text):
            out.extend(self._rust_tok.encode(text[pos:], add_special_tokens=False).ids)
        return out

    def _tokenize(self, text: str, **kwargs: Any) -> List[str]:
        return [self._id_to_tok[i] for i in self.encode_raw(text)]

    def _convert_token_to_id(self, token: str) -> int:
        return int(self._vocab_dict.get(token, 0))

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_tok.get(int(index), "<|pad|>")

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        ids = [self._convert_token_to_id(t) for t in tokens]
        return self.decode_raw(ids, skip_special_tokens=False, strip_byte_markers=True)

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: List[int],
        token_ids_1: Optional[List[int]] = None,
    ) -> List[int]:
        bos = int(self.bos_token_id) if self.bos_token_id is not None else 1
        out = list(token_ids_0)
        if not out or out[0] != bos:
            out = [bos] + out
        if token_ids_1 is not None:
            out.extend(token_ids_1)
        return out

    def decode_raw(
        self,
        ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
        strip_byte_markers: bool = True,
    ) -> str:
        buf = bytearray()
        bpe_run: List[int] = []
        pad_id = int(self.pad_token_id or 0)
        bos_id = int(self.bos_token_id or 1)
        eos_id = int(self.eos_token_id or 2)

        def _flush_bpe() -> None:
            if bpe_run:
                buf.extend(self._rust_tok.decode(bpe_run, skip_special_tokens=False).encode("utf-8"))
                bpe_run.clear()

        for tid in ids:
            t_int = int(tid)
            if skip_special_tokens and t_int in (pad_id, bos_id, eos_id):
                continue
            if strip_byte_markers and t_int in (self.byte_open_id, self.byte_close_id):
                continue
            if BYTE_OFFSET_ID <= t_int < BYTE_OFFSET_ID + 256:
                _flush_bpe()
                buf.append(t_int - BYTE_OFFSET_ID)
            else:
                bpe_run.append(t_int)
        _flush_bpe()
        return buf.decode("utf-8", errors="replace")

    def decode(
        self,
        token_ids: Union[int, List[int], torch.Tensor],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: Optional[bool] = False,
        strip_byte_markers: bool = True,
        **kwargs: Any,
    ) -> str:
        if (torch is not None and isinstance(token_ids, torch.Tensor)):
            flat = token_ids.detach().cpu().view(-1).tolist()
        elif isinstance(token_ids, int):
            flat = [token_ids]
        else:
            flat = [int(x) for x in token_ids]
        return self.decode_raw(
            flat,
            skip_special_tokens=bool(skip_special_tokens),
            strip_byte_markers=bool(strip_byte_markers),
        )

    def apply_chat_template(
        self,
        conversation: Sequence[Dict[str, Any]],
        chat_template: Optional[str] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        return_tensors: Optional[str] = None,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> Any:
        bos_id = int(self.bos_token_id or 1)
        eos_id = int(self.eos_token_id or 2)
        ids: List[int] = [bos_id]
        text_parts: List[str] = ["<|bos|>"]

        for msg in conversation:
            role = str(msg.get("role", "user")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            if role == "system":
                seg = f"System: {content}\n\n"
                ids.extend(self.encode_raw(seg))
                text_parts.append(seg)
            elif role == "user":
                seg = f"User: {content}\n\n"
                ids.extend(self.encode_raw(seg))
                text_parts.append(seg)
            elif role in ("tool", "tool_result", "observation"):
                seg = f"[TOOL_RESULT]\n{content}\n\n"
                ids.extend(self.encode_raw(seg))
                text_parts.append(seg)
            elif role == "assistant":
                ids.extend(self.encode_raw("Assistant: "))
                ids.extend(self.encode_raw(content))
                ids.append(eos_id)
                ids.extend(self.encode_raw("\n\n"))
                text_parts.append(f"Assistant: {content}<|eos|>\n\n")

        if add_generation_prompt:
            ids.extend(self.encode_raw("Assistant: "))
            text_parts.append("Assistant: ")

        if not tokenize:
            return "".join(text_parts)

        if return_tensors == "pt":
            inp = torch.tensor([ids], dtype=torch.long)
            if return_dict:
                return BatchEncoding({"input_ids": inp, "attention_mask": torch.ones_like(inp)})
            return inp
        if return_dict:
            return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
        return ids

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> Tuple[str]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = (f"{filename_prefix}-" if filename_prefix else "") + "quark_bpe.json"
        dst = out_dir / fname
        if os.path.abspath(self.vocab_file) != os.path.abspath(str(dst)):
            dst.write_bytes(Path(self.vocab_file).read_bytes())
        return (str(dst),)
