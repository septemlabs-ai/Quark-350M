from __future__ import annotations

from typing import List, Optional
from transformers import PretrainedConfig


class QuarkConfig(PretrainedConfig):
    model_type = "quark"

    def __init__(
        self,
        vocab_size: int = 49152,
        d_model: int = 1152,
        n_prelude: int = 4,
        n_core: int = 8,
        n_coda: int = 4,
        n_head: int = 18,
        n_kv_head: int = 6,
        attn_every: int = 3,
        attn_indexing: str = "global",
        slot_ram_slots: int = 16,
        slot_conv_kernel: int = 4,
        slot_chunk_size: int = 64,
        d_ff_outer: int = 2816,
        d_core_shared: int = 1024,
        n_rooms: int = 4,
        n_benches_per_room: int = 4,
        n_free_benches_per_room: int = 1,
        d_bench: int = 256,
        context_ema_decay: float = 0.9,
        dynamic_layer_gate: bool = True,
        layer_gate_init_bias: float = 1.5,
        layer_skip_threshold: float = 0.05,
        max_loops: int = 4,
        default_loops: int = 3,
        loop_valve_init: float = 0.0,
        mtp_steps: int = 4,
        max_seq: int = 8192,
        rms_eps: float = 1e-5,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        byte_open_id: int = 6,
        byte_close_id: int = 7,
        byte_offset_id: int = 16,
        tie_embeddings: bool = True,
        room_names: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_prelude = int(n_prelude)
        self.n_core = int(n_core)
        self.n_coda = int(n_coda)
        self.n_head = int(n_head)
        self.n_kv_head = int(n_kv_head)
        self.attn_every = int(attn_every)
        self.attn_indexing = str(attn_indexing)
        self.slot_ram_slots = int(slot_ram_slots)
        self.slot_conv_kernel = int(slot_conv_kernel)
        self.slot_chunk_size = int(slot_chunk_size)
        self.d_ff_outer = int(d_ff_outer)
        self.d_core_shared = int(d_core_shared)
        self.n_rooms = int(n_rooms)
        self.n_benches_per_room = int(n_benches_per_room)
        self.n_free_benches_per_room = int(n_free_benches_per_room)
        self.d_bench = int(d_bench)
        self.context_ema_decay = float(context_ema_decay)
        self.dynamic_layer_gate = bool(dynamic_layer_gate)
        self.layer_gate_init_bias = float(layer_gate_init_bias)
        self.layer_skip_threshold = float(layer_skip_threshold)
        self.max_loops = int(max_loops)
        self.default_loops = int(default_loops)
        self.loop_valve_init = float(loop_valve_init)
        self.mtp_steps = int(mtp_steps)
        self.max_seq = int(max_seq)
        self.rms_eps = float(rms_eps)
        self.byte_open_id = int(byte_open_id)
        self.byte_close_id = int(byte_close_id)
        self.byte_offset_id = int(byte_offset_id)
        self.tie_embeddings = bool(tie_embeddings)
        self.room_names = list(room_names) if room_names is not None else ["coding", "logic", "tools", "language"]

        self.hidden_size = self.d_model
        self.num_attention_heads = self.n_head
        self.num_key_value_heads = self.n_kv_head
        self.num_hidden_layers = self.n_prelude + self.n_core + self.n_coda
        self.max_position_embeddings = self.max_seq

        kwargs.pop("tie_word_embeddings", None)
        super().__init__(
            pad_token_id=int(pad_token_id),
            bos_token_id=int(bos_token_id),
            eos_token_id=int(eos_token_id),
            tie_word_embeddings=bool(tie_embeddings),
            **kwargs,
        )
