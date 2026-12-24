from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_quark import QuarkConfig


_HAS_NATIVE_RMS_NORM = hasattr(F, "rms_norm")


def _detect_sdpa_gqa() -> bool:
    try:
        parts = torch.__version__.split("+")[0].split(".")
        return (int(parts[0]), int(parts[1])) >= (2, 5)
    except Exception:
        return False


_SDPA_SUPPORTS_GQA = _detect_sdpa_gqa()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_NATIVE_RMS_NORM:
            return F.rms_norm(x, (self.dim,), self.weight.to(x.dtype), self.eps)
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


def parallel_linear_scan(
    decay: torch.Tensor,
    inp: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    seq_len = int(inp.shape[-2])
    if seq_len == 0:
        out_state = (
            init_state.float()
            if init_state is not None
            else torch.zeros_like(inp[..., 0, :], dtype=torch.float32)
        )
        return inp.float(), out_state

    d = decay.float()
    b = inp.float()
    stride = 1
    while stride < seq_len:
        if d.ndim == b.ndim:
            d_hi = d[..., stride:, :]
            d_lo = d[..., :-stride, :]
            b_hi = b[..., stride:, :]
            b_lo = b[..., :-stride, :]
            b = torch.cat([b[..., :stride, :], d_hi * b_lo + b_hi], dim=-2)
            d = torch.cat([d[..., :stride, :], d_hi * d_lo], dim=-2)
        else:
            d_hi = d[..., stride:]
            d_lo = d[..., :-stride]
            b_hi = b[..., stride:, :]
            b_lo = b[..., :-stride, :]
            b = torch.cat([b[..., :stride, :], d_hi.unsqueeze(-1) * b_lo + b_hi], dim=-2)
            d = torch.cat([d[..., :stride], d_hi * d_lo], dim=-1)
        stride *= 2

    if init_state is not None:
        s0 = init_state.float().unsqueeze(-2)
        states = (d * s0 + b) if d.ndim == b.ndim else (d.unsqueeze(-1) * s0 + b)
    else:
        states = b
    return states, states[..., -1, :]


def causal_context_ema(x: torch.Tensor, decay: float = 0.90) -> torch.Tensor:
    bsz, seq_len, _ = x.shape
    d_val = float(decay)
    d = torch.full((bsz, seq_len), d_val, dtype=torch.float32, device=x.device)
    inp = (1.0 - d_val) * x.float()
    states, _ = parallel_linear_scan(d, inp, init_state=None)
    return states.to(x.dtype)


class FastRAMLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int = 1,
        *,
        n_slots: int = 16,
        conv_kernel: int = 4,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.conv_kernel = int(conv_kernel)
        self._n_slots = int(n_slots)
        self._chunk_size = int(chunk_size)

        self.conv_weight = nn.Parameter(torch.zeros(self.conv_kernel, self.d_model))
        self.conv_bias = nn.Parameter(torch.zeros(self.d_model))

        self.g_rank = min(128, max(16, self.d_model // 8))
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_model + self.g_rank, bias=False)
        self.g_up = nn.Linear(self.g_rank, self.d_model, bias=True)
        self.out_norm = RMSNorm(self.d_model)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def _causal_local_mix(self, x: torch.Tensor) -> torch.Tensor:
        w = self.conv_weight.to(x.dtype)
        seq_len = int(x.shape[1])
        k_pad = self.conv_kernel - 1
        if k_pad <= 0 or seq_len == 0:
            return F.silu(x * w[0] + self.conv_bias.to(x.dtype))
        x_pad = F.pad(x, (0, 0, k_pad, 0))
        y = x_pad[:, k_pad : k_pad + seq_len, :] * w[0] + self.conv_bias.to(x.dtype)
        for k in range(1, self.conv_kernel):
            off = k_pad - k
            y = y + x_pad[:, off : off + seq_len, :] * w[k]
        return F.silu(y)

    def forward(
        self,
        x: torch.Tensor,
        *,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._causal_local_mix(x)
        v_val, r_log, g_low = torch.split(
            self.in_proj(h),
            [self.d_model, self.d_model, self.g_rank],
            dim=-1,
        )
        g_log = self.g_up(g_low)
        g = torch.sigmoid(g_log.float())
        v = v_val.float()
        r = F.silu(r_log.float())
        states, final_reg = parallel_linear_scan(1.0 - g, g * v, init_state=state)
        y = (r * states).to(x.dtype)
        return self.o_proj(self.out_norm(y)), final_reg


class NoPEGQAAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, n_kv_head: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.n_kv_head = int(n_kv_head)
        self.d_head = self.d_model // self.n_head
        self.n_rep = self.n_head // self.n_kv_head
        self._q_dim = self.n_head * self.d_head
        self._kv_dim = self.n_kv_head * self.d_head

        self.qkv_proj = nn.Linear(self.d_model, self._q_dim + 2 * self._kv_dim, bias=False)
        self.o_proj = nn.Linear(self._q_dim, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        n_tot_h = self.n_head + 2 * self.n_kv_head
        qkv_t = qkv.view(bsz, seq_len, n_tot_h, self.d_head).transpose(1, 2).contiguous()
        q = self.q_norm(qkv_t[:, : self.n_head])
        k = self.k_norm(qkv_t[:, self.n_head : self.n_head + self.n_kv_head])
        v = qkv_t[:, self.n_head + self.n_kv_head :]

        if _SDPA_SUPPORTS_GQA and self.n_rep > 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class SwiGLUMlp(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class HierarchicalModularFFN(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_shared: int,
        n_rooms: int,
        n_benches_per_room: int,
        d_bench: int,
        *,
        context_ema_decay: float = 0.90,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_shared = int(d_shared)
        self.d_bench = int(d_bench)
        self.context_ema_decay = float(context_ema_decay)
        self.n_rooms = int(n_rooms)
        self.bench_room_ids: List[int] = [
            r for r in range(self.n_rooms) for _ in range(int(n_benches_per_room))
        ]
        n_benches = len(self.bench_room_ids)

        self.core_gate_up = nn.Linear(self.d_model, 2 * self.d_shared, bias=False)
        self.core_down = nn.Linear(self.d_shared, self.d_model, bias=False)

        self.bench_gate_up = nn.ModuleList(
            [nn.Linear(self.d_model, 2 * self.d_bench, bias=False) for _ in range(n_benches)]
        )
        self.bench_down = nn.ModuleList(
            [nn.Linear(self.d_bench, self.d_model, bias=False) for _ in range(n_benches)]
        )

        self.room_gate_weights = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.d_model)) for _ in range(self.n_rooms)]
        )
        self.room_gate_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(self.n_rooms)]
        )
        self.bench_gate_weights = nn.ParameterList(
            [nn.Parameter(torch.zeros(self.d_model)) for _ in range(n_benches)]
        )
        self.bench_gate_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1)) for _ in range(n_benches)]
        )

    @property
    def n_benches(self) -> int:
        return len(self.bench_room_ids)

    def forward(
        self,
        x: torch.Tensor,
        *,
        ctx_ema: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        c_t = ctx_ema if ctx_ema is not None else causal_context_ema(x, decay=self.context_ema_decay)

        w_room = torch.stack([w for w in self.room_gate_weights], dim=0).to(c_t.dtype)
        b_room = torch.cat([b for b in self.room_gate_biases], dim=0).to(c_t.dtype)
        room_gates = torch.sigmoid(F.linear(c_t, w_room, b_room).float())

        w_bench = torch.stack([w for w in self.bench_gate_weights], dim=0).to(x.dtype)
        b_bench = torch.cat([b for b in self.bench_gate_biases], dim=0).to(x.dtype)
        bench_gates = torch.sigmoid(F.linear(x, w_bench, b_bench).float())

        room_idx = torch.tensor(self.bench_room_ids, dtype=torch.long, device=x.device)
        eff_gates = (room_gates.index_select(-1, room_idx) * bench_gates).to(x.dtype)

        d_s = self.d_shared
        d_b = self.d_bench
        c_gu = self.core_gate_up.weight
        b_gus = [m.weight for m in self.bench_gate_up]
        w_all_gu = torch.cat([c_gu[:d_s]] + [w[:d_b] for w in b_gus] + [c_gu[d_s:]] + [w[d_b:] for w in b_gus], dim=0)
        w_all_dn = torch.cat([self.core_down.weight] + [m.weight for m in self.bench_down], dim=1)

        g_all, u_all = F.linear(x, w_all_gu.to(x.dtype)).chunk(2, dim=-1)
        n_m = self.n_benches
        eff_exp = (
            eff_gates.unsqueeze(-1)
            .expand(bsz, seq_len, n_m, d_b)
            .reshape(bsz, seq_len, n_m * d_b)
        )
        gate_full = F.pad(eff_exp, (d_s, 0), value=1.0)
        h_all = (F.silu(g_all) * u_all) * gate_full
        return F.linear(h_all, w_all_dn.to(x.dtype))


class QuarkLayer(nn.Module):
    def __init__(
        self,
        cfg: QuarkConfig,
        *,
        use_attention: bool,
        modular_ffn: bool,
        dynamic_layer_gate: bool = False,
    ) -> None:
        super().__init__()
        self.use_attention = bool(use_attention)
        self.modular_ffn = bool(modular_ffn)
        self.has_dynamic_layer_gate = bool(dynamic_layer_gate)

        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)

        if self.use_attention:
            self.mixer: nn.Module = NoPEGQAAttention(cfg.d_model, cfg.n_head, cfg.n_kv_head)
        else:
            self.mixer = FastRAMLayer(
                cfg.d_model,
                cfg.n_head,
                n_slots=cfg.slot_ram_slots,
                conv_kernel=cfg.slot_conv_kernel,
                chunk_size=cfg.slot_chunk_size,
            )

        if self.modular_ffn:
            self.ffn: nn.Module = HierarchicalModularFFN(
                d_model=cfg.d_model,
                d_shared=cfg.d_core_shared,
                n_rooms=cfg.n_rooms,
                n_benches_per_room=cfg.n_benches_per_room,
                d_bench=cfg.d_bench,
                context_ema_decay=cfg.context_ema_decay,
            )
        else:
            self.ffn = SwiGLUMlp(cfg.d_model, cfg.d_ff_outer)

        if self.has_dynamic_layer_gate:
            self.layer_gate_proj: Optional[nn.Linear] = nn.Linear(cfg.d_model, 1, bias=True)
            self.layer_res_scale: Optional[nn.Parameter] = nn.Parameter(torch.ones(1, dtype=torch.float32))
        else:
            self.layer_gate_proj = None
            self.layer_res_scale = None

    def forward(self, x: torch.Tensor, *, ctx_ema: Optional[torch.Tensor] = None) -> torch.Tensor:
        scale: Optional[torch.Tensor] = None
        if self.has_dynamic_layer_gate and self.layer_gate_proj is not None and self.layer_res_scale is not None:
            wg = self.layer_gate_proj.weight.to(x.dtype)
            bg = self.layer_gate_proj.bias.to(x.dtype) if self.layer_gate_proj.bias is not None else None
            layer_g = torch.sigmoid(F.linear(x, wg, bg).float()).to(x.dtype)
            scale = layer_g * self.layer_res_scale.to(x.dtype)

        h1 = self.norm1(x)
        if self.use_attention:
            m_delta = self.mixer(h1)
        else:
            m_delta, _ = self.mixer(h1)

        x_mid = (x + scale * m_delta) if scale is not None else (x + m_delta)
        h2 = self.norm2(x_mid)
        if self.modular_ffn:
            assert isinstance(self.ffn, HierarchicalModularFFN)
            f_delta = self.ffn(h2, ctx_ema=ctx_ema)
        else:
            f_delta = self.ffn(h2)
        return (x_mid + scale * f_delta) if scale is not None else (x_mid + f_delta)


class MTPBlock(nn.Module):
    def __init__(self, d_model: int, rms_eps: float = 1e-5) -> None:
        super().__init__()
        self.norm_h = RMSNorm(d_model, eps=rms_eps)
        self.norm_e = RMSNorm(d_model, eps=rms_eps)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.norm_out = RMSNorm(d_model, eps=rms_eps)

    def forward(self, h_prev: torch.Tensor, next_tok_emb: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.norm_h(h_prev), self.norm_e(next_tok_emb)], dim=-1)
        return self.norm_out(h_prev + self.proj(cat))


@dataclass
class _FastRAMSlot:
    conv_buf: torch.Tensor
    reg: torch.Tensor
    hist_conv: Optional[List[torch.Tensor]] = None
    hist_reg: Optional[List[torch.Tensor]] = None
    static_hist_conv: Optional[torch.Tensor] = None
    static_hist_reg: Optional[torch.Tensor] = None


@dataclass
class _KVSlot:
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    seq_pos: int = 0


@dataclass
class _EMASlot:
    state: torch.Tensor
    hist_state: Optional[List[torch.Tensor]] = None
    static_hist_state: Optional[torch.Tensor] = None


class _PackedModularFFN:
    def __init__(self, ffn: HierarchicalModularFFN, *, dtype: torch.dtype) -> None:
        self.d_model = ffn.d_model
        self.d_shared = ffn.d_shared
        self.d_bench = ffn.d_bench
        self.n_rooms = ffn.n_rooms
        self.n_benches = ffn.n_benches
        dev = ffn.core_gate_up.weight.device

        self.w_room_f32 = torch.stack([w.detach().float() for w in ffn.room_gate_weights], dim=0)
        self.b_room_f32 = torch.cat([b.detach().float() for b in ffn.room_gate_biases], dim=0)
        self.w_bench_f32 = torch.stack([w.detach().float() for w in ffn.bench_gate_weights], dim=0)
        self.b_bench_f32 = torch.cat([b.detach().float() for b in ffn.bench_gate_biases], dim=0)
        self.room_idx = torch.tensor(ffn.bench_room_ids, dtype=torch.long, device=dev)

        d_s = self.d_shared
        d_b = self.d_bench
        core_gu = ffn.core_gate_up.weight.detach()
        w_gates = [core_gu[:d_s]] + [m.weight.detach()[:d_b] for m in ffn.bench_gate_up]
        w_ups = [core_gu[d_s:]] + [m.weight.detach()[d_b:] for m in ffn.bench_gate_up]
        self.w_all_gu = torch.cat(w_gates + w_ups, dim=0).to(dtype).contiguous()
        self.w_all_dn = torch.cat(
            [ffn.core_down.weight.detach()] + [m.weight.detach() for m in ffn.bench_down],
            dim=1,
        ).to(dtype).contiguous()

    def forward(self, x: torch.Tensor, ctx_ema: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        x_w = x.to(self.w_all_gu.dtype)
        ctx_f = ctx_ema.float()
        x_f = x.float()
        room_gates = torch.sigmoid(F.linear(ctx_f, self.w_room_f32, self.b_room_f32))
        bench_gates = torch.sigmoid(F.linear(x_f, self.w_bench_f32, self.b_bench_f32))
        eff_gates = (room_gates.index_select(-1, self.room_idx) * bench_gates).to(x_w.dtype)

        g_all, u_all = F.linear(x_w, self.w_all_gu).chunk(2, dim=-1)
        eff_exp = (
            eff_gates.unsqueeze(-1)
            .expand(bsz, seq_len, self.n_benches, self.d_bench)
            .reshape(bsz, seq_len, self.n_benches * self.d_bench)
        )
        gate_full = F.pad(eff_exp, (self.d_shared, 0), value=1.0)
        h_all = (F.silu(g_all) * u_all) * gate_full
        return F.linear(h_all, self.w_all_dn).to(x.dtype)


class _QuarkCache:
    def __init__(
        self,
        model: "QuarkForCausalLM",
        *,
        batch_size: int,
        max_seq: int,
        n_loops: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = int(batch_size)
        self.max_seq = int(max_seq)
        self.n_loops = int(n_loops)
        self.device = device
        self.dtype = dtype
        self.seq_len = 0
        cfg = model.config

        def _make_slot(layer: QuarkLayer) -> Any:
            if layer.use_attention:
                assert isinstance(layer.mixer, NoPEGQAAttention)
                return _KVSlot(
                    k_cache=torch.zeros(
                        (self.batch_size, layer.mixer.n_kv_head, self.max_seq, layer.mixer.d_head),
                        dtype=dtype,
                        device=device,
                    ),
                    v_cache=torch.zeros(
                        (self.batch_size, layer.mixer.n_kv_head, self.max_seq, layer.mixer.d_head),
                        dtype=dtype,
                        device=device,
                    ),
                    seq_pos=0,
                )
            assert isinstance(layer.mixer, FastRAMLayer)
            k_buf = max(0, layer.mixer.conv_kernel - 1)
            return _FastRAMSlot(
                conv_buf=torch.zeros((self.batch_size, k_buf, cfg.d_model), dtype=dtype, device=device),
                reg=torch.zeros((self.batch_size, cfg.d_model), dtype=torch.float32, device=device),
            )

        self.prelude_slots: List[Any] = [_make_slot(l) for l in model.prelude]
        self.core_slots: List[List[Any]] = [
            [_make_slot(l) for l in model.core] for _ in range(self.n_loops)
        ]
        self.core_ema_slots: List[_EMASlot] = [
            _EMASlot(state=torch.zeros((self.batch_size, cfg.d_model), dtype=torch.float32, device=device))
            for _ in range(self.n_loops)
        ]
        self.coda_slots: List[Any] = [_make_slot(l) for l in model.coda]

    def rollback_to_offset(self, old_seq_len: int, keep_steps: int) -> None:
        idx = int(keep_steps) - 1
        new_pos = int(old_seq_len) + int(keep_steps)
        self.seq_len = new_pos
        for slot in self.prelude_slots + [s for row in self.core_slots for s in row] + self.coda_slots:
            if isinstance(slot, _FastRAMSlot):
                if slot.hist_conv is not None and slot.hist_reg is not None:
                    slot.conv_buf.copy_(slot.hist_conv[idx])
                    slot.reg.copy_(slot.hist_reg[idx])
                    slot.hist_conv = None
                    slot.hist_reg = None
            elif isinstance(slot, _KVSlot):
                slot.seq_pos = new_pos
        for ema_slot in self.core_ema_slots:
            if ema_slot.hist_state is not None:
                ema_slot.state.copy_(ema_slot.hist_state[idx])
                ema_slot.hist_state = None


class _QuarkCachedRunner:
    def __init__(self, model: "QuarkForCausalLM") -> None:
        self.model = model
        self.cfg = model.config
        self.device = model.embed.weight.device
        self.dtype = model.embed.weight.dtype if self.device.type == "cuda" else torch.float32
        self._packed_core = [
            _PackedModularFFN(layer.ffn, dtype=self.dtype)
            for layer in model.core
            if isinstance(layer.ffn, HierarchicalModularFFN)
        ]

    def _fastram_cached(
        self,
        mixer: FastRAMLayer,
        x: torch.Tensor,
        slot: _FastRAMSlot,
        *,
        record_history: bool = False,
    ) -> torch.Tensor:
        _, seq_len, dim = x.shape
        k_conv = mixer.conv_kernel
        k_buf = k_conv - 1
        w = mixer.conv_weight.to(x.dtype)
        b = mixer.conv_bias.to(x.dtype)
        if k_buf > 0:
            x_ext = torch.cat([slot.conv_buf.to(x.dtype), x], dim=1)
            y_c = x * w[0] + b
            for k in range(1, k_conv):
                y_c = y_c + x_ext[:, k_buf - k : k_buf - k + seq_len, :] * w[k]
            h_mix = F.silu(y_c)
            slot.hist_conv = (
                [x_ext[:, t + 1 : t + 1 + k_buf, :].clone() for t in range(seq_len)]
                if record_history
                else None
            )
            slot.conv_buf.copy_(x_ext[:, -k_buf:, :])
        else:
            h_mix = F.silu(x * w[0] + b)
            slot.hist_conv = None

        v_val, r_log, g_low = torch.split(mixer.in_proj(h_mix), [dim, dim, mixer.g_rank], dim=-1)
        g_log = mixer.g_up(g_low)

        if seq_len == 1 and not record_history:
            g0 = torch.sigmoid(g_log[:, 0].float())
            reg_new = (1.0 - g0) * slot.reg + g0 * v_val[:, 0].float()
            slot.reg.copy_(reg_new)
            slot.hist_reg = None
            y_reg = (F.silu(r_log[:, 0].float()) * reg_new).to(x.dtype).unsqueeze(1)
        elif seq_len <= 8 or record_history:
            reg = slot.reg
            outs = []
            h_regs: Optional[List[torch.Tensor]] = [] if record_history else None
            for t in range(seq_len):
                gt = torch.sigmoid(g_log[:, t].float())
                reg = (1.0 - gt) * reg + gt * v_val[:, t].float()
                if h_regs is not None:
                    h_regs.append(reg.clone())
                outs.append(F.silu(r_log[:, t].float()) * reg)
            slot.reg.copy_(reg)
            slot.hist_reg = h_regs
            y_reg = torch.stack(outs, dim=1).to(x.dtype)
        else:
            g = torch.sigmoid(g_log.float())
            r = F.silu(r_log.float())
            states, reg_fin = parallel_linear_scan(1.0 - g, g * v_val.float(), init_state=slot.reg)
            y_reg = (r * states).to(x.dtype)
            slot.reg.copy_(reg_fin)
            slot.hist_reg = None

        return mixer.o_proj(mixer.out_norm(y_reg))

    def _gqa_cached(self, mixer: NoPEGQAAttention, x: torch.Tensor, slot: _KVSlot) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_raw, k_raw, v_raw = torch.split(
            mixer.qkv_proj(x), [mixer._q_dim, mixer._kv_dim, mixer._kv_dim], dim=-1,
        )
        q = mixer.q_norm(q_raw.view(bsz, seq_len, mixer.n_head, mixer.d_head)).transpose(1, 2)
        k = mixer.k_norm(k_raw.view(bsz, seq_len, mixer.n_kv_head, mixer.d_head)).transpose(1, 2)
        v = v_raw.view(bsz, seq_len, mixer.n_kv_head, mixer.d_head).transpose(1, 2)

        pos = slot.seq_pos
        end_pos = pos + seq_len
        slot.k_cache[:, :, pos:end_pos, :].copy_(k)
        slot.v_cache[:, :, pos:end_pos, :].copy_(v)
        slot.seq_pos = end_pos

        k_all = slot.k_cache[:, :, :end_pos, :].to(q.dtype)
        v_all = slot.v_cache[:, :, :end_pos, :].to(q.dtype)

        if seq_len == 1:
            if _SDPA_SUPPORTS_GQA and mixer.n_rep > 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, enable_gqa=True)
            else:
                if mixer.n_rep > 1:
                    k_all = k_all.repeat_interleave(mixer.n_rep, dim=1)
                    v_all = v_all.repeat_interleave(mixer.n_rep, dim=1)
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
        elif pos == 0:
            if _SDPA_SUPPORTS_GQA and mixer.n_rep > 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, enable_gqa=True)
            else:
                if mixer.n_rep > 1:
                    k_all = k_all.repeat_interleave(mixer.n_rep, dim=1)
                    v_all = v_all.repeat_interleave(mixer.n_rep, dim=1)
                out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            q_idx = torch.arange(pos, end_pos, device=x.device).unsqueeze(1)
            k_idx = torch.arange(0, end_pos, device=x.device).unsqueeze(0)
            cmask = k_idx <= q_idx
            if _SDPA_SUPPORTS_GQA and mixer.n_rep > 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cmask, enable_gqa=True)
            else:
                if mixer.n_rep > 1:
                    k_all = k_all.repeat_interleave(mixer.n_rep, dim=1)
                    v_all = v_all.repeat_interleave(mixer.n_rep, dim=1)
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=cmask)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, mixer.d_model)
        return mixer.o_proj(out)

    def _ema_cached(
        self,
        x: torch.Tensor,
        slot: _EMASlot,
        *,
        decay: float,
        record_history: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        d = float(decay)
        one_m_d = 1.0 - d
        if seq_len == 1 and not record_history:
            s_new = d * slot.state + one_m_d * x[:, 0].float()
            slot.state.copy_(s_new)
            slot.hist_state = None
            return s_new.unsqueeze(1).to(x.dtype)
        if seq_len <= 8 or record_history:
            s = slot.state
            outs = []
            h_s: Optional[List[torch.Tensor]] = [] if record_history else None
            for t in range(seq_len):
                s = d * s + one_m_d * x[:, t].float()
                if h_s is not None:
                    h_s.append(s.clone())
                outs.append(s)
            slot.state.copy_(s)
            slot.hist_state = h_s
            return torch.stack(outs, dim=1).to(x.dtype)
        d_t = torch.full((bsz, seq_len), d, dtype=torch.float32, device=x.device)
        states, s_fin = parallel_linear_scan(d_t, one_m_d * x.float(), init_state=slot.state)
        slot.state.copy_(s_fin)
        slot.hist_state = None
        return states.to(x.dtype)

    def _layer_cached(
        self,
        layer: QuarkLayer,
        x: torch.Tensor,
        slot: Any,
        *,
        ctx_ema: Optional[torch.Tensor] = None,
        packed_ffn: Optional[_PackedModularFFN] = None,
        record_history: bool = False,
    ) -> torch.Tensor:
        scale: Optional[torch.Tensor] = None
        if layer.has_dynamic_layer_gate and layer.layer_gate_proj is not None and layer.layer_res_scale is not None:
            gate_in = x.to(layer.layer_gate_proj.weight.dtype)
            layer_g = torch.sigmoid(layer.layer_gate_proj(gate_in).float()).to(x.dtype)
            scale = layer_g * layer.layer_res_scale.to(x.dtype)

        h1 = layer.norm1(x)
        if layer.use_attention:
            assert isinstance(layer.mixer, NoPEGQAAttention) and isinstance(slot, _KVSlot)
            m_delta = self._gqa_cached(layer.mixer, h1, slot)
        else:
            assert isinstance(layer.mixer, FastRAMLayer) and isinstance(slot, _FastRAMSlot)
            m_delta = self._fastram_cached(layer.mixer, h1, slot, record_history=record_history)

        x_mid = (x + scale * m_delta) if scale is not None else (x + m_delta)
        h2 = layer.norm2(x_mid)
        if layer.modular_ffn:
            assert ctx_ema is not None
            if packed_ffn is not None:
                f_delta = packed_ffn.forward(h2, ctx_ema)
            else:
                assert isinstance(layer.ffn, HierarchicalModularFFN)
                f_delta = layer.ffn(h2, ctx_ema=ctx_ema)
        else:
            f_delta = layer.ffn(h2)
        return (x_mid + scale * f_delta) if scale is not None else (x_mid + f_delta)

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: torch.Tensor,
        cache: _QuarkCache,
        *,
        record_history: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        amp_enabled = self.device.type == "cuda" and self.dtype == torch.bfloat16
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            x = self.model.embed(input_ids).to(self.dtype)
            for layer, slot in zip(self.model.prelude, cache.prelude_slots):
                x = self._layer_cached(layer, x, slot, record_history=record_history)
            h_prelude = x
            h_cur = h_prelude
            for k in range(cache.n_loops):
                step_e = self.model.loop_step_embed.weight[k].view(1, 1, -1).to(h_cur.dtype)
                if k == 0:
                    xk = h_cur + step_e
                else:
                    fused = self.model.loop_inject_proj(torch.cat([h_prelude, h_cur], dim=-1))
                    xk = self.model.loop_norm(h_cur + fused) + step_e

                ctx_ema = self._ema_cached(
                    xk,
                    cache.core_ema_slots[k],
                    decay=self.cfg.context_ema_decay,
                    record_history=record_history,
                )
                for l_idx, (layer, slot) in enumerate(zip(self.model.core, cache.core_slots[k])):
                    p_ffn = self._packed_core[l_idx] if l_idx < len(self._packed_core) else None
                    xk = self._layer_cached(
                        layer,
                        xk,
                        slot,
                        ctx_ema=ctx_ema,
                        packed_ffn=p_ffn,
                        record_history=record_history,
                    )
                if k >= 1:
                    valve = torch.tanh(self.model.loop_valves[k - 1]).to(h_cur.dtype)
                    h_cur = h_cur + valve * (xk - h_cur)
                else:
                    h_cur = xk

            x_out = h_cur
            for layer, slot in zip(self.model.coda, cache.coda_slots):
                x_out = self._layer_cached(layer, x_out, slot, record_history=record_history)

            cache.seq_len += int(input_ids.shape[1])
            logits = self.model._lm_logits(x_out)
            return x_out, logits


class QuarkForCausalLM(PreTrainedModel):
    config_class = QuarkConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: QuarkConfig) -> None:
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        use_global_idx = str(config.attn_indexing).strip().lower() == "global"

        def _is_attn(section_offset: int, local_idx: int) -> bool:
            idx = (section_offset + local_idx) if use_global_idx else local_idx
            return ((idx + 1) % int(config.attn_every)) == 0

        self.prelude = nn.ModuleList([
            QuarkLayer(config, use_attention=_is_attn(0, i), modular_ffn=False, dynamic_layer_gate=False)
            for i in range(config.n_prelude)
        ])
        self.core = nn.ModuleList([
            QuarkLayer(
                config,
                use_attention=_is_attn(config.n_prelude, i),
                modular_ffn=True,
                dynamic_layer_gate=config.dynamic_layer_gate,
            )
            for i in range(config.n_core)
        ])

        self.loop_step_embed = nn.Embedding(max(8, config.max_loops + 2), config.d_model)
        self.loop_inject_proj = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.loop_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.loop_valves = nn.Parameter(
            torch.full((max(1, config.max_loops + 1),), float(config.loop_valve_init), dtype=torch.float32)
        )

        self.ponder_head = nn.Sequential(
            RMSNorm(config.d_model, eps=config.rms_eps),
            nn.Linear(config.d_model, config.d_model // 4, bias=True),
            nn.SiLU(),
            nn.Linear(config.d_model // 4, 1, bias=True),
        )

        self.coda = nn.ModuleList([
            QuarkLayer(
                config,
                use_attention=_is_attn(config.n_prelude + config.n_core, i),
                modular_ffn=False,
                dynamic_layer_gate=False,
            )
            for i in range(config.n_coda)
        ])
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.lm_head = None if config.tie_embeddings else nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.mtp_blocks = nn.ModuleList([
            MTPBlock(config.d_model, rms_eps=config.rms_eps)
            for _ in range(max(0, int(config.mtp_steps) - 1))
        ])

        self._runner_cache: Optional[_QuarkCachedRunner] = None
        self._runner_sig: Optional[Tuple[torch.device, torch.dtype]] = None
        self._runner_lock = threading.Lock()
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed = value

    def get_output_embeddings(self) -> Optional[nn.Module]:
        return self.lm_head

    def _lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        w = self.embed.weight if self.lm_head is None else self.lm_head.weight
        hn = self.final_norm(h)
        return F.linear(hn, w.to(hn.dtype))

    def _get_runner(self) -> _QuarkCachedRunner:
        sig = (self.embed.weight.device, self.embed.weight.dtype)
        with self._runner_lock:
            if self._runner_cache is None or self._runner_sig != sig:
                self._runner_cache = _QuarkCachedRunner(self)
                self._runner_sig = sig
            return self._runner_cache

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        n_loops: Optional[int] = None,
        return_dict: Optional[bool] = True,
        **kwargs: Any,
    ) -> Union[Tuple[torch.Tensor, ...], CausalLMOutputWithPast]:
        k_runs = int(n_loops) if n_loops is not None else int(self.config.default_loops)
        k_runs = max(1, min(k_runs, int(self.config.max_loops) + 2))

        x = self.embed(input_ids)
        for layer in self.prelude:
            x = layer(x)
        h_prelude = x
        h_cur = h_prelude

        for k in range(k_runs):
            step_e = self.loop_step_embed.weight[k].view(1, 1, -1).to(h_cur.dtype)
            if k == 0:
                xk = h_cur + step_e
            else:
                fused = self.loop_inject_proj(torch.cat([h_prelude, h_cur], dim=-1))
                xk = self.loop_norm(h_cur + fused) + step_e
            ctx_ema = causal_context_ema(xk, decay=self.config.context_ema_decay)
            for layer in self.core:
                xk = layer(xk, ctx_ema=ctx_ema)
            if k >= 1:
                valve = torch.tanh(self.loop_valves[k - 1]).to(h_cur.dtype)
                h_cur = h_cur + valve * (xk - h_cur)
            else:
                h_cur = xk

        h_out = h_cur
        for layer in self.coda:
            h_out = layer(h_out)

        logits = self._lm_logits(h_out)
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            return (loss, logits) if loss is not None else (logits,)
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    @torch.no_grad()
    def generate_mtp4(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 512,
        n_loops: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("generate_mtp4 supports batch_size == 1.")

        k_runs = int(n_loops) if n_loops is not None else int(self.config.default_loops)
        eos_id = int(self.config.eos_token_id) if eos_token_id is None else int(eos_token_id)
        runner = self._get_runner()
        n_draft = len(self.mtp_blocks)
        needed_seq = int(input_ids.shape[1]) + int(max_new_tokens) + n_draft + 4
        cache = _QuarkCache(
            self,
            batch_size=1,
            max_seq=needed_seq,
            n_loops=k_runs,
            device=runner.device,
            dtype=runner.dtype,
        )

        amp_enabled = runner.device.type == "cuda" and runner.dtype == torch.bfloat16
        h_all, logits = runner.forward_cached(input_ids, cache)
        h_last = h_all[:, -1:, :]
        t_next = int(torch.argmax(logits[0, -1]).item())

        generated: List[int] = []
        n_verify_passes = 0
        total_accepted = 0

        if t_next == eos_id:
            return {
                "sequences": input_ids,
                "new_tokens": generated,
                "n_verify_passes": 0,
                "mean_tokens_per_pass": 1.0,
            }

        generated.append(t_next)
        while len(generated) < int(max_new_tokens):
            if n_draft > 0:
                draft_gpu: List[torch.Tensor] = [torch.tensor([[t_next]], dtype=torch.long, device=runner.device)]
                with torch.amp.autocast(device_type=runner.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    h_m = h_last
                    prev_t = draft_gpu[0]
                    for mtp_blk in self.mtp_blocks:
                        emb_p = self.embed(prev_t).to(h_m.dtype)
                        h_m = mtp_blk(h_m, emb_p)
                        d_lgt = self._lm_logits(h_m)[0, 0]
                        prev_t = torch.argmax(d_lgt).view(1, 1)
                        draft_gpu.append(prev_t)
                chunk = torch.cat(draft_gpu, dim=1)
            else:
                chunk = torch.tensor([[t_next]], dtype=torch.long, device=runner.device)

            old_len = cache.seq_len
            h_ver, lgt_ver = runner.forward_cached(chunk, cache, record_history=True)
            n_verify_passes += 1

            pred_ids = torch.argmax(lgt_ver[0], dim=-1).tolist()
            draft_toks = chunk[0].tolist()
            n_match = 0
            for j in range(n_draft):
                if pred_ids[j] == draft_toks[j + 1]:
                    n_match += 1
                else:
                    break

            keep_in_cache = 1 + n_match
            cache.rollback_to_offset(old_len, keep_in_cache)
            h_last = h_ver[:, keep_in_cache - 1 : keep_in_cache, :].clone()

            emitted = draft_toks[1 : 1 + n_match] + [pred_ids[n_match]]
            total_accepted += len(emitted)

            hit_eos = False
            for tid in emitted:
                if tid == eos_id:
                    hit_eos = True
                    break
                generated.append(tid)
                if len(generated) >= int(max_new_tokens):
                    break
            if hit_eos or len(generated) >= int(max_new_tokens):
                break
            t_next = pred_ids[n_match]

        gen_t = (
            torch.tensor([generated], dtype=torch.long, device=input_ids.device)
            if generated
            else torch.empty((1, 0), dtype=torch.long, device=input_ids.device)
        )
        return {
            "sequences": torch.cat([input_ids, gen_t], dim=1),
            "new_tokens": generated,
            "n_verify_passes": n_verify_passes,
            "mean_tokens_per_pass": round(total_accepted / max(1, n_verify_passes), 3),
        }

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.LongTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        n_loops: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        use_mtp4: bool = True,
        **kwargs: Any,
    ) -> torch.LongTensor:
        prompt_ids = input_ids if input_ids is not None else inputs
        if prompt_ids is None:
            raise ValueError("input_ids must be provided.")
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)

        is_greedy = (not bool(do_sample)) or float(temperature) <= 0.0
        if prompt_ids.shape[0] == 1 and is_greedy and bool(use_mtp4):
            res = self.generate_mtp4(
                prompt_ids,
                max_new_tokens=int(max_new_tokens),
                n_loops=n_loops,
                eos_token_id=eos_token_id,
            )
            return res["sequences"]

        k_runs = int(n_loops) if n_loops is not None else int(self.config.default_loops)
        eos_id = int(self.config.eos_token_id) if eos_token_id is None else int(eos_token_id)
        runner = self._get_runner()
        bsz, p_len = prompt_ids.shape
        cache = _QuarkCache(
            self,
            batch_size=bsz,
            max_seq=p_len + int(max_new_tokens) + 4,
            n_loops=k_runs,
            device=runner.device,
            dtype=runner.dtype,
        )

        _, logits = runner.forward_cached(prompt_ids, cache)
        last_logits = logits[:, -1, :]
        finished = torch.zeros((bsz,), dtype=torch.bool, device=runner.device)
        gen_cols: List[torch.Tensor] = []

        for step in range(int(max_new_tokens)):
            if is_greedy:
                nxt = torch.argmax(last_logits, dim=-1)
            else:
                probs = F.softmax(last_logits.float() / float(temperature), dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    keep = (cum_p - sorted_p) <= float(top_p)
                    sorted_p = sorted_p * keep.to(sorted_p.dtype)
                    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    picked = torch.multinomial(sorted_p, num_samples=1).squeeze(-1)
                    nxt = sorted_idx.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)

            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            finished = finished | (nxt == eos_id)
            gen_cols.append(nxt)
            if bool(finished.all().item()):
                break
            if step + 1 < int(max_new_tokens):
                _, step_logits = runner.forward_cached(nxt.unsqueeze(1), cache)
                last_logits = step_logits[:, -1, :]

        if not gen_cols:
            return prompt_ids
        return torch.cat([prompt_ids, torch.stack(gen_cols, dim=1)], dim=1)
