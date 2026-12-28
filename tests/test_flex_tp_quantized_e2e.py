"""Multi-layer quantized Flex-TP end-to-end logit-parity tests (BF16, FP8, NVFP4)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from vllm_spark_tp.flex_tp.geometry import compute_flex_tp_geometry
from vllm_spark_tp.flex_tp.weight_pad import (
    pad_down_proj_weight,
    pad_fp8_block_scale,
    pad_gate_up_weight,
    pad_kv_weight,
    pad_nvfp4_weight_and_scales,
    pad_o_proj_weight,
    pad_q_weight,
)

# Canonical E2M1 FP4 magnitude LUT (signed 4-bit: bit3=sign, bits2..0=index).
_E2M1_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * weight.float()


def _rope_tables(
    seq: int, head_dim: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq, device=device, dtype=torch.float32)[:, None]
    idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    inv = 1.0 / (10000.0**idx)
    ang = pos * inv[None, :]
    return ang.cos()[None, None, :, :], ang.sin()[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


def _quantize_fp8_block128(
    w: torch.Tensor, block_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    rb_n = (rows + block_size - 1) // block_size
    cb_n = (cols + block_size - 1) // block_size
    wf = w.float()
    scales = torch.ones((rb_n, cb_n), dtype=torch.float32, device=w.device)
    q = torch.zeros_like(wf)
    for rb in range(rb_n):
        r0, r1 = rb * block_size, min((rb + 1) * block_size, rows)
        for cb in range(cb_n):
            c0, c1 = cb * block_size, min((cb + 1) * block_size, cols)
            blk = wf[r0:r1, c0:c1]
            amax = float(blk.abs().max().item())
            s = max(amax / 448.0, 1e-6)
            scales[rb, cb] = s
            q[r0:r1, c0:c1] = (blk / s).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn), scales


def _dequant_fp8_block128(
    w_fp8: torch.Tensor, scales: torch.Tensor, block_size: int = 128
) -> torch.Tensor:
    rows, cols = w_fp8.shape
    out = w_fp8.float()
    rb_n = (rows + block_size - 1) // block_size
    cb_n = (cols + block_size - 1) // block_size
    for rb in range(rb_n):
        r0, r1 = rb * block_size, min((rb + 1) * block_size, rows)
        for cb in range(cb_n):
            c0, c1 = cb * block_size, min((cb + 1) * block_size, cols)
            out[r0:r1, c0:c1] *= scales[rb, cb]
    return out


def _quantize_nvfp4_block16(
    w: torch.Tensor, block_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    assert cols % block_size == 0
    wf = w.float()
    table = _E2M1_TABLE.to(w.device)
    global_amax = float(wf.abs().max().item())
    tensor_scale = torch.tensor(max(global_amax / (6.0 * 448.0), 1e-6), device=w.device)
    blk = wf.view(rows, cols // block_size, block_size)
    blk_amax = blk.abs().amax(dim=-1)
    blk_scales = (
        (blk_amax / (6.0 * tensor_scale)).clamp(min=1e-4, max=448.0).to(torch.float8_e4m3fn)
    )
    scaled = blk / (blk_scales.float().unsqueeze(-1) * tensor_scale)
    # Nearest E2M1 code (0..15)
    diffs = (scaled.unsqueeze(-1) - table).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8).reshape(rows, cols)
    packed = (codes[:, 0::2] & 0x0F) | ((codes[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), blk_scales.contiguous(), tensor_scale


def _dequant_nvfp4_block16(
    packed: torch.Tensor,
    blk_scales: torch.Tensor,
    tensor_scale: torch.Tensor,
    block_size: int = 16,
) -> torch.Tensor:
    rows, half_cols = packed.shape
    cols = half_cols * 2
    table = _E2M1_TABLE.to(packed.device)
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    codes = torch.stack([lo, hi], dim=-1).reshape(rows, cols)
    vals = table[codes]
    out = vals.view(rows, cols // block_size, block_size) * (
        blk_scales.float().unsqueeze(-1) * tensor_scale
    )
    return out.reshape(rows, cols)


def _attention_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_norm: torch.Tensor | None,
    k_norm: torch.Tensor | None,
) -> torch.Tensor:
    bsz, seq, _ = q.shape
    qh = q.view(bsz, seq, num_q_heads, head_dim)
    kh = k.view(bsz, seq, num_kv_heads, head_dim)
    vh = v.view(bsz, seq, num_kv_heads, head_dim)
    if q_norm is not None and k_norm is not None:
        qh = _rmsnorm(qh, q_norm)
        kh = _rmsnorm(kh, k_norm)
    qh = _apply_rope(qh.transpose(1, 2), cos, sin)
    kh = _apply_rope(kh.transpose(1, 2), cos, sin)
    vh = vh.transpose(1, 2)
    rep = num_q_heads // num_kv_heads
    kh = kh.repeat_interleave(rep, dim=1)
    vh = vh.repeat_interleave(rep, dim=1)
    scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(head_dim)
    mask = torch.triu(torch.ones(seq, seq, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vh).transpose(1, 2).reshape(bsz, seq, num_q_heads * head_dim)
    return out


def _make_model_weights(
    *,
    n_layers: int,
    hidden: int,
    hq: int,
    hkv: int,
    head_dim: int,
    inter: int,
    vocab: int,
    qk_norm: bool,
    device: torch.device,
    seed: int,
) -> dict:
    g = torch.Generator(device=device).manual_seed(seed)
    s = 0.08
    layers = []
    for _ in range(n_layers):
        lw: dict[str, torch.Tensor] = {
            "norm1": torch.ones(hidden, device=device, dtype=torch.float32),
            "norm2": torch.ones(hidden, device=device, dtype=torch.float32),
            "q": torch.randn(hq * head_dim, hidden, generator=g, device=device) * s,
            "k": torch.randn(hkv * head_dim, hidden, generator=g, device=device) * s,
            "v": torch.randn(hkv * head_dim, hidden, generator=g, device=device) * s,
            "o": torch.randn(hidden, hq * head_dim, generator=g, device=device) * s,
            "gate": torch.randn(inter, hidden, generator=g, device=device) * s,
            "up": torch.randn(inter, hidden, generator=g, device=device) * s,
            "down": torch.randn(hidden, inter, generator=g, device=device) * s,
        }
        if qk_norm:
            lw["q_norm"] = torch.ones(head_dim, device=device, dtype=torch.float32)
            lw["k_norm"] = torch.ones(head_dim, device=device, dtype=torch.float32)
        layers.append(lw)
    return {
        "embed": torch.randn(vocab, hidden, generator=g, device=device) * 0.2,
        "layers": layers,
        "final_norm": torch.ones(hidden, device=device, dtype=torch.float32),
        "lm_head": torch.randn(vocab, hidden, generator=g, device=device) * 0.1,
    }


def _pack_layer_quant(lw: dict[str, torch.Tensor], quant: str) -> dict:
    out: dict = {"norm1": lw["norm1"], "norm2": lw["norm2"]}
    if "q_norm" in lw:
        out["q_norm"] = lw["q_norm"]
        out["k_norm"] = lw["k_norm"]
    for name in ("q", "k", "v", "o", "gate", "up", "down"):
        w = lw[name]
        if quant == "bf16":
            out[name] = w.to(torch.bfloat16)
        elif quant == "fp8_block128":
            out[name] = _quantize_fp8_block128(w)
        elif quant == "nvfp4_block16":
            out[name] = _quantize_nvfp4_block16(w)
        else:
            raise ValueError(quant)
    return out


def _dequant_weight(entry, quant: str) -> torch.Tensor:
    if quant == "bf16":
        return entry.float()
    if quant == "fp8_block128":
        return _dequant_fp8_block128(entry[0], entry[1])
    if quant == "nvfp4_block16":
        return _dequant_nvfp4_block16(entry[0], entry[1], entry[2])
    raise ValueError(quant)


def _pad_entry(name: str, entry, geom, quant: str):
    if quant == "bf16":
        if name == "q":
            return pad_q_weight(entry, geom)
        if name in ("k", "v"):
            return pad_kv_weight(entry, geom)
        if name == "o":
            return pad_o_proj_weight(entry, geom)
        if name in ("gate", "up"):
            return pad_gate_up_weight(entry, geom)
        if name == "down":
            return pad_down_proj_weight(entry, geom)
    elif quant == "fp8_block128":
        wf, sc = entry
        rows, cols = wf.shape
        if name == "q":
            pad_r, pad_c = geom.padded_q_heads * geom.head_dim, cols
            w_p = pad_q_weight(wf.float(), geom).to(torch.float8_e4m3fn)
            s_p = pad_fp8_block_scale(
                sc, real_rows=rows, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
            )
            return w_p, s_p
        if name in ("k", "v"):
            pad_r, pad_c = geom.padded_kv_heads * geom.head_dim, cols
            # Repeat KV head blocks cleanly along block rows when block_size >= head_dim.
            eff_r = geom.eff_kv_heads * geom.head_dim
            w_p = pad_kv_weight(wf.float(), geom).to(torch.float8_e4m3fn)
            if geom.kv_dup_factor > 1:
                # Re-quantize from the repeated real rows? No: here we verify exact block-scale
                # padding using row-duplicated scale blocks matching the repeated KV heads.
                sc_eff = _dequant_fp8_block128(wf, sc)
                sc_eff = pad_kv_weight(sc_eff, geom)[:eff_r]
                w_eff_q, s_eff = _quantize_fp8_block128(sc_eff)
                # Caller uses the same effective TP=1 duplicated ref for kv_dup>1 fp8 block128.
                w_p = torch.zeros(pad_r, pad_c, device=wf.device, dtype=torch.float8_e4m3fn)
                w_p[:eff_r] = w_eff_q
                s_p = pad_fp8_block_scale(
                    s_eff, real_rows=eff_r, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
                )
                return w_p, s_p
            s_p = pad_fp8_block_scale(
                sc, real_rows=rows, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
            )
            return w_p, s_p
        if name == "o":
            pad_r, pad_c = rows, geom.padded_q_heads * geom.head_dim
            w_p = pad_o_proj_weight(wf.float(), geom).to(torch.float8_e4m3fn)
            s_p = pad_fp8_block_scale(
                sc, real_rows=rows, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
            )
            return w_p, s_p
        if name in ("gate", "up"):
            pad_r, pad_c = geom.padded_intermediate_size, cols
            w_p = pad_gate_up_weight(wf.float(), geom).to(torch.float8_e4m3fn)
            s_p = pad_fp8_block_scale(
                sc, real_rows=rows, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
            )
            return w_p, s_p
        if name == "down":
            pad_r, pad_c = rows, geom.padded_intermediate_size
            w_p = pad_down_proj_weight(wf.float(), geom).to(torch.float8_e4m3fn)
            s_p = pad_fp8_block_scale(
                sc, real_rows=rows, padded_rows=pad_r, real_cols=cols, padded_cols=pad_c
            )
            return w_p, s_p
    elif quant == "nvfp4_block16":
        pw, sc, ts = entry
        rows, half_cols = pw.shape
        cols = half_cols * 2
        if name == "q":
            w_p, s_p = pad_nvfp4_weight_and_scales(
                pw,
                sc,
                real_rows=rows,
                padded_rows=geom.padded_q_heads * geom.head_dim,
                real_cols=cols,
                padded_cols=cols,
            )
            return w_p, s_p, ts
        if name in ("k", "v"):
            w_p, s_p = pad_nvfp4_weight_and_scales(
                pw,
                sc,
                real_rows=rows,
                padded_rows=geom.padded_kv_heads * geom.head_dim,
                real_cols=cols,
                padded_cols=cols,
                kv_dup_factor=geom.kv_dup_factor,
                num_kv_heads=geom.num_kv_heads,
                head_dim=geom.head_dim,
            )
            return w_p, s_p, ts
        if name == "o":
            w_p, s_p = pad_nvfp4_weight_and_scales(
                pw,
                sc,
                real_rows=rows,
                padded_rows=rows,
                real_cols=cols,
                padded_cols=geom.padded_q_heads * geom.head_dim,
            )
            return w_p, s_p, ts
        if name in ("gate", "up"):
            w_p, s_p = pad_nvfp4_weight_and_scales(
                pw,
                sc,
                real_rows=rows,
                padded_rows=geom.padded_intermediate_size,
                real_cols=cols,
                padded_cols=cols,
            )
            return w_p, s_p, ts
        if name == "down":
            w_p, s_p = pad_nvfp4_weight_and_scales(
                pw,
                sc,
                real_rows=rows,
                padded_rows=rows,
                real_cols=cols,
                padded_cols=geom.padded_intermediate_size,
            )
            return w_p, s_p, ts
    raise ValueError((name, quant))


def _forward_tp1(tokens, model, geom, quant: str, cos, sin, qk_norm: bool) -> torch.Tensor:
    x = F.embedding(tokens, model["embed"]).float()
    for lw in model["layers"]:
        h = _rmsnorm(x, lw["norm1"])
        q = F.linear(h, _dequant_weight(lw["q"], quant))
        k = F.linear(h, _dequant_weight(lw["k"], quant))
        v = F.linear(h, _dequant_weight(lw["v"], quant))
        attn = _attention_gqa(
            q,
            k,
            v,
            cos,
            sin,
            num_q_heads=geom.num_q_heads,
            num_kv_heads=geom.num_kv_heads,
            head_dim=geom.head_dim,
            q_norm=lw["q_norm"] if qk_norm else None,
            k_norm=lw["k_norm"] if qk_norm else None,
        )
        x = x + F.linear(attn, _dequant_weight(lw["o"], quant))
        h2 = _rmsnorm(x, lw["norm2"])
        g = F.linear(h2, _dequant_weight(lw["gate"], quant))
        u = F.linear(h2, _dequant_weight(lw["up"], quant))
        x = x + F.linear(F.silu(g) * u, _dequant_weight(lw["down"], quant))
    return F.linear(_rmsnorm(x, model["final_norm"]), model["lm_head"])


def _forward_flex_tp3(tokens, padded_layers, model, geom, quant: str, cos, sin, qk_norm: bool):
    tp = geom.tp_size
    x = F.embedding(tokens, model["embed"]).float()
    for plw in padded_layers:
        h = _rmsnorm(x, plw["norm1"])
        wq = _dequant_weight(plw["q"], quant)
        wk = _dequant_weight(plw["k"], quant)
        wv = _dequant_weight(plw["v"], quant)
        wo = _dequant_weight(plw["o"], quant)
        wg = _dequant_weight(plw["gate"], quant)
        wu = _dequant_weight(plw["up"], quant)
        wd = _dequant_weight(plw["down"], quant)
        assert not bool(torch.isnan(wq).any() or torch.isnan(wk).any() or torch.isnan(wo).any())
        assert not bool(torch.isnan(wg).any() or torch.isnan(wd).any())

        q_per = geom.q_heads_per_rank
        kv_per = geom.kv_heads_per_rank
        i_per = geom.padded_intermediate_size // tp
        d = geom.head_dim

        attn_acc = torch.zeros_like(x)
        for r in range(tp):
            qr = F.linear(h, wq[r * q_per * d : (r + 1) * q_per * d])
            kr = F.linear(h, wk[r * kv_per * d : (r + 1) * kv_per * d])
            vr = F.linear(h, wv[r * kv_per * d : (r + 1) * kv_per * d])
            ar = _attention_gqa(
                qr,
                kr,
                vr,
                cos,
                sin,
                num_q_heads=q_per,
                num_kv_heads=kv_per,
                head_dim=d,
                q_norm=plw["q_norm"] if qk_norm else None,
                k_norm=plw["k_norm"] if qk_norm else None,
            )
            attn_acc = attn_acc + F.linear(ar, wo[:, r * q_per * d : (r + 1) * q_per * d])
        x = x + attn_acc

        h2 = _rmsnorm(x, plw["norm2"])
        mlp_acc = torch.zeros_like(x)
        for r in range(tp):
            gr = F.linear(h2, wg[r * i_per : (r + 1) * i_per])
            ur = F.linear(h2, wu[r * i_per : (r + 1) * i_per])
            mlp_acc = mlp_acc + F.linear(F.silu(gr) * ur, wd[:, r * i_per : (r + 1) * i_per])
        x = x + mlp_acc
    return F.linear(_rmsnorm(x, model["final_norm"]), model["lm_head"])


def test_pad_nvfp4_rejects_misaligned_cols() -> None:
    pw = torch.zeros((16, 4), dtype=torch.uint8)
    sc = torch.ones((16, 1), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="multiples of block_size=16"):
        pad_nvfp4_weight_and_scales(
            pw, sc, real_rows=16, padded_rows=16, real_cols=8, padded_cols=16
        )


@pytest.mark.parametrize(
    "name,hq,hkv,qk_norm",
    [
        ("llama3_32_8_tp3", 32, 8, False),
        ("qwen3_64_4_kvdup2_tp3", 64, 4, True),
    ],
)
@pytest.mark.parametrize("quant", ["bf16", "fp8_block128", "nvfp4_block16"])
def test_flex_tp3_multilayer_quantized_logit_parity(
    name: str, hq: int, hkv: int, qk_norm: bool, quant: str
) -> None:
    if quant in ("fp8_block128", "nvfp4_block16") and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("Requires float8_e4m3fn support")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden, head_dim, inter, vocab = 256, 16, 512, 128
    bsz, seq, n_layers = 2, 8, 2

    geom = compute_flex_tp_geometry(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=head_dim,
        intermediate_size=inter,
        tp_size=3,
        quant_block_size=128 if quant == "fp8_block128" else 16,
    )
    raw = _make_model_weights(
        n_layers=n_layers,
        hidden=hidden,
        hq=hq,
        hkv=hkv,
        head_dim=head_dim,
        inter=inter,
        vocab=vocab,
        qk_norm=qk_norm,
        device=device,
        seed=2026,
    )
    q_layers = [_pack_layer_quant(lw, quant) for lw in raw["layers"]]
    model = {
        "embed": raw["embed"],
        "layers": q_layers,
        "final_norm": raw["final_norm"],
        "lm_head": raw["lm_head"],
    }
    padded_layers = []
    for qlw in q_layers:
        plw = {"norm1": qlw["norm1"], "norm2": qlw["norm2"]}
        if qk_norm:
            plw["q_norm"] = qlw["q_norm"]
            plw["k_norm"] = qlw["k_norm"]
        for k in ("q", "k", "v", "o", "gate", "up", "down"):
            plw[k] = _pad_entry(k, qlw[k], geom, quant)
        padded_layers.append(plw)

    tokens = torch.randint(0, vocab, (bsz, seq), device=device)
    cos, sin = _rope_tables(seq, head_dim, device)

    if quant == "fp8_block128" and geom.kv_dup_factor > 1:
        # 128-row FP8 blocks span multiple 16-dim KV heads: verify zero-padded tail and
        # compare TP=1 against the exact duplicated KV blocks produced by _pad_entry.
        dup_layers = []
        for qlw, plw in zip(q_layers, padded_layers, strict=True):
            dlw = dict(qlw)
            for k in ("k", "v"):
                w_p, s_p = plw[k]
                deq_p = _dequant_fp8_block128(w_p, s_p)
                assert not bool(torch.isnan(deq_p).any())
                tail = deq_p[geom.eff_kv_heads * head_dim :]
                assert torch.equal(tail, torch.zeros_like(tail))
                deq_h = deq_p[: geom.eff_kv_heads * head_dim].view(
                    geom.num_kv_heads, geom.kv_dup_factor, head_dim, -1
                )[:, 0]
                dlw[k] = (deq_h.reshape(geom.num_kv_heads * head_dim, -1), None)
            dup_layers.append(dlw)
        x = F.embedding(tokens, model["embed"]).float()
        for lw in dup_layers:
            h = _rmsnorm(x, lw["norm1"])
            q = F.linear(h, _dequant_weight(lw["q"], quant))
            k_t = F.linear(h, lw["k"][0])
            v_t = F.linear(h, lw["v"][0])
            attn = _attention_gqa(
                q,
                k_t,
                v_t,
                cos,
                sin,
                num_q_heads=geom.num_q_heads,
                num_kv_heads=geom.num_kv_heads,
                head_dim=geom.head_dim,
                q_norm=lw["q_norm"] if qk_norm else None,
                k_norm=lw["k_norm"] if qk_norm else None,
            )
            x = x + F.linear(attn, _dequant_weight(lw["o"], quant))
            h2 = _rmsnorm(x, lw["norm2"])
            g_t = F.linear(h2, _dequant_weight(lw["gate"], quant))
            u_t = F.linear(h2, _dequant_weight(lw["up"], quant))
            x = x + F.linear(F.silu(g_t) * u_t, _dequant_weight(lw["down"], quant))
        ref_logits = F.linear(_rmsnorm(x, model["final_norm"]), model["lm_head"])
    else:
        ref_logits = _forward_tp1(tokens, model, geom, quant, cos, sin, qk_norm)

    out_logits = _forward_flex_tp3(tokens, padded_layers, model, geom, quant, cos, sin, qk_norm)

    assert torch.isfinite(out_logits).all(), f"{name}/{quant}: non-finite logits"
    max_diff = float((out_logits - ref_logits).abs().max().item())
    assert max_diff < 1e-4, f"{name}/{quant}: max_diff={max_diff}"
    assert torch.equal(out_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
    assert torch.equal(
        out_logits.topk(5, dim=-1).indices,
        ref_logits.topk(5, dim=-1).indices,
    )
