"""Single-speaker LoRA fine-tuning script for Qwen3-TTS-12Hz-1.7B-Base.

Trains a lightweight CUDA-graph-compatible LoRA adapter (``<character>.lora.pt``)
on a local dataset of ``dataset_codes.pt`` (12 Hz codec codes + transcripts) while
keeping the base Qwen3-TTS 1.7B weights completely frozen so all generic NPC voices
remain untouched at runtime.

Fixes the upstream Qwen3-TTS double-label-shift bug in ``code_predictor`` by
computing ``F.cross_entropy`` directly on the aligned ``[T, 15, V]`` subtalker
logits against ``target_codes[:, 1:]``.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from qwen_tts import Qwen3TTSModel  # pyrefly: ignore=missing-import
from torch import nn
from torch.nn import functional as nn_f

TARGET_MODULE_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class ScalableLoRALinear(nn.Module):
    """Drop-in LoRA wrapper around ``nn.Linear`` compatible with CUDA graphs.

    Reads its runtime activation weight from a shared 1-element GPU tensor
    ``scale_buf`` (0.0 = base model for NPCs, >0.0 = fine-tuned character), so
    switching adapters at inference time requires zero graph recapture.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        scale_buf: torch.Tensor,
    ) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.scale_buf = scale_buf

        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_in = self.dropout(x)
        a_w = self.lora_A.to(dtype=x_in.dtype)
        b_w = self.lora_B.to(dtype=x_in.dtype)
        lora_out = nn_f.linear(nn_f.linear(x_in, a_w), b_w) * self.scaling
        return out + lora_out * self.scale_buf.to(dtype=out.dtype)


def inject_lora(
    talker: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    scale_buf: torch.Tensor,
) -> dict[str, ScalableLoRALinear]:
    """Wrap target Linear layers in ``talker.model`` and ``talker.code_predictor.model``."""
    wrapped: dict[str, ScalableLoRALinear] = {}
    for scope_name, root in (
        ("model", talker.model),
        ("code_predictor.model", talker.code_predictor.model),
    ):
        for full_name, module in list(root.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            leaf = full_name.rsplit(".", 1)[-1]
            if leaf not in TARGET_MODULE_SUFFIXES:
                continue
            parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
            parent = root.get_submodule(parent_name) if parent_name else root
            adapter = ScalableLoRALinear(module, r=r, alpha=alpha, dropout=dropout, scale_buf=scale_buf)
            setattr(parent, leaf, adapter)
            wrapped[f"{scope_name}.{full_name}"] = adapter
    return wrapped


def save_lora_checkpoint(
    path: Path,
    wrapped: dict[str, ScalableLoRALinear],
    *,
    r: int,
    alpha: float,
    meta: dict[str, Any],
) -> None:
    state: dict[str, torch.Tensor] = {}
    for name, mod in wrapped.items():
        state[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16)
        state[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"r": r, "alpha": alpha, "meta": meta, "state_dict": state}, path)


def build_prefill_embeds(
    qwen: Qwen3TTSModel,
    *,
    text: str,
    language: str,
    ref_spk_embedding: torch.Tensor,
    ref_code: torch.Tensor | None,
    ref_id: torch.Tensor | None,
    use_icl: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the exact prefill, trailing_text_hidden, and tts_pad_embed used at inference."""
    m = qwen.model
    talker = m.talker
    device = talker.device

    input_id = qwen._tokenize_texts([qwen._build_assistant_text(text)])[0].to(device)
    language_id = m.config.talker_config.codec_language_id[language.lower()]

    tts_bos_embed, tts_eos_embed, tts_pad_embed = talker.text_projection(
        talker.get_text_embeddings()(
            torch.tensor(
                [[m.config.tts_bos_token_id, m.config.tts_eos_token_id, m.config.tts_pad_token_id]],
                device=device,
                dtype=torch.long,
            )
        )
    ).chunk(3, dim=1)

    codec_prefill_list = [
        [
            m.config.talker_config.codec_think_id,
            m.config.talker_config.codec_think_bos_id,
            language_id,
            m.config.talker_config.codec_think_eos_id,
        ]
    ]
    codec_emb_0 = talker.get_input_embeddings()(torch.tensor(codec_prefill_list, device=device, dtype=torch.long))
    codec_emb_1 = talker.get_input_embeddings()(
        torch.tensor(
            [[m.config.talker_config.codec_pad_id, m.config.talker_config.codec_bos_id]],
            device=device,
            dtype=torch.long,
        )
    )
    spk = ref_spk_embedding.to(device=device, dtype=codec_emb_0.dtype).view(1, 1, -1)
    codec_input_emb = torch.cat([codec_emb_0, spk, codec_emb_1], dim=1)

    role_embed = talker.text_projection(talker.get_text_embeddings()(input_id[:, :3]))
    pad_and_bos = (
        torch.cat(
            (tts_pad_embed.expand(-1, codec_input_emb.shape[1] - 2, -1), tts_bos_embed),
            dim=1,
        )
        + codec_input_emb[:, :-1]
    )
    talker_input_embed = torch.cat((role_embed, pad_and_bos), dim=1)

    if use_icl and ref_code is not None and ref_id is not None:
        icl_embed, trailing_text_hidden = m.generate_icl_prompt(
            text_id=input_id[:, 3:-5],
            ref_id=ref_id[:, 3:-2].to(device),
            ref_code=ref_code.to(device=device, dtype=torch.long),
            tts_pad_embed=tts_pad_embed,
            tts_eos_embed=tts_eos_embed,
            non_streaming_mode=False,
        )
        talker_input_embed = torch.cat([talker_input_embed, icl_embed], dim=1)
    else:
        first_txt = talker.text_projection(talker.get_text_embeddings()(input_id[:, 3:4]))
        talker_input_embed = torch.cat([talker_input_embed, first_txt + codec_input_emb[:, -1:]], dim=1)
        trailing_text_hidden = torch.cat(
            (talker.text_projection(talker.get_text_embeddings()(input_id[:, 4:-5])), tts_eos_embed),
            dim=1,
        )

    return talker_input_embed, trailing_text_hidden, tts_pad_embed


def compute_utterance_loss(
    qwen: Qwen3TTSModel,
    *,
    text: str,
    target_codes: torch.Tensor,
    ref_spk_embedding: torch.Tensor,
    ref_code: torch.Tensor,
    ref_id: torch.Tensor,
    use_icl: bool,
    sub_weight: float = 0.3,
) -> tuple[torch.Tensor, float, float]:
    """Teacher-forced forward pass with exact codebook-0 + subtalker (1..15) cross-entropy."""
    m = qwen.model
    talker = m.talker
    device = talker.device

    prefill, trailing_text_hidden, tts_pad_embed = build_prefill_embeds(
        qwen,
        text=text,
        language="English",
        ref_spk_embedding=ref_spk_embedding,
        ref_code=ref_code,
        ref_id=ref_id,
        use_icl=use_icl,
    )
    codes = target_codes.to(device=device, dtype=torch.long)  # [T, 16]
    n_frames = codes.shape[0]
    p_len = prefill.shape[1]

    # Sum codebook 0..15 embeddings for each target frame (matches modeling_qwen3_tts.py:1688-1698)
    codec_embed = talker.get_input_embeddings()(codes[:, 0])
    sub_embs = talker.code_predictor.get_input_embeddings()
    for q in range(1, m.config.talker_config.num_code_groups):
        codec_embed = codec_embed + sub_embs[q - 1](codes[:, q])

    # Align streaming trailing_text_hidden + tts_pad_embed across target frames 0..T-1
    t_trail = trailing_text_hidden.shape[1]
    if n_frames <= t_trail:
        text_steps = trailing_text_hidden[0, :n_frames]
    else:
        pad_steps = tts_pad_embed[0, 0].unsqueeze(0).expand(n_frames - t_trail, -1)
        text_steps = torch.cat([trailing_text_hidden[0], pad_steps], dim=0)

    step_embeds = (codec_embed + text_steps).unsqueeze(0)  # [1, T, D]
    full_embeds = torch.cat([prefill, step_embeds], dim=1)  # [1, P + T, D]

    seq_len = full_embeds.shape[1]
    attn_mask = torch.ones((1, seq_len), device=device, dtype=torch.long)
    pos_ids, _ = talker.get_rope_index(attn_mask)

    talker_out = talker.model(
        input_ids=None,
        attention_mask=attn_mask,
        position_ids=pos_ids,
        inputs_embeds=full_embeds,
        use_cache=False,
    )
    hidden = talker_out.last_hidden_state[0]  # [P + T, D]

    # Positions [P - 1 .. P + T - 1] predict [codes[0, 0] .. codes[T - 1, 0], EOS]
    pred_hiddens = hidden[p_len - 1 : p_len + n_frames]  # [T + 1, D]
    logits_c0 = talker.codec_head(pred_hiddens)  # [T + 1, V]
    eos_id = torch.tensor([m.config.talker_config.codec_eos_token_id], device=device, dtype=torch.long)
    labels_c0 = torch.cat([codes[:, 0], eos_id], dim=0)
    # Up-weight EOS token (8x) so LoRA preserves crisp end-of-utterance stopping instead of trailing silence.
    per_tok_c0 = nn_f.cross_entropy(logits_c0.float(), labels_c0, reduction="none")
    c0_weights = torch.ones_like(per_tok_c0)
    c0_weights[-1] = 8.0
    loss_c0 = (per_tok_c0 * c0_weights).sum() / c0_weights.sum()

    # Subtalker codebooks 1..15 conditioned on pred_hiddens[:T] (direct CE, no double shift!)
    sub_logits, _broken_loss = talker.forward_sub_talker_finetune(codes, pred_hiddens[:n_frames])
    loss_sub = nn_f.cross_entropy(
        sub_logits.reshape(-1, sub_logits.size(-1)).float(),
        codes[:, 1:].reshape(-1),
    )

    total_loss = loss_c0 + sub_weight * loss_sub
    return total_loss, float(loss_c0.item()), float(loss_sub.item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Qwen3-TTS 1.7B single-speaker LoRA adapter")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path.home() / ".genshin-quest-voice-over" / "training" / "paimon" / "dataset_codes.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / ".genshin-quest-voice-over" / "voices" / "chatterbox" / "characters" / "paimon.lora.pt",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    items: list[dict[str, Any]] = list(data["items"])
    ref_text: str = data["ref_text"]
    ref_code: torch.Tensor = data["ref_code"].long()
    ref_spk_embedding: torch.Tensor = data["ref_spk_embedding"].float()

    rng = random.Random(args.seed)
    rng.shuffle(items)
    val_count = max(8, min(16, len(items) // 12))
    val_items = items[:val_count]
    train_items = items[val_count:]
    print(f"Dataset: {len(train_items)} train / {len(val_items)} val utterances")

    t0 = time.perf_counter()
    qwen = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    m = qwen.model
    # Freeze all base weights
    for param in m.parameters():
        param.requires_grad_(False)

    # Free speech_tokenizer + speaker_encoder VRAM (not needed during code-space training)
    if m.speech_tokenizer is not None:
        m.speech_tokenizer.model.to("cpu")
    if m.speaker_encoder is not None:
        m.speaker_encoder.to("cpu")
    torch.cuda.empty_cache()

    scale_buf = torch.tensor(1.0, device="cuda:0", dtype=torch.bfloat16)
    wrapped = inject_lora(m.talker, r=args.rank, alpha=args.alpha, dropout=0.05, scale_buf=scale_buf)
    lora_params = [p for mod in wrapped.values() for p in (mod.lora_A, mod.lora_B)]
    n_trainable = sum(p.numel() for p in lora_params)
    print(
        f"Injected {len(wrapped)} LoRA layers ({n_trainable / 1e6:.2f}M trainable params) "
        f"in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated() / 1024**2:.0f} MiB"
    )

    # Enable gradient checkpointing on talker to stay comfortably inside 16 GB VRAM
    m.talker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    ref_id = qwen._tokenize_texts([qwen._build_ref_text(ref_text)])[0].to("cuda:0")

    def eval_val(label: str) -> float:
        m.talker.eval()
        tot, c0_sum, sub_sum = 0.0, 0.0, 0.0
        with torch.no_grad():
            for it in val_items:
                loss, l0, ls = compute_utterance_loss(
                    qwen,
                    text=it["text"],
                    target_codes=it["audio_codes"],
                    ref_spk_embedding=ref_spk_embedding,
                    ref_code=ref_code,
                    ref_id=ref_id,
                    use_icl=True,
                )
                tot += float(loss.item())
                c0_sum += l0
                sub_sum += ls
        n = len(val_items)
        print(f"  [VAL {label}] total={tot / n:.4f} (c0={c0_sum / n:.4f}, sub={sub_sum / n:.4f})")
        return tot / n

    best_val = eval_val("epoch 0 (base)")

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=0.01)
    total_opt_steps = math.ceil((len(train_items) * args.epochs) / args.grad_accum)
    warmup_steps = max(5, int(total_opt_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    opt_step = 0
    t_train = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        m.talker.train()
        rng.shuffle(train_items)
        optimizer.zero_grad(set_to_none=True)
        ep_loss, ep_c0, ep_sub = 0.0, 0.0, 0.0

        for idx, it in enumerate(train_items, start=1):
            # 80% ICL mode (matches live inference) + 20% x-vector mode (prevents ref shortcutting)
            use_icl = rng.random() < 0.8
            loss, l0, ls = compute_utterance_loss(
                qwen,
                text=it["text"],
                target_codes=it["audio_codes"],
                ref_spk_embedding=ref_spk_embedding,
                ref_code=ref_code,
                ref_id=ref_id,
                use_icl=use_icl,
            )
            (loss / args.grad_accum).backward()
            ep_loss += float(loss.item())
            ep_c0 += l0
            ep_sub += ls

            if idx % args.grad_accum == 0 or idx == len(train_items):
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        n_tr = len(train_items)
        cur_lr = scheduler.get_last_lr()[0]
        elapsed = time.perf_counter() - t_train
        peak_mib = torch.cuda.max_memory_allocated() / 1024**2
        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | lr={cur_lr:.2e} | "
            f"train={ep_loss / n_tr:.4f} (c0={ep_c0 / n_tr:.4f}, sub={ep_sub / n_tr:.4f}) | peak_vram={peak_mib:.0f} MiB"
        )
        val_loss = eval_val(f"epoch {epoch}")
        if val_loss < best_val:
            best_val = val_loss
            save_lora_checkpoint(
                args.output,
                wrapped,
                r=args.rank,
                alpha=args.alpha,
                meta={
                    "base_model": args.model,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_utterances": len(train_items),
                },
            )
            print(f"  -> Saved new best LoRA checkpoint (val={val_loss:.4f}) to {args.output}")

    print(f"Training finished in {time.perf_counter() - t_train:.1f}s | best_val={best_val:.4f}")


if __name__ == "__main__":
    main()
