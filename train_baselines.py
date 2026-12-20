#!/usr/bin/env python3
"""
Centralized-DP baselines: non-private fine-tuning, DP-SGD (full model), and DP-LoRA.

* DP-SGD follows the protocol DP-Forward used for its DP-SGD row (CCS'23, Sec. 5.4): Opacus, Poisson
  sampling with q = b/N, b = 32, k = 3 epochs, lr = 2e-5, clipping C = 1, delta = 1e-5, PRV accountant.
* DP-LoRA follows Yu et al. (ICLR'22) bert_lora/README.md: LoRA on W_q, W_v with rank 16, batch 2000,
  lr 1e-3, clip 10, 50 epochs, weight decay 0.01; classifier head trainable.
  On Llama-3.2-1B the same recipe is applied to q_proj / v_proj; the frozen backbone is kept in bf16 and
  the adapters and the score head are trained in fp32.
Both protect (sequence, label) pairs, so no label RR is applied. Hyperparameters are taken from the
cited papers and not tuned on the private data.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from train_rap_ldp import TASK_KEYS, load_task


class CastLinear(torch.nn.Module):
    """fp32 linear head on top of a bf16 backbone (keeps Opacus' per-sample gradients in fp32)."""

    def __init__(self, linear):
        super().__init__()
        self.lin = linear.float()

    def forward(self, x):
        return self.lin(x.float())


def forward(model, b, device, model_type):
    ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
    kw = {}
    if model_type == "bert":
        # Opacus needs per-sample position/token-type ids; HF would otherwise broadcast a [1, L] buffer
        kw["token_type_ids"] = torch.zeros_like(ids)
        kw["position_ids"] = torch.arange(ids.size(1), device=device).unsqueeze(0).repeat(ids.size(0), 1)
    return model(input_ids=ids, attention_mask=mask, **kw).logits


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for b in loader:
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            correct += (logits.argmax(-1).cpu() == b["label"]).sum().item()
            total += b["label"].numel()
    model.train()
    return correct / total


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    cfg = AutoConfig.from_pretrained(args.model_name, num_labels=args.num_labels)
    decoder = cfg.model_type in ("llama", "qwen2", "qwen3")
    if decoder:
        # same input pipeline as train_rap_ldp.py: left padding, pad = eos, last token pooled by the HF head
        tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        cfg.pad_token_id = tok.pad_token_id
    if decoder and args.method == "dplora":
        # frozen backbone in bf16; LoRA adapters (peft casts them to fp32) and the score head train in fp32
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=cfg, torch_dtype=torch.bfloat16)
        model.score = CastLinear(model.score)
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                 target_modules=["q_proj", "v_proj"]))
        model = model.base_model.model  # adapters are injected in place
        for p in model.score.parameters():
            p.requires_grad = True
    else:
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, config=cfg, attn_implementation="eager")
    if args.method == "dplora" and not decoder:
        from peft import LoraConfig, get_peft_model
        targets = {"bert": ["query", "value"], "roberta": ["query", "value"], "distilbert": ["q_lin", "v_lin"]}[cfg.model_type]
        head = {"bert": ["classifier"], "roberta": ["classifier"], "distilbert": ["pre_classifier", "classifier"]}[cfg.model_type]
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                                 target_modules=targets, modules_to_save=head, task_type="SEQ_CLS"))
    model.to(device)
    model.train()
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ds, test_ds = load_task(args, tok)
    N = len(train_ds)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    test_loader = DataLoader(test_ds, batch_size=128)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                                  weight_decay=args.weight_decay)

    privacy_engine = None
    if args.method != "nonprivate":
        from opacus import PrivacyEngine
        privacy_engine = PrivacyEngine(accountant="prv")
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=train_loader, target_epsilon=args.epsilon,
            target_delta=args.delta, epochs=args.epochs, max_grad_norm=args.clip, poisson_sampling=True)
        print(f"noise multiplier = {optimizer.noise_multiplier:.4f}, q = {args.batch_size / N:.6f}")

    steps_per_epoch = int(np.ceil(N / args.batch_size))
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps_per_epoch * args.epochs) if args.linear_decay else None
    torch.cuda.reset_peak_memory_stats()
    t0, history = time.time(), []
    for epoch in range(args.epochs):
        if privacy_engine is not None:
            from opacus.utils.batch_memory_manager import BatchMemoryManager
            ctx = BatchMemoryManager(data_loader=train_loader, max_physical_batch_size=args.physical_batch_size,
                                     optimizer=optimizer)
        else:
            from contextlib import nullcontext
            ctx = nullcontext(train_loader)
        with ctx as loader:
            for step, b in enumerate(loader):
                if args.debug_max_steps and step >= args.debug_max_steps:
                    break
                if b["label"].numel() == 0:
                    continue
                logits = forward(model, b, device, cfg.model_type)
                loss = F.cross_entropy(logits, b["label"].to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # with BatchMemoryManager the scheduler must only advance on real (logical) steps
                if scheduler is not None and (privacy_engine is None or not optimizer._is_last_step_skipped):
                    scheduler.step()
        # evaluation does not touch the training RNG, so skipping it changes nothing but the wall time
        last = epoch + 1 == args.epochs
        acc = evaluate(model, test_loader, device) if last or (epoch + 1) % args.eval_every == 0 else None
        eps = privacy_engine.get_epsilon(args.delta) if privacy_engine else None
        rec = {"epoch": epoch + 1, "acc": acc, "eps": eps, "elapsed_s": time.time() - t0}
        history.append(rec)
        print(json.dumps(rec), flush=True)

    summary = {"args": vars(args), "N": N, "trainable_params": n_trainable,
               "noise_multiplier": getattr(optimizer, "noise_multiplier", None),
               "final_acc": history[-1]["acc"], "eps_central": history[-1]["eps"], "delta": args.delta,
               "history": history, "wall_time_s": time.time() - t0,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    if args.save_model:
        # for the attack evaluation; Opacus wraps the module in a GradSampleModule
        torch.save(getattr(model, "_module", model).state_dict(), out / "model.pt")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("args", "history")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["nonprivate", "dpsgd", "dplora"])
    ap.add_argument("--model_name", default="bert-base-uncased")
    ap.add_argument("--task_name", default="sst2", choices=list(TASK_KEYS))
    ap.add_argument("--num_labels", type=int, default=2)
    ap.add_argument("--max_seq_length", type=int, default=128)
    ap.add_argument("--epsilon", type=float, default=8.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--physical_batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--linear_decay", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--debug_max_steps", type=int, default=0)
    ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--eval_every", type=int, default=1, help="evaluate every k epochs (and after the last one)")
    main(ap.parse_args())
