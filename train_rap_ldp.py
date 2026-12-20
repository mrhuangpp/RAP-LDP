#!/usr/bin/env python3
"""
RAP-LDP training script for privacy-preserving fine-tuning of Pre-trained Language Models (PLMs).

Key properties:
  * Sensitivity-invariant representation control: residual-prior adaptive layer fusion,
    pre-clipping semantics-aware signal scaling, and simplex-constrained sequence-block
    Frobenius-norm clipping (sum_k C_k^2 = C^2) with isotropic Gaussian noise N(0, sigma^2 C^2 I).
  * Client-side one-time Randomized Response (RR) label protection (default p = 0.9, eps_label = ln 9).
  * Post-processing-only SAC controller with pre-release privacy budget admission.
  * Separate reporting of unconditional local (SeqLDP) and DP-Forward shuffle-model central budgets.
"""

import argparse
import copy
import ctypes
import ctypes.util
import json
import math
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from privacy_accounting import RDPFilter, ReleaseLedger, calibrate_sigma, rr_keep_prob
from rap_ldp_components import (
    ReplayBuffer,
    RunningMeanStd,
    SquashedGaussianActor,
    SACCritic,
    SharedStateEncoder,
    apply_rap_ldp,
    release_pooled,
    semantic_pool,
    build_state_vector,
    compute_embedding_norm_stats,
    compute_reward,
    parse_action_residual,
)

TASK_KEYS = {"sst2": ("sentence", None), "imdb": ("text", None), "qqp": ("question1", "question2")}


# ---------------------------------------------------------------------------- #
# Model wrapper
# ---------------------------------------------------------------------------- #

class RAPLDPClassifier(nn.Module):
    """Split forward architecture: local encoder (all layers) before perturbation, server task head after noise.

    Decoder-only models (Llama) use left padding and the last token as the pooled position; the
    released vector is the post-norm last-token state and the post-noise part is the score layer.
    """

    def __init__(self, base_model, release="tokens", bos_token_id=None):
        super().__init__()
        self.base_model = base_model
        self.release = release
        self.config = base_model.config
        self.bos_token_id = bos_token_id
        self.frozen_pre_noise = False
        for name in ("bert", "roberta", "distilbert"):
            if hasattr(base_model, name):
                self.encoder, self.arch = getattr(base_model, name), name
                break
        else:
            if getattr(base_model.config, "model_type", None) in ("llama", "qwen2", "qwen3") and release == "pooled":
                self.encoder, self.arch = base_model.model, "decoder"
            else:
                raise ValueError("Unsupported architecture")

    def freeze_token_backbone(self):
        if self.arch != "bert" or self.release != "tokens":
            raise ValueError("Frozen local experiment requires BERT token release")
        self.frozen_pre_noise = True
        # BertModel.forward would otherwise run its pooler on the unperturbed state.
        self.post_pooler = self.encoder.pooler
        self.encoder.pooler = None
        self.requires_grad_(False)
        for p in self.post_noise_parameters():
            p.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen_pre_noise:
            self.encoder.eval()
        return self

    def bert_pooler(self):
        return self.post_pooler if self.frozen_pre_noise else self.encoder.pooler

    def post_noise_parameters(self):
        if self.arch == "decoder":
            return [p for p in self.base_model.score.parameters() if p.requires_grad]
        if self.arch == "bert":
            return list(self.bert_pooler().parameters()) + list(self.base_model.classifier.parameters())
        if self.arch == "distilbert":
            return list(self.base_model.pre_classifier.parameters()) + list(self.base_model.classifier.parameters())
        return list(self.base_model.classifier.parameters())

    def head(self, h):
        if self.arch == "bert":
            return self.base_model.classifier(self.base_model.dropout(self.bert_pooler()(h)))
        if self.arch == "roberta":
            return self.base_model.classifier(h)
        x = F.relu(self.base_model.pre_classifier(h[:, 0]))
        return self.base_model.classifier(self.base_model.dropout(x))

    def pre_head(self, x):
        """Pre-noise part of the task head applied to a pooled vector (DP-Forward 'output' position)."""
        if self.arch == "decoder":
            return x
        if self.arch == "bert":
            return torch.tanh(self.encoder.pooler.dense(x))
        if self.arch == "roberta":
            c = self.base_model.classifier
            return torch.tanh(c.dense(c.dropout(x)))
        return F.relu(self.base_model.pre_classifier(x))

    def post_head(self, r):
        if self.arch == "decoder":
            return self.base_model.score(r)
        if self.arch == "bert":
            return self.base_model.classifier(self.base_model.dropout(r))
        if self.arch == "roberta":
            c = self.base_model.classifier
            return c.out_proj(c.dropout(r))
        return self.base_model.classifier(self.base_model.dropout(r))

    def forward(self, input_ids, attention_mask, mech, need_attentions):
        if self.arch == "decoder":
            return self.forward_decoder(input_ids, attention_mask, mech, need_attentions)
        if self.frozen_pre_noise:
            if mech.get("standard_normal_like") is None or mech["sigma"] <= 0:
                raise ValueError("Frozen token release requires private Gaussian noise")
            with torch.no_grad():
                released = self.release_tokens(input_ids, attention_mask, mech, need_attentions)
            return self.head(released), released
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True, output_attentions=need_attentions, return_dict=True)
        if self.release == "pooled":
            fused = torch.zeros_like(out.hidden_states[0])
            for w, h in zip(mech["w"], out.hidden_states):
                fused = fused + w * h
            pooled = semantic_pool(fused, out.attentions if need_attentions else None, mech["w"],
                                   attention_mask, mech["beta"])
            released = release_pooled(self.pre_head(pooled), mech["p"], mech["C"], mech["sigma"])
            return self.post_head(released), released
        released = self.perturb_tokens(out, mech, need_attentions)
        return self.head(released), released

    def release_tokens(self, input_ids, attention_mask, mech, need_attentions):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True, output_attentions=need_attentions, return_dict=True)
        return self.perturb_tokens(out, mech, need_attentions)

    @staticmethod
    def perturb_tokens(out, mech, need_attentions):
        return apply_rap_ldp(
            layer_outputs=list(out.hidden_states),
            layer_weights=mech["w"],
            block_shares=mech["p"],
            total_norm_c=mech["C"],
            noise_multiplier=mech["sigma"],
            attention_outputs=out.attentions if need_attentions else None,
            attn_influence=mech["beta"],
            standard_normal_like=mech.get("standard_normal_like"),
        )

    def forward_decoder(self, input_ids, attention_mask, mech, need_attentions):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                               output_hidden_states=True, output_attentions=need_attentions, return_dict=True)
        hs = out.hidden_states  # embeddings + one entry per layer; the last one is already final-normed
        fused = torch.zeros_like(hs[-1], dtype=torch.float32)
        for i, (w, h) in enumerate(zip(mech["w"], hs)):
            if i < len(hs) - 1:
                if float(w) < 1e-6:
                    continue
                h = self.encoder.norm(h)  # intermediate residual streams brought to the final-norm scale
            fused = fused + w * h.float()
        # BOS is an attention sink in decoder-only models; it is excluded from the semantic weights
        token_mask = attention_mask if self.bos_token_id is None else attention_mask * (input_ids != self.bos_token_id)
        pooled = semantic_pool(fused, out.attentions if need_attentions else None, mech["w"],
                               attention_mask, mech["beta"], pool_index=-1, token_mask=token_mask)
        if mech.get("no_dp"):
            released = pooled
        else:
            released = release_pooled(pooled, mech["p"], mech["C"], mech["sigma"])
        return self.post_head(released), released


# ---------------------------------------------------------------------------- #
# Data
# ---------------------------------------------------------------------------- #

def load_task(args, tokenizer):
    if args.task_name == "imdb":
        raw = load_dataset("imdb")
        train, test = raw["train"], raw["test"]
    else:
        raw = load_dataset("glue", args.task_name)
        train, test = raw["train"], raw["validation"]
    k1, k2 = TASK_KEYS[args.task_name]

    def tok(ex):
        # trailing spaces would make a whitespace token the pooled last token of a decoder-only model
        texts = tuple([t.strip() for t in ex[k]] for k in (k1, k2) if k is not None)
        return tokenizer(*texts, truncation=True, padding="max_length", max_length=args.max_seq_length)

    keep = ["input_ids", "attention_mask", "label"]
    train = train.map(tok, batched=True, remove_columns=[c for c in train.column_names if c != "label"])
    test = test.map(tok, batched=True, remove_columns=[c for c in test.column_names if c != "label"])
    train.set_format("torch", columns=keep)
    test.set_format("torch", columns=keep)
    return train, test


def randomize_labels(labels: np.ndarray, eps_label: float, num_labels: int, seed: int):
    """Randomized response, applied once before training (DP-Forward, Theorem 2 / sanitize_labels)."""
    rng = np.random.RandomState(seed)
    keep_p = rr_keep_prob(eps_label, num_labels)
    flip = rng.rand(len(labels)) > keep_p
    offset = rng.randint(1, num_labels, size=len(labels))
    noisy = np.where(flip, (labels + offset) % num_labels, labels)
    return noisy, float(flip.mean())


# ---------------------------------------------------------------------------- #
# Training
# ---------------------------------------------------------------------------- #

class PrivateGaussian:
    """System OpenSSL CSPRNG, followed by finite-precision Box-Muller on device.

    The system RNG is not seeded or checkpointed by the experiment. This is a
    research implementation of the Gaussian mechanism, not a hardened sampler.
    """

    def __init__(self):
        library = ctypes.util.find_library("crypto")
        if not library:
            raise RuntimeError("Frozen Gaussian release requires system libcrypto")
        self._lib = ctypes.CDLL(library)
        self._rand_bytes = self._lib.RAND_bytes
        self._rand_bytes.argtypes = (ctypes.c_void_p, ctypes.c_int)
        self._rand_bytes.restype = ctypes.c_int

    def __call__(self, tensor):
        n = tensor.numel()
        raw = np.empty(2 * ((n + 1) // 2), dtype=np.int64)
        if self._rand_bytes(raw.ctypes.data, raw.nbytes) != 1:
            raise RuntimeError("OpenSSL private Gaussian randomness unavailable")
        bits = torch.from_numpy(raw).to(tensor.device)
        uniform = ((bits >> 12).to(torch.float64) + (2.0**51 + 0.5)) * 2.0**-52
        u, v = uniform.chunk(2)
        radius = torch.sqrt(-2 * u.log())
        angle = (2 * math.pi) * v
        return torch.cat((radius * angle.cos(), radius * angle.sin()))[:n].reshape(tensor.shape)


def private_binary_rr(labels, eps_label):
    rng = random.SystemRandom()
    keep = rr_keep_prob(eps_label, 2)
    return [int(y) ^ int(rng.random() >= keep) for y in labels]


def evaluate(model, loader, mech, device, need_attn, add_noise=True):
    model.eval()
    correct, total = 0, 0
    m = dict(mech) if add_noise else dict(mech, sigma=0.0)
    with torch.no_grad():
        for batch in loader:
            logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device), m, need_attn)
            correct += (logits.argmax(-1).cpu() == batch["label"]).sum().item()
            total += batch["label"].numel()
    model.train()
    return correct / total


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    frozen_arm = args.frozen_local
    learned_sigma = frozen_arm == "sac_learned" if frozen_arm else args.sigma_mode == "adaptive"
    if args.replay_sigma is not None and (not math.isfinite(args.replay_sigma) or args.replay_sigma <= 0
            or args.no_dp or frozen_arm or args.sigma_mode != "fixed"):
        raise ValueError("--replay_sigma requires a positive fixed multiplier in the trainable DP protocol")
    if args.static_block_shares is not None and (not args.disable_rl or frozen_arm
            or len(args.static_block_shares) != args.num_blocks
            or not all(math.isfinite(v) and v > 0 for v in args.static_block_shares)
            or not math.isclose(sum(args.static_block_shares), 1.0, abs_tol=1e-7)):
        raise ValueError("Static block shares must be positive, sum to one, and match --num_blocks with --disable_rl")
    if frozen_arm:
        from local_gdp_admission import LocalGDPAdmission
        if (args.task_name != "sst2" or args.model_name != "bert-base-uncased" or args.num_labels != 2
                or args.release != "tokens" or args.no_dp or args.lora_r or args.holdout_frac
                or args.sigma_mode != "fixed" or args.disable_rl or args.label_eps <= 0 or args.norm_c <= 0
                or args.static_last_k != 1 or args.static_beta != 0):
            raise ValueError("Use --frozen_local with BERT SST-2/token and the frozen-arm controls only")
        if frozen_arm == "sac_scheduled" and args.num_epochs != 3:
            raise ValueError("The [0.8, 1, 1.2] relative cost schedule requires three epochs")
        # Logs may be in the parent, but each trial's result directory must not exist.
        out_dir.mkdir(parents=True, exist_ok=False)
        use_rl = frozen_arm != "static_fixed"
        private_gaussian = PrivateGaussian()
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        use_rl = not args.disable_rl
    if args.no_dp:
        args.label_eps = 0.0

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    config = AutoConfig.from_pretrained(args.model_name, num_labels=args.num_labels)
    decoder = config.model_type in ("llama", "qwen2", "qwen3")
    if decoder:
        # left padding so that position -1 is the last real token; pad = eos as in the HF Llama recipes
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        config.pad_token_id = tokenizer.pad_token_id
    needs_attn = (use_rl and args.ablation_mode != "no_sana") or args.static_beta > 0
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, config=config, attn_implementation="eager" if (needs_attn or not decoder) else "sdpa")
    if args.lora_r > 0:
        from peft import LoraConfig, get_peft_model
        base = get_peft_model(base, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, modules_to_save=["score"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        base.print_trainable_parameters()
        base = base.base_model.model  # LoRA layers are injected in place
    model = RAPLDPClassifier(base, release=args.release,
                             bos_token_id=tokenizer.bos_token_id if decoder else None).to(device)
    if frozen_arm:
        model.freeze_token_backbone()
    post_params = model.post_noise_parameters()
    if frozen_arm:
        assert {id(p) for p in model.parameters() if p.requires_grad} == {id(p) for p in post_params}
        assert not model.encoder.training and model.post_pooler.training and model.base_model.classifier.training

    train_ds, test_ds = load_task(args, tokenizer)
    val_ds = None
    if args.holdout_frac > 0:
        # Tuning split carved out of the training set; the dev set stays untouched for reporting
        split = train_ds.train_test_split(test_size=args.holdout_frac, seed=args.holdout_seed)
        train_ds, val_ds = split["train"], split["test"]
        train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        val_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    N = len(train_ds)
    flip_rate = 0.0
    if frozen_arm:
        # A fixed, public row position identifies the same record at every visit;
        # it contains no text, label or content-derived hash and is not logged.
        noisy = private_binary_rr(train_ds.with_format(None)[:]["label"], args.label_eps)
        train_ds = train_ds.remove_columns("label").add_column("label", noisy).add_column("record_id", list(range(N)))
        train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label", "record_id"])
        print(f"N={N}, frozen arm={frozen_arm}, label RR eps={args.label_eps:.3f}, smoke={bool(args.debug_max_steps)}")
    else:
        if args.label_eps > 0:
            noisy, flip_rate = randomize_labels(np.array(train_ds["label"]), args.label_eps, args.num_labels, args.seed)
            train_ds = train_ds.remove_columns("label").add_column("label", noisy.tolist())
            train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        print(f"N={N}, label RR eps={args.label_eps:.3f}, flipped {flip_rate * 100:.2f}% of training labels")

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.train_batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False) if val_ds is not None else None
    act_kw = dict(layer_prior=args.layer_prior, layer_scale=args.layer_scale, block_scale=args.block_scale,
                  beta_max=args.beta_max, pooled_release=args.release == "pooled")
    total_steps = args.num_epochs * len(train_loader)

    # ---- privacy calibration (non-adaptive, before seeing any data) ----
    acc_name = "rdp" if args.sigma_mode == "adaptive" else "prv"
    t0 = time.time()
    if args.no_dp:
        sigma_ref = 0.0
    elif args.replay_sigma is not None:
        sigma_ref = args.replay_sigma  # Reuse a recorded run's multiplier, before newer ledger-grid rounding.
    else:
        sigma_ref = calibrate_sigma(args.epsilon, args.delta, N, args.num_epochs, args.label_eps, acc_name)
        if args.sigma_mode == "fixed":
            # round UP onto the ledger grid, so that the ledger (which rounds down) reports eps <= target
            sigma_ref = (math.ceil(sigma_ref / 1e-3) + 1e-6) * 1e-3
    if frozen_arm:
        print(f"sigma_ref={sigma_ref:.4f} (fixed PRV calibration label={args.epsilon:g}, {time.time() - t0:.0f}s; not a run central guarantee)")
        local_filter = LocalGDPAdmission(N, args.num_epochs, sigma_ref)
        schedule_cost = (0.8, 1.0, 1.2) if frozen_arm == "sac_scheduled" else None
        ledger = rdp_filter = None
    else:
        print(f"sigma_ref={sigma_ref:.4f} ({acc_name}, target central eps={args.epsilon}, {time.time() - t0:.0f}s)")
        ledger = ReleaseLedger(N, args.delta, args.label_eps, sigma_grid=5e-3 if args.sigma_mode == "adaptive" else 1e-3)
        rdp_filter = RDPFilter(1.0 / N, args.delta, args.epsilon, args.label_eps) if args.sigma_mode == "adaptive" else None

    # ---- controller ----
    num_layers = config.num_hidden_layers + 1
    K = args.num_blocks
    action_dim = num_layers + K + 1 + int(learned_sigma)
    state_dim = 15 + K
    static_w = torch.zeros(num_layers, device=device)
    static_w[-1] = 1.0
    mech = {"w": static_w, "p": torch.full((K,), 1.0 / K, device=device), "C": args.norm_c,
            "sigma": sigma_ref, "beta": 0.0, "no_dp": args.no_dp}
    assert config.hidden_size % K == 0, f"--num_blocks must divide hidden size {config.hidden_size}"
    if not use_rl:
        # Static diagnostics: uniform fusion of the last k layers and/or a fixed semantic factor
        w_fixed = torch.zeros(num_layers, device=device)
        w_fixed[-args.static_last_k:] = 1.0 / args.static_last_k
        mech.update(w=w_fixed, beta=args.static_beta)
        if args.static_block_shares is not None:
            mech["p"] = torch.tensor(args.static_block_shares, dtype=static_w.dtype, device=device)
    if use_rl:
        state_enc = SharedStateEncoder(state_dim, hidden=128, embed_dim=128).to(device)
        actor = SquashedGaussianActor(128, action_dim, hidden=args.sac_hidden).to(device)
        nn.init.constant_(actor.log_std_head.bias, args.init_log_std)
        critic = SACCritic(128, action_dim, hidden=args.sac_hidden).to(device)
        critic_tgt = copy.deepcopy(critic)
        actor_opt = optim.Adam(actor.parameters(), lr=args.actor_lr)
        critic_opt = optim.Adam(critic.parameters(), lr=args.critic_lr)
        buffer = ReplayBuffer(args.sac_buffer_size, 128, action_dim, device)
        state_norm = RunningMeanStd(state_dim, device=device)

    optimizer = optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.learning_rate)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)

    # interval statistics, all post-processing of released tensors or server-side quantities
    interval_losses = deque(maxlen=args.rl_interval)
    last_post_grad = 0.0
    prev_interval_loss = None
    utility_ema = None
    pending = None  # (encoded_state, raw_action, spent_eps_at_decision)
    n_transitions, n_sac_updates = 0, 0
    rl_time = 0.0
    decisions_f = open(out_dir / "decisions.jsonl", "w", buffering=1 if frozen_arm else -1)
    if frozen_arm:
        releases_f = open(out_dir / "releases.jsonl", "x", buffering=1)
        release_totals = dict(proposed_sigma_sum=0.0, applied_sigma_sum=0.0, releases=0,
                              applied_mu2_sum=0.0, proposed_mu2_sum=0.0, projected_batches=0)
        train_n_correct = train_loss_sum = 0.0
    history = []
    stopped_early = False
    global_step = 0
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def sac_update():
        nonlocal n_sac_updates
        s, a, r, s2, d = buffer.sample(args.sac_batch_size)
        with torch.no_grad():
            a2, logp2 = actor.sample(s2)
            q1t, q2t = critic_tgt(s2, a2)
            y = r + args.gamma * (1 - d) * (torch.min(q1t, q2t) - args.alpha * logp2)
        q1, q2 = critic(s, a)
        loss_q = F.smooth_l1_loss(q1, y) + F.smooth_l1_loss(q2, y)
        critic_opt.zero_grad()
        loss_q.backward()
        critic_opt.step()
        a_pi, logp_pi = actor.sample(s)
        q1p, q2p = critic(s, a_pi)
        loss_pi = (args.alpha * logp_pi - torch.min(q1p, q2p)).mean()
        actor_opt.zero_grad()
        loss_pi.backward()
        actor_opt.step()
        with torch.no_grad():
            for p_, pt in zip(critic.parameters(), critic_tgt.parameters()):
                pt.mul_(1 - args.tau).add_(args.tau * p_)
        n_sac_updates += 1
        return float(loss_q.item()), float(loss_pi.item())

    last_released = None
    last_enc = None

    def policy_mechanism():
        """Deterministic policy (tanh of the mean action) for evaluation."""
        if not use_rl or last_enc is None:
            return dict(mech, sigma=sigma_ref) if frozen_arm else mech
        with torch.no_grad():
            mu, _ = actor(last_enc)
        w_, p_, s_, b_ = parse_action_residual(torch.tanh(mu).squeeze(0), num_layers, K, sigma_ref,
                                               adaptive_sigma=learned_sigma,
                                               ablation_mode=args.ablation_mode, **act_kw)
        return {"w": w_, "p": p_, "C": args.norm_c,
                "sigma": (s_ if frozen_arm else max(s_, sigma_ref)) if learned_sigma else s_, "beta": b_}

    for epoch in range(args.num_epochs):
        if ledger is not None:
            ledger.start_epoch()
        if frozen_arm:
            epoch_start = time.monotonic()
            epoch_loss_sum = epoch_correct = epoch_releases = 0
            epoch_initial_projected = release_totals["projected_batches"]
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.num_epochs}", mininterval=30)
        for batch in pbar:
            if frozen_arm and args.debug_max_steps and global_step >= args.debug_max_steps:
                stopped_early = True
                break
            global_step += 1
            if args.debug_max_steps and global_step > args.debug_max_steps:
                break
            bsz = batch["label"].numel()

            # ---------------- controller decision (uses only past outputs) ----------------
            if use_rl and global_step >= args.sac_start_steps and global_step % args.rl_interval == 0 \
                    and last_released is not None:
                t_rl = time.time()
                progress = (global_step - 1) / total_steps
                spent = local_filter.spent_fraction() if frozen_arm else (
                    rdp_filter.spent() if rdp_filter else args.epsilon * progress)
                spend_target = 1.0 if frozen_arm else args.epsilon
                utility = -float(np.mean(interval_losses))
                w_now = mech["w"].clamp_min(1e-8)
                state = build_state_vector(
                    embedding_norm_stats=compute_embedding_norm_stats(last_released),
                    utility=utility,
                    spent_eps=spent,
                    batch_loss=interval_losses[-1],
                    num_blocks=K,
                    target_epsilon=spend_target,
                    prev_loss=prev_interval_loss,
                    gradient_norm=last_post_grad,
                    attention_entropy=float(-(w_now * w_now.log()).sum()),
                    device=device,
                )
                state[-K:] = mech["p"] * K  # current block budget shares (public, chosen by the controller)
                with torch.no_grad():
                    state_norm.update(state.unsqueeze(0))
                    enc = state_enc(state_norm.normalize(state.unsqueeze(0)))
                if utility_ema is None:
                    utility_ema = utility
                reward = None
                if pending is not None and args.reward_mode == "utility":
                    # Utility-only reward is also deliberately matched across all frozen SAC arms.
                    reward = math.tanh((utility - utility_ema) / args.utility_scale)
                    buffer.add(pending[0], pending[1], reward, enc.squeeze(0).cpu().numpy(), False)
                    n_transitions += 1
                elif pending is not None:
                    reward = compute_reward(
                        delta_utility=utility - utility_ema,
                        delta_epsilon=spent - pending[2],
                        current_step=global_step,
                        total_steps=total_steps,
                        target_epsilon=spend_target,
                        current_epsilon=spent,
                        reward_mode=args.reward_mode,
                        max_steps=total_steps,
                        steps_in_interval=args.rl_interval,
                    )
                    buffer.add(pending[0], pending[1], reward, enc.squeeze(0).cpu().numpy(), False)
                    n_transitions += 1
                utility_ema = 0.1 * utility + 0.9 * utility_ema
                losses_sac = None
                if buffer.size >= args.sac_min_buffer:
                    for _ in range(args.sac_updates_per_interval):
                        losses_sac = sac_update()
                with torch.no_grad():
                    a_raw, _ = actor.sample(enc)
                a_vec = a_raw.squeeze(0)
                w, p, sigma, beta = parse_action_residual(a_vec, num_layers, K, sigma_ref,
                                                          adaptive_sigma=learned_sigma,
                                                          ablation_mode=args.ablation_mode, **act_kw)
                last_enc = enc
                # Smooth progressive blending from the static last-layer prior
                blend = min(1.0, (global_step - args.sac_start_steps) / max(1, args.blend_steps))
                mech = {"w": blend * w + (1 - blend) * static_w,
                        "p": blend * p + (1 - blend) / K,
                        "C": args.norm_c,
                        "sigma": blend * sigma + (1 - blend) * sigma_ref,
                        "beta": blend * beta}
                pending = (enc.squeeze(0).cpu().numpy(), a_vec.cpu().numpy(), spent)
                prev_interval_loss = float(np.mean(interval_losses))
                rl_time += time.time() - t_rl
                decisions_f.write(json.dumps({
                    "step": global_step, "reward": reward, "utility": utility,
                    ("local_gdp_mean_spent_fraction" if frozen_arm else "spent_eps"): spent,
                    ("representation_policy_sigma" if frozen_arm else "sigma"): mech["sigma"], "beta": mech["beta"],
                    "w_argmax": int(mech["w"].argmax()), "w_entropy": float(-(mech["w"].clamp_min(1e-8) * mech["w"].clamp_min(1e-8).log()).sum()),
                    "p_max": float(mech["p"].max()), "p_min": float(mech["p"].min()),
                    "buffer": buffer.size, "transitions": n_transitions, "sac_updates": n_sac_updates,
                    "critic_loss": losses_sac[0] if losses_sac else None,
                    "actor_loss": losses_sac[1] if losses_sac else None,
                }) + "\n")

            # ---------------- budget check BEFORE release ----------------
            if rdp_filter is not None and not rdp_filter.admit(mech["sigma"], bsz):
                print(f"\nBudget exhausted before step {global_step}; no further release.")
                stopped_early = True
                break

            if frozen_arm:
                proposed_sigma = sigma_ref / math.sqrt(schedule_cost[epoch]) if schedule_cost else mech["sigma"]
                applied_sigma = local_filter.admit(batch["record_id"].tolist(), proposed_sigma)
                batch_mech = dict(mech, sigma=applied_sigma, standard_normal_like=private_gaussian)
            else:
                batch_mech = mech
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            need_attn = mech["beta"] > 0.01
            logits, released = model(input_ids, attn_mask, batch_mech, need_attn)
            if ledger is not None and not args.no_dp:
                ledger.record(mech["sigma"], bsz)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            last_post_grad = float(torch.sqrt(sum((q.grad.detach() ** 2).sum() for q in post_params if q.grad is not None)))
            optimizer.step()
            scheduler.step()

            interval_losses.append(float(loss.item()))
            last_released = released.detach()
            if frozen_arm:
                applied_cost, proposed_cost = (2 / applied_sigma)**2, (2 / proposed_sigma)**2
                projected = applied_sigma > proposed_sigma
                release_totals["applied_sigma_sum"] += applied_sigma * bsz
                release_totals["proposed_sigma_sum"] += proposed_sigma * bsz
                release_totals["applied_mu2_sum"] += applied_cost * bsz
                release_totals["proposed_mu2_sum"] += proposed_cost * bsz
                release_totals["projected_batches"] += projected
                release_totals["releases"] += bsz
                epoch_releases += bsz
                epoch_loss_sum += interval_losses[-1] * bsz
                epoch_correct += (logits.detach().argmax(-1) == labels).sum().item()
                releases_f.write(json.dumps({
                    "epoch": epoch + 1, "step": global_step, "released": bsz,
                    "proposed_sigma": proposed_sigma, "applied_sigma": applied_sigma, "projected": projected,
                    "applied_mu2_per_record": applied_cost, "proposed_mu2_per_record": proposed_cost,
                    "local_gdp_mean_spent_fraction": local_filter.spent_fraction(), "beta": mech["beta"],
                    "loss_rr": interval_losses[-1], "transitions": n_transitions, "sac_updates": n_sac_updates,
                    "elapsed_s": time.time() - t_start,
                }, allow_nan=False) + "\n")
            if global_step % 200 == 0:
                pbar.set_postfix(loss=f"{np.mean(interval_losses):.4f}", sigma=f"{batch_mech['sigma']:.3f}",
                                 beta=f"{mech['beta']:.2f}", trans=n_transitions, upd=n_sac_updates)

        eval_mech = policy_mechanism()
        if frozen_arm:
            train_n_correct += epoch_correct
            train_loss_sum += epoch_loss_sum
            epoch_train_time = time.monotonic() - epoch_start
            # The public dev split never feeds the controller or the optimizer. Keep
            # each learned representation, but use common sigma_ref for all arms.
            eval_matched = dict(eval_mech, sigma=sigma_ref, standard_normal_like=private_gaussian)
            eval_start = time.monotonic()
            acc_matched = evaluate(model, test_loader, eval_matched, device, eval_matched["beta"] > 0.01)
            history.append({
                "epoch": epoch + 1, "step": global_step, "released_embeddings_epoch": epoch_releases,
                "released_embeddings_cumulative": release_totals["releases"],
                "projected_batches_epoch": release_totals["projected_batches"] - epoch_initial_projected,
                "local_gdp_mean_spent_fraction": local_filter.spent_fraction(),
                "train_loss_rr": epoch_loss_sum / epoch_releases,
                "train_acc_rr": epoch_correct / epoch_releases,
                "acc_dev_matched_sigma_ref": acc_matched,
                "matched_eval_sigma": sigma_ref,
                "eval_representation": {"w_argmax": int(eval_mech["w"].argmax()),
                                        "w_last": float(eval_mech["w"][-1]),
                                        "p_max": float(eval_mech["p"].max()), "beta": eval_mech["beta"]},
                "epoch_train_time_s": epoch_train_time, "epoch_eval_time_s": time.monotonic() - eval_start,
                "elapsed_s": time.time() - t_start, "transitions": n_transitions, "sac_updates": n_sac_updates,
            })
            print(json.dumps(history[-1], allow_nan=False))
            if stopped_early:
                break
            continue
        acc_noisy = evaluate(model, test_loader, eval_mech, device, eval_mech["beta"] > 0.01, add_noise=True)
        acc_clean = evaluate(model, test_loader, eval_mech, device, eval_mech["beta"] > 0.01, add_noise=False)
        acc_last = evaluate(model, test_loader, mech, device, mech["beta"] > 0.01, add_noise=True) if use_rl else acc_noisy
        acc_val = evaluate(model, val_loader, eval_mech, device, eval_mech["beta"] > 0.01) if val_loader else None
        rec = {"epoch": epoch + 1, "step": global_step, "acc_noisy_inference": acc_noisy, "acc_val_noisy": acc_val,
               "acc_clean_inference": acc_clean, "acc_noisy_last_sampled_mech": acc_last,
               "eval_mech": {"w_argmax": int(eval_mech["w"].argmax()), "w_last": float(eval_mech["w"][-1]),
                             "p_max": float(eval_mech["p"].max()), "beta": eval_mech["beta"]},
               "elapsed_s": time.time() - t_start,
               "transitions": n_transitions, "sac_updates": n_sac_updates}
        history.append(rec)
        print(json.dumps(rec))
        if stopped_early:
            break

    decisions_f.close()
    if frozen_arm:
        releases_f.close()
        n = release_totals["releases"]
        report = local_filter.report()
        assert report["total_releases"] == n and report["admitted_batches"] == global_step
        assert math.isclose(report["sum_spend_mu2"], release_totals["applied_mu2_sum"], rel_tol=1e-9)
        assert report["projected_batches"] == release_totals["projected_batches"]
        if not stopped_early:
            assert n == N * args.num_epochs and global_step == total_steps
        args_log = vars(args).copy()
        args_log.pop("epsilon")
        args_log.pop("sigma_mode")
        final_policy = policy_mechanism()
        summary = {
            "args": args_log, "nonformal_smoke": bool(args.debug_max_steps), "N": N,
            "steps_run": global_step, "total_steps_planned": total_steps, "stopped_early": stopped_early,
            "calibration": {"method": "fixed_PRV_legacy_reference_only", "reference_epsilon_label": args.epsilon,
                            "sigma_ref": sigma_ref, "run_central_epsilon_claim": False},
            "local_representation_gdp": {**report, "mean_spent_fraction": local_filter.spent_fraction(),
                                         "guaranteed_mu_cap": math.sqrt(report["budget_mu2"])},
            "local_label_rr": {"epsilon": args.label_eps, "applications_per_record": 1},
            "relative_cost_schedule": schedule_cost,
            "mean_proposed_sigma": release_totals["proposed_sigma_sum"] / n,
            "mean_applied_sigma": release_totals["applied_sigma_sum"] / n,
            "sum_proposed_mu2": release_totals["proposed_mu2_sum"],
            "released_embeddings": n,
            "post_noise_trainable_parameter_names": [name for name, q in model.named_parameters() if q.requires_grad],
            "post_noise_trainable_parameter_count": sum(q.numel() for q in post_params),
            "backbone_eval_during_training": not model.encoder.training,
            "privacy_randomness": "label OS SystemRandom; representation system OpenSSL RAND_bytes and finite-precision Box-Muller; not hardened",
            "rl": {"transitions": n_transitions, "sac_updates": n_sac_updates, "controller_time_s": rl_time,
                   "trained_from_scratch": use_rl},
            "final_matched_eval_mechanism": {**{k: v.tolist() if torch.is_tensor(v) else v for k, v in final_policy.items()},
                                             "sigma": sigma_ref},
            "history": history, "final_acc_dev_matched_sigma_ref": history[-1]["acc_dev_matched_sigma_ref"],
            "train_loss_rr_all": train_loss_sum / n, "train_acc_rr_all": train_n_correct / n,
            "wall_time_s": time.time() - t_start,
            "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
        }
        if args.save_model:
            torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
                       out_dir / "post_noise_model.pt")
        with open(out_dir / "summary.json", "x") as f:
            json.dump(summary, f, indent=2, allow_nan=False)
        print(json.dumps({k: v for k, v in summary.items() if k not in ("args", "history")}, indent=2, allow_nan=False))
        return
    eps_c_est, eps_c_up = ledger.central_eps() if not args.no_dp else (float("inf"), float("inf"))
    summary = {
        "args": vars(args),
        "N": N, "total_steps_planned": total_steps, "steps_run": global_step, "stopped_early": stopped_early,
        "sigma_ref": sigma_ref, "sigma_accountant": acc_name,
        "label_flip_rate": flip_rate,
        "eps_central_prv_estimate": eps_c_est, "eps_central_prv_upper": eps_c_up,
        "eps_central_rdp_filter": rdp_filter.spent() if rdp_filter else None,
        "delta": args.delta,
        **(ledger.local_report() if not args.no_dp else {}),
        "released_embeddings": ledger.released(),
        "rl": {"transitions": n_transitions, "sac_updates": n_sac_updates, "B_min": args.sac_min_buffer,
               "interval": args.rl_interval, "start_step": args.sac_start_steps,
               "controller_time_s": rl_time, "trained_from_scratch": True} if use_rl else None,
        "final_mechanism": {k_: (v_.tolist() if torch.is_tensor(v_) else v_) for k_, v_ in policy_mechanism().items()},
        "history": history,
        "final_acc_noisy_inference": history[-1]["acc_noisy_inference"] if history else None,
        "final_acc_val_noisy": history[-1]["acc_val_noisy"] if history else None,
        "wall_time_s": time.time() - t_start,
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_model:
        # for the attack evaluation; the evaluation mechanism is stored in summary["final_mechanism"]
        # with LoRA only the trainable tensors (adapters + score) are stored
        keep = {n for n, q in model.named_parameters() if q.requires_grad} if args.lora_r > 0 else None
        torch.save({k_: v_ for k_, v_ in model.state_dict().items() if keep is None or k_ in keep},
                   out_dir / "model.pt")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("args", "history")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="RAP-LDP: Reinforcement Adaptive Perturbation for LDP in PLMs")
    ap.add_argument("--model_name", default="bert-base-uncased")
    ap.add_argument("--task_name", default="sst2", choices=list(TASK_KEYS))
    ap.add_argument("--num_labels", type=int, default=2)
    ap.add_argument("--max_seq_length", type=int, default=128)
    ap.add_argument("--num_epochs", type=int, default=3)
    ap.add_argument("--train_batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--learning_rate", type=float, default=2e-5)
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    # privacy
    ap.add_argument("--epsilon", type=float, default=1.0, help="target central epsilon (DP-Forward convention)")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--label_eps", type=float, default=math.log(9), help="RR on labels; ln 9 = keep prob 0.9 (DP-Forward)")
    ap.add_argument("--norm_c", type=float, default=1.0, help="total clipping norm C of the released tensor")
    ap.add_argument("--sigma_mode", default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument("--frozen_local", choices=["static_fixed", "sac_fixed", "sac_scheduled", "sac_learned"],
                    help="Opt in to the BERT/SST-2 token-release experiment with a per-record local GDP filter")
    ap.add_argument("--release", default="tokens", choices=["tokens", "pooled"],
                    help="tokens: perturb the fused n x d matrix; pooled: perturb the pooled vector (DP-Forward output)")
    # controller
    ap.add_argument("--disable_rl", action="store_true", help="static mechanism: last layer, uniform blocks, beta=0")
    ap.add_argument("--ablation_mode", default="none", choices=["none", "no_alf", "no_sana"])
    ap.add_argument("--static_last_k", type=int, default=1, help="with --disable_rl: fuse the last k layers uniformly")
    ap.add_argument("--static_beta", type=float, default=0.0, help="with --disable_rl: fixed semantic factor")
    ap.add_argument("--static_block_shares", type=float, nargs="+", help="with --disable_rl: fixed block shares summing to 1")
    ap.add_argument("--replay_sigma", type=float, help="fixed multiplier from a recorded run; bypasses recalibration for matched utility comparisons")
    ap.add_argument("--num_blocks", type=int, default=12)
    ap.add_argument("--rl_interval", type=int, default=10)
    ap.add_argument("--sac_start_steps", type=int, default=200)
    ap.add_argument("--blend_steps", type=int, default=500)
    ap.add_argument("--sac_min_buffer", type=int, default=32, help="B_min")
    ap.add_argument("--sac_buffer_size", type=int, default=10000)
    ap.add_argument("--sac_batch_size", type=int, default=32)
    ap.add_argument("--sac_updates_per_interval", type=int, default=2)
    ap.add_argument("--sac_hidden", type=int, default=256)
    ap.add_argument("--actor_lr", type=float, default=3e-4)
    ap.add_argument("--critic_lr", type=float, default=3e-4)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--reward_mode", default="utility",
                    choices=["utility", "log_ratio_asym", "budget_pace_log", "epsilon_guard", "soft_tanh"])
    ap.add_argument("--utility_scale", type=float, default=0.02, help="reward = tanh(delta_utility / scale)")
    ap.add_argument("--init_log_std", type=float, default=-1.0)
    ap.add_argument("--layer_prior", type=float, default=5.0, help="logit bonus of the last layer at a = 0")
    ap.add_argument("--layer_scale", type=float, default=3.0)
    ap.add_argument("--block_scale", type=float, default=2.0)
    ap.add_argument("--beta_max", type=float, default=1.5)
    ap.add_argument("--holdout_frac", type=float, default=0.0, help="tuning split taken from the training set")
    ap.add_argument("--holdout_seed", type=int, default=1234)
    ap.add_argument("--no_dp", action="store_true", help="non-private reference: no clipping, no noise, no label RR")
    ap.add_argument("--lora_r", type=int, default=0, help="> 0: LoRA on all linear layers (decoder-only backbones)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--debug_max_steps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--save_model", action="store_true", help="save weights for the attack evaluation")
    train(ap.parse_args())
