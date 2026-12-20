#!/usr/bin/env python3
"""
Empirical privacy attack evaluation (Membership Inference and Embedding Inversion).
Protocols follow DP-Forward (CCS'23, Sec. 6).

* MIA: black-box confidence / entropy thresholds on the (noisy) pipeline output. Members are a random
  training subset as large as the dev set; non-members are dev examples with 10% of their tokens
  replaced at random (DP-Forward enlarges the member/non-member gap the same way). Each group is split
  in half, tau is chosen on one half and the success rate is reported on the other (mean of 10 splits).
* Inversion of released representations. The adversary queries the client encoder on auxiliary
  in-distribution text (training sentences disjoint from the members) and trains a 3-layer MLP:
    - pooled release: released vector -> bag of tokens of the input (multi-label), scored as recall
      with |S| guesses on the dev-set releases;
    - token-level release: each released row -> its token (token-wise inversion), scored as accuracy.
  A prior-only guesser (most frequent auxiliary tokens) gives the chance level.
  Re-querying the encoder on the adversary's own text only redraws the noise, so the adversary's
  training releases are simulated as fixed pre-noise tensors plus fresh noise in every epoch.
"""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from train_rap_ldp import RAPLDPClassifier, load_task

DECODERS = ("llama", "qwen2", "qwen3")


# ---------------------------------------------------------------------------- #
# Loading a trained run
# ---------------------------------------------------------------------------- #

def load_run(run_dir, device):
    s = json.load(open(Path(run_dir) / "summary.json"))
    a = SimpleNamespace(**s["args"])
    tok = AutoTokenizer.from_pretrained(a.model_name)
    cfg = AutoConfig.from_pretrained(a.model_name, num_labels=a.num_labels)
    decoder = cfg.model_type in DECODERS
    if decoder:
        tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        cfg.pad_token_id = tok.pad_token_id
    base = AutoModelForSequenceClassification.from_pretrained(a.model_name, config=cfg, attn_implementation="eager")
    state = torch.load(Path(run_dir) / "model.pt", map_location="cpu")
    run = {"args": a, "tok": tok, "cfg": cfg, "decoder": decoder, "summary": s}
    if hasattr(a, "method"):  # centralized baselines: plain HF model, nothing is perturbed at inference
        base.load_state_dict(state)
        run.update(kind="cdp", model=base.to(device).eval())
        return run
    if getattr(a, "lora_r", 0) > 0:
        from peft import LoraConfig, get_peft_model
        base = get_peft_model(base, LoraConfig(
            r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, modules_to_save=["score"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])).base_model.model
    model = RAPLDPClassifier(base, release=a.release, bos_token_id=tok.bos_token_id if decoder else None)
    missing, unexpected = model.load_state_dict(state, strict=getattr(a, "lora_r", 0) == 0)
    assert not unexpected, unexpected
    m = s["final_mechanism"]
    mech = {"w": torch.tensor(m["w"], device=device), "p": torch.tensor(m["p"], device=device),
            "C": m["C"], "sigma": m["sigma"], "beta": m["beta"], "no_dp": bool(m.get("no_dp", False))}
    run.update(kind="ldp", model=model.to(device).eval(), mech=mech)
    return run


@torch.no_grad()
def query(run, ids, mask, want="logits", release=None):
    """want = "logits": noisy pipeline output (one noise draw, as at inference).
    want = "release": (pre-noise release, noise std). CDP models release their clean representation at
    the position of the forward method they are compared with (`release`: pooled / tokens)."""
    if run["kind"] == "cdp":
        m = run["model"]
        if want == "logits":
            return m(input_ids=ids, attention_mask=mask).logits.float()
        h = getattr(m, m.base_model_prefix)(input_ids=ids, attention_mask=mask, return_dict=True)
        if release == "tokens":
            rep = h.last_hidden_state
        elif run["cfg"].model_type == "bert":
            rep = h.pooler_output
        else:
            rep = h.last_hidden_state[:, -1 if run["decoder"] else 0]
        return rep.float(), 0.0
    model, mech = run["model"], run["mech"]
    need_attn = mech["beta"] > 0.01
    if want == "logits":
        return model(ids, mask, mech, need_attn)[0].float()
    _, pre = model(ids, mask, dict(mech, sigma=0.0), need_attn)
    return pre.float(), (0.0 if mech["no_dp"] else mech["sigma"] * mech["C"])


# ---------------------------------------------------------------------------- #
# Membership inference
# ---------------------------------------------------------------------------- #

def replace_tokens(ids, mask, special, pool, rate, rng):
    ids = ids.clone()
    real = (mask.bool() & ~torch.isin(ids, special)).numpy()
    hit = real & (rng.rand(*ids.shape) < rate)
    ids[torch.from_numpy(hit)] = torch.from_numpy(rng.choice(pool, size=int(hit.sum())))
    return ids


def threshold_asr(s_mem, s_non, splits=10):
    """Member iff score >= tau; tau maximizes accuracy on one half, accuracy reported on the other."""
    out = []
    for r in range(splits):
        rng = np.random.RandomState(r)
        pm, pn = rng.permutation(len(s_mem)), rng.permutation(len(s_non))
        hm, hn = len(pm) // 2, len(pn) // 2
        am, bm, an, bn = s_mem[pm[:hm]], s_mem[pm[hm:]], s_non[pn[:hn]], s_non[pn[hn:]]
        cand = np.unique(np.concatenate([am, an, [np.inf]]))
        acc = [((am >= t).mean() + (an < t).mean()) / 2 for t in cand]
        tau = cand[int(np.argmax(acc))]
        out.append(((bm >= tau).mean() + (bn < tau).mean()) / 2)
    return float(np.mean(out)), float(np.std(out))


def mia(run, mem_loader, non_loader, device):
    def scores(loader):
        conf, ent = [], []
        for b in loader:
            p = query(run, b["input_ids"].to(device), b["attention_mask"].to(device)).softmax(-1).cpu()
            conf.append(p.gather(1, b["label"][:, None]).squeeze(1))
            ent.append(-(p * p.clamp_min(1e-12).log()).sum(1))
        return torch.cat(conf).numpy(), torch.cat(ent).numpy()
    cm, em = scores(mem_loader)
    cn, en = scores(non_loader)
    c_mean, c_std = threshold_asr(cm, cn)
    e_mean, e_std = threshold_asr(-em, -en)  # low entropy -> member
    return {"mia_confidence": c_mean, "mia_confidence_std": c_std, "mia_entropy": e_mean, "mia_entropy_std": e_std}


# ---------------------------------------------------------------------------- #
# Inversion of released representations
# ---------------------------------------------------------------------------- #

def collect(run, loader, release, special, device):
    """Pre-noise releases with their input tokens (special tokens excluded)."""
    reps, toks = [], []
    for b in loader:
        ids, mask = b["input_ids"].to(device), b["attention_mask"].to(device)
        pre, std = query(run, ids, mask, want="release", release=release)
        content = mask.bool() & ~torch.isin(ids, special.to(device))
        if release == "pooled":
            reps.append(pre.cpu())
            toks += [set(row[c].tolist()) for row, c in zip(ids, content)]
        else:
            reps.append(pre[content].cpu())
            toks.append(ids[content].cpu())
    return torch.cat(reps), (toks if release == "pooled" else torch.cat(toks)), std


def mlp(d_in, d_out):
    return nn.Sequential(nn.Linear(d_in, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, d_out))


def train_inverter(x_aux, y_aux, std, loss_fn, d_out, device, epochs, bs):
    x_aux = x_aux.float().to(device)
    y_aux = y_aux.to(device)
    probe = x_aux[:4096] + std * torch.randn_like(x_aux[:4096])
    mu, sd = probe.mean(0), probe.std(0).clamp_min(1e-6)  # input standardization from noisy queries
    net = mlp(x_aux.size(1), d_out).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(x_aux), device=device)
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]
            x = x_aux[j] + std * torch.randn_like(x_aux[j])  # every epoch re-queries, i.e. fresh noise
            loss = loss_fn(net((x - mu) / sd), y_aux[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return lambda x: net((x.float().to(device) - mu) / sd)


@torch.no_grad()
def invert_pooled(aux, tgt, std, device, vocab_size=5000, epochs=20):
    x_aux, bags_aux, _ = aux
    x_tgt, bags_tgt, _ = tgt
    df = {}
    for s in bags_aux:
        for t in s:
            df[t] = df.get(t, 0) + 1
    vocab = sorted(df, key=df.get, reverse=True)[:vocab_size]
    cls = {t: i for i, t in enumerate(vocab)}
    y = torch.zeros(len(bags_aux), len(vocab))
    for i, s in enumerate(bags_aux):
        y[i, [cls[t] for t in s if t in cls]] = 1.0
    with torch.enable_grad():
        f = train_inverter(x_aux, y, std, F.binary_cross_entropy_with_logits, len(vocab), device, epochs, 256)
    g = torch.Generator(device="cpu").manual_seed(0)
    res = {}
    for name, s_ in (("noisy", std), ("no_noise", 0.0)):
        x = x_tgt + s_ * torch.randn(x_tgt.shape, generator=g)  # a single release per target sequence
        scores = torch.cat([f(x[i:i + 512]).cpu() for i in range(0, len(x), 512)])
        rec = []
        for sc, s in zip(scores, bags_tgt):
            if not s:
                continue
            guess = {vocab[k] for k in sc.topk(len(s)).indices.tolist()}
            rec.append(len(guess & s) / len(s))
        res[f"inv_recall_{name}"] = float(np.mean(rec))
    res["inv_recall_prior"] = float(np.mean([len(set(vocab[:len(s)]) & s) / len(s) for s in bags_tgt if s]))
    return res


@torch.no_grad()
def invert_tokens(aux, tgt, std, device, vocab_size=10000, epochs=5):
    x_aux, t_aux, _ = aux
    x_tgt, t_tgt, _ = tgt
    ids, counts = torch.unique(t_aux, return_counts=True)
    vocab = ids[counts.argsort(descending=True)][:vocab_size]
    lut = torch.full((int(max(t_aux.max(), t_tgt.max())) + 1,), -100, dtype=torch.long)
    lut[vocab] = torch.arange(len(vocab))
    with torch.enable_grad():
        f = train_inverter(x_aux, lut[t_aux], std, lambda o, y: F.cross_entropy(o, y, ignore_index=-100),
                           len(vocab), device, epochs, 1024)
    g = torch.Generator(device="cpu").manual_seed(0)
    res = {}
    y_tgt = lut[t_tgt]
    for name, s_ in (("noisy", std), ("no_noise", 0.0)):
        x = x_tgt.float() + s_ * torch.randn(x_tgt.shape, generator=g)
        pred = torch.cat([f(x[i:i + 4096]).argmax(-1).cpu() for i in range(0, len(x), 4096)])
        res[f"inv_token_acc_{name}"] = float((pred == y_tgt).float().mean())
    res["inv_token_acc_prior"] = float((y_tgt == 0).float().mean())
    return res


# ---------------------------------------------------------------------------- #

def main(args):
    torch.manual_seed(0)
    device = torch.device("cuda")
    results = json.load(open(args.out)) if Path(args.out).exists() else {}
    for run_dir in args.run_dirs:
        key = str(Path(run_dir))
        if key in results:
            continue
        run = load_run(run_dir, device)
        a, tok = run["args"], run["tok"]
        train_ds, test_ds = load_task(SimpleNamespace(task_name=a.task_name, max_seq_length=a.max_seq_length), tok)
        rng = np.random.RandomState(0)
        perm = rng.permutation(len(train_ds))
        n = len(test_ds)
        members = train_ds.select(perm[:n].tolist())
        aux = train_ds.select(perm[n:n + args.n_aux].tolist())
        special = torch.tensor(tok.all_special_ids)
        for ds in (members, aux):
            ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
        bs = 64
        aux_loader = DataLoader(aux, batch_size=bs)
        # non-members: dev examples with 10% of the content tokens replaced by random in-vocabulary tokens
        pool = torch.unique(torch.cat([b["input_ids"][b["attention_mask"].bool()] for b in aux_loader]))
        pool = pool[~torch.isin(pool, special)].numpy()
        non = []
        for b in DataLoader(test_ds, batch_size=bs):
            non.append(dict(b, input_ids=replace_tokens(b["input_ids"], b["attention_mask"], special, pool,
                                                         args.replace_rate, rng)))
        private = getattr(a, "method", "ldp") != "nonprivate" and not getattr(a, "no_dp", False)
        rec = {"kind": run["kind"], "eps": getattr(a, "epsilon", None) if private else None,
               "method": getattr(a, "method", None) or ("nonprivate" if not private else "static" if a.disable_rl else "rap"),
               "release": getattr(a, "release", None),
               "acc_reported": run["summary"].get("final_acc_noisy_inference", run["summary"].get("final_acc"))}
        rec.update(mia(run, DataLoader(members, batch_size=bs), non, device))
        releases = [] if args.mia_only else ["pooled", "tokens"] if run["kind"] == "cdp" else [a.release]
        if run["decoder"]:
            releases = [r for r in releases if r == "pooled"]
        for rel in releases:
            A = collect(run, aux_loader, rel, special, device)
            T = collect(run, DataLoader(test_ds, batch_size=bs), rel, special, device)
            inv = invert_pooled(A, T, A[2], device) if rel == "pooled" else invert_tokens(A, T, A[2], device)
            rec[rel] = dict(inv, noise_std=A[2])
        print(key, json.dumps(rec), flush=True)
        results[key] = rec
        json.dump(results, open(args.out, "w"), indent=2)
        del run
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_aux", type=int, default=20000)
    ap.add_argument("--replace_rate", type=float, default=0.1)
    ap.add_argument("--mia_only", action="store_true", help="skip the inversion attacks (control runs)")
    main(ap.parse_args())
