# RAP-LDP: Reinforcement Adaptive Perturbation for Local Differential Privacy in Pre-trained Language Models

Official PyTorch implementation of **RAP-LDP**, a reinforcement learning framework for privacy-preserving fine-tuning of Pre-trained Language Models (PLMs) in split edge-cloud environments.

## Overview

RAP-LDP casts forward-pass Local Differential Privacy (LDP) representation control as a sequential decision-making problem. Driven exclusively by post-processed feedback (released noisy embedding statistics, completed-interval server losses, and public training progress), a Soft Actor-Critic (SAC) controller coordinates three sensitivity-invariant operations under pre-calibrated isotropic Gaussian noise $\mathcal{N}(0, \sigma^2 C^2 I)$ and client-side randomized-response label protection ($p = 0.9$, $\epsilon_{\text{label}} = \ln 9$):

1. **Residual-Prior Adaptive Layer Fusion:** Aggregates representations across the embedding output and all $L$ Transformer layers with progressive blending from the final encoder layer.
2. **Pre-Clipping Semantics-Aware Signal Scaling:** Scales token representations by $1 / (1 + \beta_t \mathcal{S}_i)$ strictly prior to clipping, preserving the global Frobenius-norm bound $C$ without introducing data dependence into the noise scale.
3. **Simplex-Constrained Sequence-Block Clipping:** Partitions each sequence matrix into $K$ disjoint blocks clipped in Frobenius norm to $C_{k,t} = C\sqrt{p_{k,t}}$ ($\sum_{k=1}^K p_{k,t} = 1$), guaranteeing $\|\bar{H}_t(x)\|_F \le C$ independent of the controller's continuous actions.

While client-side local perturbation holds unconditionally without a trusted server, cross-paradigm comparisons against centralized DP baselines follow the DP-Forward shuffle-model accounting convention with separate reporting of local ($\epsilon_{\text{local}}$) and shuffle-model reference ($\epsilon_{\text{PRV}}$) parameters.

## Repository Structure

* `train_rap_ldp.py`: Main training script for RAP-LDP and static/ablation forward-pass LDP variants.
* `rap_ldp_components.py`: SAC Actor-Critic modules, state encoder, replay buffer, residual layer fusion, pre-clipping semantic scaling, and simplex-constrained sequence-block clipping.
* `privacy_accounting.py`: Local Gaussian DP / SeqLDP accounting, client-side label randomized response, DP-Forward shuffle-model PRV reference calibration, and RDP privacy filter.
* `local_gdp_admission.py`: Exact rational-arithmetic per-record local GDP pre-release admission ledger for adaptive-$\sigma$ extensions.
* `train_baselines.py`: Local reproduction scripts for Non-Private, DP-SGD (Opacus), and DP-LoRA baselines.
* `evaluate_attacks.py`: Empirical privacy evaluation suite (Confidence/Entropy Membership Inference Attacks and token-level Embedding Inversion Attacks).
* `run_rap_ldp.sh`: Ready-to-run shell script using the unified benchmark configuration from the paper.
* `tests/test_local_gdp_admission.py`: Unit tests for the pre-release local GDP admission ledger.

## Installation

```bash
pip install -r requirements.txt
```

## Default Benchmark Configuration

All cross-dataset (SST-2, IMDb, QQP) and cross-backbone (BERT-base, RoBERTa-base, DistilBERT-base) main experiments use the following shared configuration (trained from scratch on each run):

| Parameter | Value |
| :--- | :--- |
| Epochs / Batch Size / Max Length | `3` / `32` / `128` |
| Learning Rate / Global Clipping Norm $C$ | `2e-5` / `1.0` |
| Sequence Blocks $K$ / Label RR Retention $p$ | `12` / `0.9` ($\epsilon_{\text{label}} = \ln 9$) |
| SAC Warmup / Blending / Decision Interval | `200` / `500` / `10` steps |
| Replay Buffer Capacity / $B_{\min}$ / Replay Batch | `10,000` / `32` / `32` |
| SAC Updates per Decision / Hidden Width | `2` / `256` (2-layer MLP) |
| Entropy $\alpha$ / Discount $\gamma$ / Soft Update $\tau$ | `0.2` / `0.99` / `0.005` |
| Reward Scaling $s_r$ / Seeds | `0.02` / `42, 43, 44` |

## Usage

### 1. Train RAP-LDP (Default Benchmark Script)

```bash
bash run_rap_ldp.sh
```

Or run `train_rap_ldp.py` directly (e.g., BERT-base on SST-2 at reference tier $\epsilon \approx 1$):

```bash
python train_rap_ldp.py \
    --model_name bert-base-uncased \
    --task_name sst2 \
    --num_epochs 3 \
    --train_batch_size 32 \
    --eval_batch_size 128 \
    --learning_rate 2e-5 \
    --max_seq_length 128 \
    --epsilon 1.0 \
    --delta 1e-5 \
    --norm_c 1.0 \
    --num_blocks 12 \
    --rl_interval 10 \
    --sac_start_steps 200 \
    --blend_steps 500 \
    --sac_min_buffer 32 \
    --sac_batch_size 32 \
    --sac_updates_per_interval 2 \
    --reward_mode utility \
    --utility_scale 0.02 \
    --seed 42 \
    --save_model \
    --output_dir ./outputs/rap_ldp_bert_sst2_eps1_s42
```

To run the static last-layer baseline (`No-Fusion`) or a fixed static configuration (`No-RL`), pass `--disable_rl` (optionally with `--static_last_k`, `--static_beta`, and `--static_block_shares`).

### 2. Reproduce Centralized Baselines

```bash
# Non-private baseline
python train_baselines.py --method nonprivate --model_name bert-base-uncased --task_name sst2 \
    --batch_size 32 --epochs 3 --lr 2e-5 --seed 42 --output_dir ./outputs/nonprivate_bert_sst2_s42

# DP-SGD (Li et al., ICLR 2022 configuration)
python train_baselines.py --method dpsgd --model_name bert-base-uncased --task_name sst2 \
    --epsilon 1.0 --delta 1e-5 --batch_size 1024 --physical_batch_size 32 --epochs 3 \
    --lr 1e-3 --clip 0.1 --linear_decay --seed 42 --output_dir ./outputs/dpsgd_bert_sst2_eps1_s42

# DP-LoRA (Yu et al., ICLR 2022 configuration)
python train_baselines.py --method dplora --model_name bert-base-uncased --task_name sst2 \
    --epsilon 1.0 --delta 1e-5 --lora_r 16 --batch_size 2000 --physical_batch_size 32 --epochs 50 \
    --lr 1e-3 --clip 10.0 --weight_decay 0.01 --seed 42 --output_dir ./outputs/dplora_bert_sst2_eps1_s42
```

### 3. Empirical Privacy Attack Evaluation (MIA & Embedding Inversion)

```bash
python evaluate_attacks.py \
    --run_dirs ./outputs/rap_ldp_bert_sst2_eps1_s42 \
    --n_aux 20000 \
    --replace_rate 0.1 \
    --out ./outputs/attack_results.json
```

### 4. Unit Tests (Pre-Release Local GDP Admission)

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{huang2026rapldp,
  title={RAP-LDP: Reinforcement Adaptive Perturbation for Local Differential Privacy in Pre-trained Language Models},
  author={Huang, Jiawang and Wang, Ran and Chen, Aidong and Chen, Wenwen},
  journal={IEEE Internet of Things Journal},
  year={2026}
}
```
