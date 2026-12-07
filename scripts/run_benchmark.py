# -*- coding: utf-8 -*-
"""
Unified Multi-Seed x 5-Fold Benchmark Runner for CT255 Rumor Detection.
Runs Level 1 (NLP & Single-View GNN), Level 2 (BiGCN, ablations, BiGCN-Base+, EBGCN, RAGCL),
and Level 3 (BiGCN-Plus-Clean, User-ID ablation, Branch ablations, BiGCN-Plus-PLM).

Outputs per (dataset, model) directory under --save_dir:
  - fold_seed_results.csv   (all seed x fold metrics for both eval_mode='last' and 'snapshot5')
  - epoch_logs.csv          (per-epoch loss/acc/f1 for neural models)
  - results_multiseed.json  (aggregated multi-seed mean, std_all_runs, std_across_seeds, alt_eval)
  - summary_report.txt
  - confusion_matrix.png
  - training_curves.png
"""
import argparse
import copy
import json
import os
import random
import sys
import time
import types
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.baselines_gnn import build_baseline_model
from src.baselines_nlp import (
    extract_plm_embeddings,
    run_plm_fold,
    run_tfidf_linear_fold,
    run_tfidf_ridge_autoloo_fold,
    run_tfidf_ridge_fold,
)
from src.bigcn_plus import BiGCNPlus, compute_branch3_logits
from src.data_loader import (
    EARLY_DEADLINES_MIN,
    LABELS,
    N_STRUCT_BASE,
    N_STRUCT_EXT,
    build_sublinear_tfidf_features,
    find_data_root,
    fit_transform_bow_count,
    get_event_disjoint_kfold_splits,
    get_kfold_splits,
    get_temporal_split,
    load_dataset,
    make_batch,
    split_train_val_indices,
    truncate_tree_by_delay,
)
from src.metrics import (
    METRIC_KEYS,
    compute_metrics,
    confusion_matrix_np,
    summarize_multiseed_records,
)

NLP_MODELS = ["TF-IDF-Ridge", "TF-IDF-Ridge-AutoLOO", "TF-IDF-LR", "TF-IDF-SVC", "Text-PLM"]
LEVEL1_MODELS = ["MLP-BoW", "GCN-Single", "GraphSAGE-Single", "GAT-Single"]
LEVEL2_MODELS = [
    "BiGCN-Base",
    "BiGCN-NoRoot",
    "BiGCN-NoDropEdge",
    "BiGCN-TDOnly",
    "BiGCN-BUOnly",
    "BiGCN-Base+",
    "EBGCN",
    "RAGCL",
    "BiGCN-Base-AutoLOO",
    "EBGCN-AutoLOO",
    "RAGCL-AutoLOO",
]
LEVEL3_MODELS = [
    "BiGCN-Plus-B1Only",
    "BiGCN-Plus-B2Only",
    "BiGCN-Plus-B12",
    "BiGCN-Plus-Clean-NoGraph",
    "BiGCN-Plus-Clean",
    "BiGCN-Plus-UserID",
    "BiGCN-Plus-PLM",
]
FAIRNESS_MODELS = [
    "TF-IDF-Ridge-AutoLOO",
    "BiGCN-Base-AutoLOO",
    "EBGCN-AutoLOO",
    "RAGCL-AutoLOO",
    "BiGCN-Plus-Clean-NoGraph",
]
CORE_MODELS = [
    "TF-IDF-Ridge",
    "TF-IDF-Ridge-AutoLOO",
    "TF-IDF-LR",
    "MLP-BoW",
    "GCN-Single",
    "GraphSAGE-Single",
    "GAT-Single",
    "BiGCN-Base",
    "BiGCN-Base+",
    "EBGCN",
    "RAGCL",
    "BiGCN-Base-AutoLOO",
    "EBGCN-AutoLOO",
    "RAGCL-AutoLOO",
    "BiGCN-Plus-B12",
    "BiGCN-Plus-Clean-NoGraph",
    "BiGCN-Plus-Clean",
    "BiGCN-Plus-UserID",
]
ALL_MODELS = NLP_MODELS + LEVEL1_MODELS + LEVEL2_MODELS + LEVEL3_MODELS

INPUT_MATCHED_MODELS = {"BiGCN-Base-AutoLOO", "EBGCN-AutoLOO", "RAGCL-AutoLOO"}
BRANCH3_MODELS = {"BiGCN-Plus-Clean", "BiGCN-Plus-Clean-NoGraph", "BiGCN-Plus-UserID", "BiGCN-Plus-PLM"} | INPUT_MATCHED_MODELS

EXT_STRUCT_MODELS = {
    "BiGCN-Base+",
    "EBGCN",
    "RAGCL",
    "BiGCN-Base-AutoLOO",
    "EBGCN-AutoLOO",
    "RAGCL-AutoLOO",
    "BiGCN-Plus-B1Only",
    "BiGCN-Plus-B2Only",
    "BiGCN-Plus-B12",
    "BiGCN-Plus-Clean-NoGraph",
    "BiGCN-Plus-Clean",
    "BiGCN-Plus-UserID",
    "BiGCN-Plus-PLM",
}
DEFAULT_SNAPSHOT_MODELS = {
    "BiGCN-Base+",
    "BiGCN-Base-AutoLOO",
    "EBGCN-AutoLOO",
    "RAGCL-AutoLOO",
    "BiGCN-Plus-B1Only",
    "BiGCN-Plus-B2Only",
    "BiGCN-Plus-B12",
    "BiGCN-Plus-Clean-NoGraph",
    "BiGCN-Plus-Clean",
    "BiGCN-Plus-UserID",
    "BiGCN-Plus-PLM",
}
EARLY_EVAL_MODELS = {
    "TF-IDF-Ridge",
    "MLP-BoW",
    "GraphSAGE-Single",
    "BiGCN-Base",
    "EBGCN",
    "RAGCL",
    "BiGCN-Plus-Clean",
}
ARCH_VERSION = "v4_val_70_10_20_zero_leak"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def make_optimizer(model, lr, weight_decay):
    """Apply differential lr/5 on bottom-up convolutional branch as in Bian et al. (2020)."""
    if hasattr(model, "bu") and model.bu is not None:
        bu_trainable = [p for p in model.bu.parameters() if p.requires_grad]
        bu_ids = {id(p) for p in bu_trainable}
        base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bu_ids]
        if bu_trainable:
            return torch.optim.Adam(
                [{"params": base_params, "lr": lr}, {"params": bu_trainable, "lr": lr / 5.0}],
                weight_decay=weight_decay,
            )
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def save_confusion_matrix(cm, title, out_path):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(LABELS)),
        yticks=np.arange(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thực tế",
        title=title,
    )
    ax.xaxis.label.set_fontsize(11)
    ax.yaxis.label.set_fontsize(11)
    ax.title.set_fontsize(12)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm[i, j] / max(row_sums[i, 0], 1)
            pct_str = f"{pct:.1f}%".replace(".", ",")
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}\n({pct_str})", ha="center", va="center", color=color, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def save_training_curves(epoch_df, title, out_path):
    if epoch_df.empty:
        return
    from matplotlib.ticker import FuncFormatter

    fmt_vi2 = FuncFormatter(lambda x, pos: f"{x:.2f}".replace(".", ","))
    fmt_vi3 = FuncFormatter(lambda x, pos: f"{x:.3f}".replace(".", ","))
    acc_col = "val_acc" if "val_acc" in epoch_df.columns else "test_acc"
    f1_col = "val_f1" if "val_f1" in epoch_df.columns else "test_f1"
    has_val_loss = "val_loss" in epoch_df.columns and epoch_df["val_loss"].notna().any()
    agg_cols = ["train_loss", acc_col, f1_col] + (["val_loss"] if has_val_loss else [])
    agg = epoch_df.groupby("epoch")[agg_cols].agg(["mean", "std"]).reset_index()
    epochs = agg["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    loss_m = agg["train_loss"]["mean"].fillna(0.0)
    loss_s = agg["train_loss"]["std"].fillna(0.0)
    ax1.plot(epochs, loss_m, color="#1f77b4", lw=2.0, label="Train Loss")
    if (loss_s > 0).any():
        ax1.fill_between(epochs, (loss_m - loss_s).clip(lower=0.0), loss_m + loss_s, color="#1f77b4", alpha=0.16)
    if has_val_loss:
        vloss_m = agg["val_loss"]["mean"].fillna(0.0)
        ax1.plot(epochs, vloss_m, color="#d62728", lw=2.0, ls="--", label="Val Loss")
    ax1.set_title(f"{title} — Mất mát huấn luyện & Validation", fontsize=11.0)
    ax1.set_xlabel("Vòng lặp huấn luyện (Epoch)", fontsize=10.5)
    ax1.set_ylabel("Hàm mất mát (Loss)", fontsize=10.5)
    ax1.yaxis.set_major_formatter(fmt_vi2)
    ax1.legend(fontsize=9.5, loc="upper right")
    ax1.grid(True, ls="--", alpha=0.35)

    acc_m = agg[acc_col]["mean"].fillna(0.0)
    acc_s = agg[acc_col]["std"].fillna(0.0)
    f1_m = agg[f1_col]["mean"].fillna(0.0)
    split_lbl = "Validation" if acc_col == "val_acc" else "kiểm thử"
    ax2.plot(epochs, acc_m, label=f"Accuracy ({split_lbl})", color="#2ca02c", lw=2.0)
    if (acc_s > 0).any():
        ax2.fill_between(epochs, acc_m - acc_s, (acc_m + acc_s).clip(upper=1.0), color="#2ca02c", alpha=0.14)
    ax2.plot(epochs, f1_m, label=f"Macro-F1 ({split_lbl})", color="#ff7f0e", lw=2.0)
    ax2.set_title(f"{title} — Accuracy & Macro-F1 ({split_lbl})", fontsize=11.0)
    ax2.set_xlabel("Vòng lặp huấn luyện (Epoch)", fontsize=10.5)
    ax2.set_ylabel("Điểm số", fontsize=10.5)
    ax2.yaxis.set_major_formatter(fmt_vi3)
    ax2.legend(fontsize=9.5, loc="lower right")
    ax2.grid(True, ls="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _build_device_tree_map(trees, indices, n_struct, device):
    return {
        int(i): {
            "n": int(trees[i]["n"]),
            "edge_index": torch.tensor(trees[i]["edge_index"], dtype=torch.long, device=device),
            "struct": torch.tensor(trees[i]["struct"][:, :n_struct], dtype=torch.float32, device=device),
            "centrality": torch.tensor(trees[i]["centrality"], dtype=torch.float32, device=device),
        }
        for i in indices
    }


def _eval_batches_probs(model, batches):
    probs = []
    with torch.no_grad():
        for b in batches:
            probs.append(torch.exp(model(b)).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _eval_batches_probs_and_loss(model, batches):
    probs = []
    tot_loss = 0.0
    tot_n = 0
    with torch.no_grad():
        for b in batches:
            log_p = model(b)
            n_g = int(b.num_graphs)
            tot_loss += float(F.nll_loss(log_p, b.y, reduction="sum").item())
            tot_n += n_g
            probs.append(torch.exp(log_p).cpu().numpy())
    return np.concatenate(probs, axis=0), tot_loss / max(tot_n, 1)


def _clone_state_dict_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _nll_from_probs(y_true, probs):
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def train_gnn_fold(
    model_name,
    docs,
    trees,
    y,
    tr_idx,
    te_idx,
    args,
    device,
    seed,
    fold,
    plm_embs=None,
    trees_by_deadline=None,
    primary_mode="last",
    event_groups=None,
    explicit_val_idx=None,
):
    val_ratio = float(getattr(args, "val_ratio", 0.125))
    if explicit_val_idx is not None:
        tr_sub = np.asarray(tr_idx, dtype=np.int64)
        val_idx = np.asarray(explicit_val_idx, dtype=np.int64)
    else:
        tr_sub, val_idx = split_train_val_indices(
            y, tr_idx, val_ratio=val_ratio, seed=seed * 100 + fold, groups=event_groups
        )
    assert set(tr_sub.tolist()).isdisjoint(set(te_idx.tolist()))
    assert set(val_idx.tolist()).isdisjoint(set(te_idx.tolist()))
    if event_groups is not None:
        g_tr = set(np.asarray(event_groups)[tr_sub].tolist())
        g_te = set(np.asarray(event_groups)[te_idx].tolist())
        assert g_tr.isdisjoint(g_te), "Event group leak between Train-sub and Test!"
        if len(val_idx) > 0:
            g_val = set(np.asarray(event_groups)[val_idx].tolist())
            assert g_tr.isdisjoint(g_val) and g_val.isdisjoint(g_te), "Event group leak with Val!"
    use_val = len(val_idx) > 0

    n_struct = N_STRUCT_EXT if model_name in EXT_STRUCT_MODELS else N_STRUCT_BASE

    # Zero-leakage: all vocabularies and Branch-3 kernel are fit strictly on tr_sub (70%)
    if model_name == "BiGCN-Base+":
        text_mat = (
            build_sublinear_tfidf_features(docs, tr_sub, max_features=args.vocab_size).toarray().astype(np.float32)
            * np.float32(np.sqrt(12.0))
        )
    else:
        text_mat = fit_transform_bow_count(docs, tr_sub, max_features=args.vocab_size)
    vocab = text_mat.shape[1]

    trees_t = [
        {
            "n": int(t["n"]),
            "edge_index": torch.tensor(t["edge_index"], dtype=torch.long, device=device),
            "struct": torch.tensor(t["struct"][:, :n_struct], dtype=torch.float32, device=device),
            "centrality": torch.tensor(t["centrality"], dtype=torch.float32, device=device),
        }
        for t in trees
    ]
    text_t = torch.tensor(text_mat, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)

    b3_t = None
    if model_name in BRANCH3_MODELS:
        use_uid = model_name == "BiGCN-Plus-UserID"
        g_w = 0.0 if (use_uid or model_name == "BiGCN-Plus-Clean-NoGraph") else 0.25
        b3_np = compute_branch3_logits(
            docs,
            trees,
            y,
            tr_sub,
            te_idx,
            use_user_id=use_uid,
            u_weight=args.u_weight_full if use_uid else 0.0,
            g_weight=g_w,
            ridge_lam=args.ridge_lam,
            max_features=args.b3_max_features,
            auto_tune=not use_uid,
        )
        b3_t = torch.tensor(b3_np, dtype=torch.float32, device=device)

    plm_t = torch.tensor(plm_embs, dtype=torch.float32, device=device) if (model_name == "BiGCN-Plus-PLM" and plm_embs is not None) else None

    val_batches = []
    if use_val:
        for s in range(0, len(val_idx), args.batch_size):
            b_idx = val_idx[s : s + args.batch_size]
            val_batches.append(make_batch(b_idx, trees_t, text_t, y_t, device, n_struct=n_struct, branch3_t=b3_t, plm_t=plm_t))

    te_batches = []
    for s in range(0, len(te_idx), args.batch_size):
        b_idx = te_idx[s : s + args.batch_size]
        te_batches.append(make_batch(b_idx, trees_t, text_t, y_t, device, n_struct=n_struct, branch3_t=b3_t, plm_t=plm_t))

    eval_early = bool(getattr(args, "run_early", True) and trees_by_deadline is not None and model_name in EARLY_EVAL_MODELS)
    dt_te_batches = {}
    if eval_early and model_name != "MLP-BoW":
        for dt in EARLY_DEADLINES_MIN:
            if dt == -1:
                continue
            trees_dt = trees_by_deadline[dt]
            dt_tree_map = _build_device_tree_map(trees_dt, te_idx, n_struct, device)
            b3_dt_t = None
            if model_name in BRANCH3_MODELS:
                use_uid_dt = model_name == "BiGCN-Plus-UserID"
                g_w_dt = 0.0 if (use_uid_dt or model_name == "BiGCN-Plus-Clean-NoGraph") else 0.25
                b3_dt_np = compute_branch3_logits(
                    docs,
                    trees_dt,
                    y,
                    tr_sub,
                    te_idx,
                    use_user_id=False,
                    u_weight=0.0,
                    g_weight=g_w_dt,
                    ridge_lam=args.ridge_lam,
                    max_features=args.b3_max_features,
                    auto_tune=True,
                )
                b3_dt_t = torch.tensor(b3_dt_np, dtype=torch.float32, device=device)
            batches_dt = []
            for s in range(0, len(te_idx), args.batch_size):
                b_idx = te_idx[s : s + args.batch_size]
                batches_dt.append(
                    make_batch(b_idx, dt_tree_map, text_t, y_t, device, n_struct=n_struct, branch3_t=b3_dt_t, plm_t=plm_t)
                )
            dt_te_batches[dt] = batches_dt

    def _build_model_and_opt():
        set_seed(seed * 100 + fold)
        if model_name.startswith("BiGCN-Plus-"):
            mode_map = {
                "BiGCN-Plus-B1Only": "b1_only",
                "BiGCN-Plus-B2Only": "b2_only",
                "BiGCN-Plus-B12": "b12",
                "BiGCN-Plus-Clean-NoGraph": "clean",
                "BiGCN-Plus-Clean": "clean",
                "BiGCN-Plus-UserID": "userid",
                "BiGCN-Plus-PLM": "clean",
            }
            plm_dim = int(plm_t.size(1)) if plm_t is not None else 0
            mdl = BiGCNPlus(
                vocab=vocab,
                hid=args.hidden_dim,
                sage_hid=args.sage_dim,
                n_cls=4,
                td_drop=args.td_droprate,
                bu_drop=args.bu_droprate,
                mode=mode_map[model_name],
                plm_dim=plm_dim,
            ).to(device)
        else:
            m_args = types.SimpleNamespace(
                hidden_dim=args.hidden_dim,
                out_dim=args.hidden_dim,
                td_droprate=args.td_droprate,
                bu_droprate=args.bu_droprate,
            )
            mdl = build_baseline_model(model_name, vocab, m_args).to(device)
        opt = make_optimizer(mdl, args.lr, args.weight_decay)
        return mdl, opt

    y_val_np = y[val_idx] if use_val else None
    y_te_np = y[te_idx]
    k_cands = sorted({max(1, int(k)) for k in getattr(args, "snapshot_k_candidates", [1, 3, 5])})
    max_k = max(k_cands) if use_val else max(1, int(args.snapshot_k))
    patience = int(getattr(args, "patience", 20))

    def _train_single_config(aux_w1, aux_w2):
        mdl, opt = _build_model_and_opt()
        epoch_rows = []
        top_ckpts = []  # list of (val_loss, ep, state_dict_cpu, val_prob)
        legacy_snap_states = []
        best_val_loss = float("inf")
        best_ep = 0
        no_improve = 0
        stopped_ep = args.epochs
        t0 = time.time()

        for ep in range(1, args.epochs + 1):
            mdl.train()
            perm = np.random.permutation(tr_sub)
            tot_loss = 0.0
            n_steps = 0
            for s in range(0, len(perm), args.batch_size):
                b_idx = perm[s : s + args.batch_size]
                b = make_batch(b_idx, trees_t, text_t, y_t, device, n_struct=n_struct, branch3_t=b3_t, plm_t=plm_t)
                opt.zero_grad()
                if model_name.startswith("BiGCN-Plus-"):
                    out, l_b1, l_b2 = mdl(b, return_aux=True)
                    loss = F.nll_loss(out, b.y)
                    if mdl.mode not in {"b1_only", "b2_only"}:
                        loss = loss + aux_w1 * F.cross_entropy(l_b1, b.y) + aux_w2 * F.cross_entropy(l_b2, b.y)
                elif model_name in INPUT_MATCHED_MODELS:
                    out, l_gnn, extra_loss = mdl(b, return_aux=True)
                    loss = F.nll_loss(out, b.y) + aux_w1 * F.cross_entropy(l_gnn, b.y) + extra_loss
                elif model_name == "EBGCN":
                    out, reg_loss = mdl(b, return_reg=True)
                    loss = F.nll_loss(out, b.y) + reg_loss
                elif model_name == "RAGCL":
                    out, cl_loss = mdl(b, return_cl=True)
                    loss = F.nll_loss(out, b.y) + cl_loss
                else:
                    out = mdl(b)
                    loss = F.nll_loss(out, b.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                tot_loss += float(loss.item())
                n_steps += 1

            mdl.eval()
            tr_loss_ep = tot_loss / max(n_steps, 1)

            if use_val:
                # Zero test-set snooping: evaluate strictly on Validation inside training loop
                val_prob, val_loss = _eval_batches_probs_and_loss(mdl, val_batches)
                val_pred = val_prob.argmax(axis=1)
                val_m = compute_metrics(y_val_np, val_pred, val_prob)

                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_ep = ep
                    no_improve = 0
                else:
                    no_improve += 1

                if len(top_ckpts) < max_k or val_loss < top_ckpts[-1][0]:
                    top_ckpts.append((val_loss, ep, _clone_state_dict_cpu(mdl), val_prob))
                    top_ckpts.sort(key=lambda x: (x[0], x[1]))
                    if len(top_ckpts) > max_k:
                        top_ckpts.pop()

                if seed == args.seeds[0] or ep == args.epochs:
                    epoch_rows.append(
                        {
                            "seed": seed,
                            "fold": fold,
                            "epoch": ep,
                            "train_loss": tr_loss_ep,
                            "val_loss": val_loss,
                            "val_acc": val_m["Accuracy"],
                            "val_f1": val_m["Macro-F1"],
                        }
                    )

                if patience > 0 and no_improve >= patience and ep >= max_k:
                    stopped_ep = ep
                    break
            else:
                if ep > max(0, args.epochs - args.snapshot_k):
                    legacy_snap_states.append((ep, _clone_state_dict_cpu(mdl)))
                if seed == args.seeds[0] or ep == args.epochs:
                    te_prob_ep = _eval_batches_probs(mdl, te_batches)
                    ep_m = compute_metrics(y_te_np, te_prob_ep.argmax(axis=1), te_prob_ep)
                    epoch_rows.append(
                        {
                            "seed": seed,
                            "fold": fold,
                            "epoch": ep,
                            "train_loss": tr_loss_ep,
                            "test_acc": ep_m["Accuracy"],
                            "test_f1": ep_m["Macro-F1"],
                        }
                    )

        sec_per_ep = (time.time() - t0) / max(stopped_ep, 1)

        if use_val:
            # Select optimal snapshot K* on Validation NLL loss (tie-break: higher Val Accuracy)
            best_k = 1
            best_k_loss = float("inf")
            best_k_acc = -1.0
            for k_cand in k_cands:
                k_use = min(k_cand, len(top_ckpts))
                if k_use <= 0:
                    continue
                ens_val_p = np.mean([c[3] for c in top_ckpts[:k_use]], axis=0)
                k_loss = _nll_from_probs(y_val_np, ens_val_p)
                k_acc = float((ens_val_p.argmax(axis=1) == y_val_np).mean())
                if (k_loss < best_k_loss - 1e-6) or (abs(k_loss - best_k_loss) <= 1e-6 and k_acc > best_k_acc):
                    best_k_loss = k_loss
                    best_k_acc = k_acc
                    best_k = k_use
            return {
                "val_loss": float(best_k_loss),
                "val_acc": float(best_k_acc),
                "best_k": int(best_k),
                "best_ep": int(best_ep),
                "stopped_ep": int(stopped_ep),
                "best_single_state": top_ckpts[0][2],
                "snap_states": [c[2] for c in top_ckpts[:best_k]],
                "epoch_rows": epoch_rows,
                "sec_per_ep": float(sec_per_ep),
                "aux_w1": float(aux_w1),
                "aux_w2": float(aux_w2),
            }

        last_state = legacy_snap_states[-1][1] if legacy_snap_states else _clone_state_dict_cpu(mdl)
        snap_states = [s[1] for s in legacy_snap_states] if legacy_snap_states else [last_state]
        return {
            "val_loss": float("nan"),
            "val_acc": float("nan"),
            "best_k": len(snap_states),
            "best_ep": int(args.epochs),
            "stopped_ep": int(args.epochs),
            "best_single_state": last_state,
            "snap_states": snap_states,
            "epoch_rows": epoch_rows,
            "sec_per_ep": float(sec_per_ep),
            "aux_w1": float(aux_w1),
            "aux_w2": float(aux_w2),
        }

    # Optional Validation tuning of auxiliary loss coefficients (alpha_1, alpha_2)
    tune_aux = bool(
        use_val
        and getattr(args, "tune_aux_on_val", False)
        and model_name.startswith("BiGCN-Plus-")
        and model_name not in {"BiGCN-Plus-B1Only", "BiGCN-Plus-B2Only"}
    )
    if tune_aux:
        cand_pairs = getattr(args, "aux_loss_candidates", [[0.20, 0.15], [0.35, 0.25], [0.50, 0.35]])
        best_res = None
        for a1, a2 in cand_pairs:
            res_c = _train_single_config(float(a1), float(a2))
            if best_res is None or res_c["val_loss"] < best_res["val_loss"] - 1e-6:
                best_res = res_c
        chosen = best_res
    else:
        chosen = _train_single_config(float(getattr(args, "aux_w1", 0.35)), float(getattr(args, "aux_w2", 0.25)))

    # ONE-TIME SINGLE-SHOT EVALUATION ON TEST SET (strictly after all model/hyperparameter selection)
    eval_mdl, _ = _build_model_and_opt()
    eval_mdl.eval()

    eval_mdl.load_state_dict({k: v.to(device) for k, v in chosen["best_single_state"].items()})
    last_prob = _eval_batches_probs(eval_mdl, te_batches)

    snap_probs_te = []
    for st in chosen["snap_states"]:
        eval_mdl.load_state_dict({k: v.to(device) for k, v in st.items()})
        snap_probs_te.append(_eval_batches_probs(eval_mdl, te_batches))
    snap_prob = np.mean(snap_probs_te, axis=0) if snap_probs_te else last_prob

    early_probs = None
    if eval_early:
        early_probs = {}
        full_prob = snap_prob if primary_mode == "snapshot5" else last_prob
        if model_name == "MLP-BoW":
            for dt in EARLY_DEADLINES_MIN:
                early_probs[dt] = full_prob
        else:
            for dt in EARLY_DEADLINES_MIN:
                if dt == -1:
                    early_probs[dt] = full_prob
                elif primary_mode == "snapshot5":
                    dt_ps = []
                    for st in chosen["snap_states"]:
                        eval_mdl.load_state_dict({k: v.to(device) for k, v in st.items()})
                        dt_ps.append(_eval_batches_probs(eval_mdl, dt_te_batches[dt]))
                    early_probs[dt] = np.mean(dt_ps, axis=0)
                else:
                    eval_mdl.load_state_dict({k: v.to(device) for k, v in chosen["best_single_state"].items()})
                    early_probs[dt] = _eval_batches_probs(eval_mdl, dt_te_batches[dt])

    meta = {
        "val_ratio": val_ratio,
        "n_train_sub": int(len(tr_sub)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(te_idx)),
        "best_epoch": chosen["best_ep"],
        "stopped_epoch": chosen["stopped_ep"],
        "selected_k": chosen["best_k"],
        "selected_aux_w1": chosen["aux_w1"],
        "selected_aux_w2": chosen["aux_w2"],
        "val_loss": chosen["val_loss"],
        "val_acc": chosen["val_acc"],
    }
    return y_te_np, last_prob, snap_prob, chosen["sec_per_ep"], chosen["epoch_rows"], early_probs, meta


def run_one_model(dataset, model_name, ids, docs, trees, y, plm_embs, args, device, trees_by_deadline=None):
    out_dir = os.path.join(args.save_dir, f"{dataset}_{model_name}")
    os.makedirs(out_dir, exist_ok=True)
    is_nlp = model_name in NLP_MODELS
    primary_mode = "snapshot5" if (not is_nlp and model_name in DEFAULT_SNAPSHOT_MODELS) else "last"

    all_records = []
    epoch_logs = []
    early_rows = []
    cm_primary = np.zeros((4, 4), dtype=np.int64)
    sec_list = []

    n_total = len(y)
    oof_prob_sum = np.zeros((n_total, 4), dtype=np.float64)
    oof_counts = np.zeros(n_total, dtype=np.int64)
    record_early = bool(getattr(args, "run_early", True) and model_name in EARLY_EVAL_MODELS and (is_nlp or trees_by_deadline is not None))

    split_mode = getattr(args, "split_mode", "random")
    sim_thr = float(getattr(args, "event_sim_threshold", 0.35))
    n_event_groups = None
    val_ratio = float(getattr(args, "val_ratio", 0.125))

    if split_mode == "temporal":
        tr_sub_t, val_idx_t, te_idx_t = get_temporal_split(ids, y, val_ratio=val_ratio, test_ratio=0.20)

    for seed in args.seeds:
        event_groups = None
        if split_mode == "event_disjoint":
            splits, event_groups = get_event_disjoint_kfold_splits(
                y, docs, n_folds=args.n_folds, seed=seed, sim_threshold=sim_thr
            )
            n_event_groups = int(event_groups.max() + 1)
            fold_iter = args.folds
        elif split_mode == "temporal":
            splits = [(tr_sub_t, te_idx_t)]
            fold_iter = [0]
        else:
            splits = get_kfold_splits(y, n_folds=args.n_folds, seed=seed)
            fold_iter = args.folds

        for fold in fold_iter:
            tr_idx, te_idx = splits[fold]
            explicit_val = val_idx_t if split_mode == "temporal" else None
            t_start = time.time()

            if is_nlp:
                if split_mode == "temporal":
                    tr_sub = tr_idx
                else:
                    tr_sub, _ = split_train_val_indices(
                        y, tr_idx, val_ratio=val_ratio, seed=seed * 100 + fold, groups=event_groups
                    )
                if model_name == "TF-IDF-Ridge":
                    y_te, pred, prob = run_tfidf_ridge_fold(
                        docs, y, tr_sub, te_idx, max_features=args.b3_max_features, ridge_lam=args.ridge_lam
                    )
                elif model_name == "TF-IDF-Ridge-AutoLOO":
                    y_te, pred, prob = run_tfidf_ridge_autoloo_fold(
                        docs, y, tr_sub, te_idx, max_features=args.b3_max_features
                    )
                elif model_name == "TF-IDF-LR":
                    y_te, pred, prob = run_tfidf_linear_fold(
                        docs, y, tr_sub, te_idx, variant="lr", max_features=args.b3_max_features, seed=seed
                    )
                elif model_name == "TF-IDF-SVC":
                    y_te, pred, prob = run_tfidf_linear_fold(
                        docs, y, tr_sub, te_idx, variant="svc", max_features=args.b3_max_features, seed=seed
                    )
                elif model_name == "Text-PLM":
                    y_te, pred, prob = run_plm_fold(
                        docs,
                        y,
                        tr_sub,
                        te_idx,
                        model_name=args.plm_name,
                        epochs=args.plm_epochs,
                        batch_size=args.plm_batch_size,
                        lr=args.plm_lr,
                        max_length=args.plm_max_length,
                        seed=seed * 10 + fold,
                        device=device,
                    )
                else:
                    raise ValueError(model_name)

                sec_ep = time.time() - t_start
                sec_list.append(sec_ep)
                m = compute_metrics(y_te, pred, prob)
                all_records.append({"seed": seed, "fold": fold, "eval_mode": "last", "sec_per_ep": sec_ep, **m})
                cm_primary += confusion_matrix_np(y_te, pred)
                oof_prob_sum[te_idx] += prob
                oof_counts[te_idx] += 1
                if record_early:
                    for dt in EARLY_DEADLINES_MIN:
                        early_rows.append({"seed": seed, "fold": fold, "deadline_min": dt, **m})
                print(f"[{dataset}][{model_name}] seed={seed} fold={fold} Acc={m['Accuracy']:.4f} F1={m['Macro-F1']:.4f} ({sec_ep:.2f}s)")
            else:
                y_te, last_prob, snap_prob, sec_ep, ep_rows, early_probs, fold_meta = train_gnn_fold(
                    model_name,
                    docs,
                    trees,
                    y,
                    tr_idx,
                    te_idx,
                    args,
                    device,
                    seed,
                    fold,
                    plm_embs=plm_embs,
                    trees_by_deadline=trees_by_deadline if record_early else None,
                    primary_mode=primary_mode,
                    event_groups=event_groups,
                    explicit_val_idx=explicit_val,
                )
                sec_list.append(sec_ep)
                epoch_logs.extend(ep_rows)

                pred_last = last_prob.argmax(axis=1)
                m_last = compute_metrics(y_te, pred_last, last_prob)
                all_records.append({"seed": seed, "fold": fold, "eval_mode": "last", "sec_per_ep": sec_ep, **fold_meta, **m_last})

                pred_snap = snap_prob.argmax(axis=1)
                m_snap = compute_metrics(y_te, pred_snap, snap_prob)
                all_records.append({"seed": seed, "fold": fold, "eval_mode": "snapshot5", "sec_per_ep": sec_ep, **fold_meta, **m_snap})

                chosen_prob = snap_prob if primary_mode == "snapshot5" else last_prob
                chosen_pred = pred_snap if primary_mode == "snapshot5" else pred_last
                cm_primary += confusion_matrix_np(y_te, chosen_pred)
                oof_prob_sum[te_idx] += chosen_prob
                oof_counts[te_idx] += 1

                if record_early and early_probs is not None:
                    for dt in EARLY_DEADLINES_MIN:
                        dt_prob = early_probs[dt]
                        dt_pred = dt_prob.argmax(axis=1)
                        dt_m = compute_metrics(y_te, dt_pred, dt_prob)
                        early_rows.append({"seed": seed, "fold": fold, "deadline_min": dt, **dt_m})

                print(
                    f"[{dataset}][{model_name}] seed={seed} fold={fold} "
                    f"split=({fold_meta['n_train_sub']}/{fold_meta['n_val']}/{fold_meta['n_test']}) "
                    f"best_ep={fold_meta['best_epoch']}/{fold_meta['stopped_epoch']} K*={fold_meta['selected_k']} "
                    f"aux=({fold_meta['selected_aux_w1']:.2f},{fold_meta['selected_aux_w2']:.2f}) "
                    f"ValBest=({m_last['Accuracy']:.4f}/{m_last['Macro-F1']:.4f}) "
                    f"ValSnapK=({m_snap['Accuracy']:.4f}/{m_snap['Macro-F1']:.4f}) "
                    f"({sec_ep:.3f}s/ep)"
                )

    df_res = pd.DataFrame(all_records)
    df_res.to_csv(os.path.join(out_dir, "fold_seed_results.csv"), index=False)

    valid_idx = np.where(oof_counts > 0)[0]
    oof_rows = []
    for idx in valid_idx:
        mean_p = oof_prob_sum[idx] / float(oof_counts[idx])
        oof_rows.append(
            {
                "tid": ids[idx],
                "y_true": int(y[idx]),
                "y_pred": int(mean_p.argmax()),
                "p_NR": float(mean_p[0]),
                "p_FR": float(mean_p[1]),
                "p_TR": float(mean_p[2]),
                "p_UR": float(mean_p[3]),
                "n_nodes": int(trees[idx]["n_full"]),
                "max_depth": int(trees[idx]["max_depth"]),
            }
        )
    pd.DataFrame(oof_rows).to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)

    if early_rows:
        pd.DataFrame(early_rows).to_csv(os.path.join(out_dir, "early_detection.csv"), index=False)

    if epoch_logs:
        df_ep = pd.DataFrame(epoch_logs)
        df_ep.to_csv(os.path.join(out_dir, "epoch_logs.csv"), index=False)
        save_training_curves(df_ep, f"{dataset} — {model_name}", os.path.join(out_dir, "training_curves.png"))

    save_confusion_matrix(cm_primary, f"{dataset} — {model_name} ({primary_mode})", os.path.join(out_dir, "confusion_matrix.png"))

    prim_rows = [r for r in all_records if r["eval_mode"] == primary_mode]
    prim_summary = summarize_multiseed_records(prim_rows)
    alt_mode = "last" if primary_mode == "snapshot5" else "snapshot5"
    alt_rows = [r for r in all_records if r["eval_mode"] == alt_mode]
    alt_summary = summarize_multiseed_records(alt_rows) if alt_rows else None

    payload = {
        "dataset": dataset,
        "model": model_name,
        "arch_version": ARCH_VERSION,
        "primary_eval_mode": primary_mode,
        "has_oof": True,
        "has_early": bool(early_rows),
        "device": str(device),
        "seeds": list(args.seeds),
        "folds": list(args.folds),
        "epochs": 1 if is_nlp else args.epochs,
        "split_mode": split_mode,
        "event_sim_threshold": sim_thr if split_mode == "event_disjoint" else None,
        "n_event_groups": n_event_groups,
        "val_ratio": val_ratio,
        "patience": 0 if is_nlp else int(getattr(args, "patience", 20)),
        "snapshot_k_candidates": [1] if is_nlp else list(getattr(args, "snapshot_k_candidates", [1, 3, 5])),
        "snapshot_k": 1 if is_nlp else args.snapshot_k,
        "sec_per_epoch_mean": float(np.mean(sec_list)) if sec_list else 0.0,
        "confusion_matrix_sum": cm_primary.tolist(),
        "summary": prim_summary,
        "alt_eval_mode": alt_mode if alt_summary else None,
        "alt_summary": alt_summary,
        "per_run_records": all_records,
    }
    with open(os.path.join(out_dir, "results_multiseed.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        f"Dataset: {dataset} | Model: {model_name}",
        f"Device: {device} | Primary Eval: {primary_mode}",
        f"Seeds ({len(args.seeds)}): {args.seeds} | Folds ({len(args.folds)}): {args.folds} | Total Runs: {prim_summary['n_runs']}",
        f"Mean Time: {payload['sec_per_epoch_mean']:.4f} s/ep (or fold)",
        "-" * 64,
    ]
    for k in METRIC_KEYS:
        m_v = prim_summary["mean"][k]
        s_v = prim_summary["std_all_runs"][k]
        ss_v = prim_summary["std_across_seeds"][k]
        lines.append(f"{k:<18}: {m_v:.4f} +/- {s_v:.4f} (seed-std={ss_v:.4f})")
    with open(os.path.join(out_dir, "summary_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(
        f"==> DONE [{dataset}][{model_name}] ({primary_mode}, {prim_summary['n_runs']} runs): "
        f"Acc={prim_summary['mean']['Accuracy']:.4f}+/-{prim_summary['std_all_runs']['Accuracy']:.4f} | "
        f"F1={prim_summary['mean']['Macro-F1']:.4f}+/-{prim_summary['std_all_runs']['Macro-F1']:.4f}"
    )


def resolve_models(suite, explicit_models, skip_plm):
    if explicit_models:
        models = list(explicit_models)
    else:
        suite_map = {
            "nlp": NLP_MODELS,
            "level1": LEVEL1_MODELS,
            "level2": LEVEL2_MODELS,
            "level3": LEVEL3_MODELS,
            "fairness": FAIRNESS_MODELS,
            "core": CORE_MODELS,
            "all": ALL_MODELS,
        }
        models = list(suite_map[suite])
    if skip_plm:
        models = [m for m in models if m not in {"Text-PLM", "BiGCN-Plus-PLM"}]
    return models


def main():
    parser = argparse.ArgumentParser(description="CT255 Rumor Detection Multi-Seed Benchmark")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT_DIR, "configs", "default.yaml"))
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="ALL", choices=["Twitter15", "Twitter16", "ALL"])
    parser.add_argument(
        "--suite", type=str, default="core", choices=["nlp", "level1", "level2", "level3", "fairness", "core", "all"]
    )
    parser.add_argument("--models", nargs="+", default=None, choices=ALL_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--split_mode", type=str, default=None, choices=["random", "event_disjoint", "temporal"])
    parser.add_argument("--event_sim_threshold", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--sage_dim", type=int, default=None)
    parser.add_argument("--snapshot_k", type=int, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--snapshot_k_candidates", nargs="+", type=int, default=None)
    parser.add_argument("--aux_w1", type=float, default=None)
    parser.add_argument("--aux_w2", type=float, default=None)
    parser.add_argument("--tune_aux_on_val", action="store_true")
    parser.add_argument("--plm_name", type=str, default=None)
    parser.add_argument("--skip_plm", action="store_true")
    parser.add_argument("--run_early", action="store_true", help="Evaluate early-detection trajectory on key models (default enabled)")
    parser.add_argument("--disable_early", action="store_true", help="Disable early-detection evaluation")
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "results", "multi_seed"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    args.run_early = not args.disable_early

    cfg = load_yaml_config(args.config)
    exp = cfg.get("experiment", {})
    b3 = cfg.get("branch3", {})
    plm = cfg.get("plm", {})

    args.seeds = args.seeds or exp.get("seeds", [42, 43, 44, 45, 46])
    args.n_folds = exp.get("n_folds", 5)
    args.split_mode = args.split_mode or exp.get("split_mode", "random")
    args.event_sim_threshold = exp.get("event_sim_threshold", 0.35) if args.event_sim_threshold is None else args.event_sim_threshold
    args.epochs = args.epochs or exp.get("epochs", 100)
    args.batch_size = args.batch_size or exp.get("batch_size", 128)
    args.lr = args.lr or exp.get("lr", 0.0005)
    args.weight_decay = args.weight_decay or exp.get("weight_decay", 0.0001)
    args.hidden_dim = args.hidden_dim or exp.get("hidden_dim", 64)
    args.sage_dim = args.sage_dim or exp.get("sage_dim", 32)
    args.td_droprate = exp.get("td_droprate", 0.2)
    args.bu_droprate = exp.get("bu_droprate", 0.2)
    args.vocab_size = exp.get("vocab_size", 5000)
    args.snapshot_k = args.snapshot_k or exp.get("snapshot_k", 5)
    args.val_ratio = exp.get("val_ratio", 0.125) if args.val_ratio is None else args.val_ratio
    args.patience = exp.get("early_stopping_patience", 20) if args.patience is None else args.patience
    args.snapshot_k_candidates = args.snapshot_k_candidates or exp.get("snapshot_k_candidates", [1, 3, 5])
    args.aux_w1 = exp.get("aux_w1", 0.35) if args.aux_w1 is None else args.aux_w1
    args.aux_w2 = exp.get("aux_w2", 0.25) if args.aux_w2 is None else args.aux_w2
    args.aux_loss_candidates = exp.get("aux_loss_candidates", [[0.20, 0.15], [0.35, 0.25], [0.50, 0.35]])

    args.b3_max_features = b3.get("max_features", 40000)
    args.ridge_lam = b3.get("ridge_lam", 0.45)
    args.u_weight_full = b3.get("u_weight_full", 0.95)

    args.plm_name = args.plm_name or plm.get("model_name", "roberta-base")
    args.plm_epochs = plm.get("epochs", 6)
    args.plm_batch_size = plm.get("batch_size", 16)
    args.plm_lr = plm.get("lr", 2e-5)
    args.plm_max_length = plm.get("max_length", 128)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = find_data_root(args.data_root)
    datasets = ["Twitter15", "Twitter16"] if args.dataset == "ALL" else [args.dataset]
    models = resolve_models(args.suite, args.models, args.skip_plm)

    print(f"Data root  : {data_root}")
    print(f"Device     : {device}")
    print(f"Datasets   : {datasets}")
    print(f"Models     : {models}")
    print(f"Seeds      : {args.seeds} | Folds: {args.folds} | Epochs: {args.epochs} | Split: {args.split_mode}")
    print(f"Early Eval : {args.run_early}")

    for ds in datasets:
        ids, y, docs, trees = load_dataset(data_root, ds)
        print(f"\nLoaded {ds}: N={len(y)}, class_counts={np.bincount(y).tolist()}")

        trees_by_deadline = None
        if args.run_early and any(m in EARLY_EVAL_MODELS for m in models):
            print(f"Preparing temporally truncated trees for {ds} across {EARLY_DEADLINES_MIN}...")
            trees_by_deadline = {
                dt: ([truncate_tree_by_delay(t, dt) for t in trees] if dt >= 0 else trees)
                for dt in EARLY_DEADLINES_MIN
            }

        plm_embs = None
        if "BiGCN-Plus-PLM" in models:
            print(f"Extracting frozen PLM embeddings ({args.plm_name}) for {ds}...")
            plm_embs = extract_plm_embeddings(
                docs, model_name=args.plm_name, batch_size=64, max_length=args.plm_max_length, device=device
            )

        for model_name in models:
            run_one_model(ds, model_name, ids, docs, trees, y, plm_embs, args, device, trees_by_deadline=trees_by_deadline)


if __name__ == "__main__":
    main()
