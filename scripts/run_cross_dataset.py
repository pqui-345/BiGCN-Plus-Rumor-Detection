# -*- coding: utf-8 -*-
"""
Zero-Leakage Cross-Dataset Generalization Benchmark (Twitter15 <-> Twitter16).

Addresses Required Experiment #5:
  - Trains & fits all vocabularies, TF-IDF vectorizers, Auto-LOO kernels, and GNN
    early-stopping / snapshot selection strictly on the source dataset (87.5% train / 12.5% val).
  - Deduplicates target dataset events by removing any target tree whose tweet ID or
    normalized source text appears in the source dataset (preventing cross-corpus overlap leak).
  - Evaluates once on unseen target-domain events across independent seeds.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.run_benchmark import (
    ALL_MODELS,
    ARCH_VERSION,
    DEFAULT_SNAPSHOT_MODELS,
    NLP_MODELS,
    load_yaml_config,
    train_gnn_fold,
)
from src.baselines_nlp import run_tfidf_ridge_autoloo_fold, run_tfidf_ridge_fold
from src.data_loader import find_data_root, load_dataset, split_train_val_indices
from src.metrics import METRIC_KEYS, compute_metrics, paired_significance_test

DEFAULT_CROSS_MODELS = [
    "TF-IDF-Ridge",
    "TF-IDF-Ridge-AutoLOO",
    "BiGCN-Base",
    "EBGCN",
    "RAGCL",
    "BiGCN-Plus-B12",
    "BiGCN-Plus-Clean-NoGraph",
    "BiGCN-Plus-Clean",
]


def deduplicate_target(src_ids, src_docs, tgt_ids, tgt_docs, tgt_y, tgt_trees):
    """Remove target events whose ID or normalized source tweet text appears in source dataset."""
    src_id_set = set(src_ids)
    src_text_set = {d.strip().lower() for d in src_docs}

    keep_indices = [
        i
        for i in range(len(tgt_ids))
        if (tgt_ids[i] not in src_id_set) and (tgt_docs[i].strip().lower() not in src_text_set)
    ]

    ids_clean = [tgt_ids[i] for i in keep_indices]
    docs_clean = [tgt_docs[i] for i in keep_indices]
    y_clean = tgt_y[keep_indices]
    trees_clean = [tgt_trees[i] for i in keep_indices]
    n_removed = len(tgt_ids) - len(keep_indices)

    assert set(ids_clean).isdisjoint(src_id_set), "Cross-dataset ID leak detected after deduplication!"
    assert {d.strip().lower() for d in docs_clean}.isdisjoint(
        src_text_set
    ), "Cross-dataset source text leak detected after deduplication!"
    return ids_clean, docs_clean, y_clean, trees_clean, n_removed


def _load_cached_result(item_path, expected_seeds, expected_device, expected_n_unseen):
    if not os.path.isfile(item_path):
        return None
    try:
        with open(item_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if (
            obj.get("arch_version") == ARCH_VERSION
            and obj.get("seeds") == list(expected_seeds)
            and obj.get("n_target_unseen") == expected_n_unseen
            and (str(expected_device) == "cpu" or "cuda" in str(obj.get("device", "")))
        ):
            return obj
    except Exception:
        return None
    return None


def _summarize_seed_records(records):
    mean_d = {k: float(np.mean([r[k] for r in records])) for k in METRIC_KEYS}
    std_d = {k: float(np.std([r[k] for r in records])) for k in METRIC_KEYS}
    return {"n_seeds": len(records), "mean": mean_d, "std": std_d}


def run_direction(
    src_name,
    tgt_name,
    src_bundle,
    tgt_bundle,
    models,
    args,
    device,
):
    src_ids, src_y, src_docs, src_trees = src_bundle
    tgt_ids_raw, tgt_y_raw, tgt_docs_raw, tgt_trees_raw = tgt_bundle
    tgt_ids, tgt_docs, tgt_y, tgt_trees, n_removed = deduplicate_target(
        src_ids, src_docs, tgt_ids_raw, tgt_docs_raw, tgt_y_raw, tgt_trees_raw
    )

    direction = f"{src_name}->{tgt_name}"
    n_src = len(src_y)
    n_tgt_raw = len(tgt_y_raw)
    n_tgt = len(tgt_y)
    print(
        f"\n=== Cross-Dataset [{direction}] | Source={n_src} | "
        f"Target Raw={n_tgt_raw} | Overlap Removed={n_removed} | Unseen Target={n_tgt} ==="
    )

    docs_all = src_docs + tgt_docs
    trees_all = src_trees + tgt_trees
    y_all = np.concatenate([src_y, tgt_y], axis=0)
    src_all_idx = np.arange(n_src, dtype=np.int64)
    te_idx = np.arange(n_src, n_src + n_tgt, dtype=np.int64)

    dir_results = []
    for model_name in models:
        tag = f"{src_name}_to_{tgt_name}_{model_name}"
        item_path = os.path.join(args.save_dir, f"{tag}.json")
        if args.skip_existing:
            cached = _load_cached_result(item_path, args.seeds, device, n_tgt)
            if cached is not None:
                print(f"[SKIP] {tag}")
                dir_results.append(cached)
                continue

        is_nlp = model_name in NLP_MODELS
        primary_mode = "last" if is_nlp else ("snapshot5" if model_name in DEFAULT_SNAPSHOT_MODELS else "last")
        seed_records = []
        sec_list = []

        for seed in args.seeds:
            tr_sub, val_idx = split_train_val_indices(
                src_y, src_all_idx, val_ratio=args.val_ratio, seed=seed * 100
            )
            assert set(tr_sub.tolist()).isdisjoint(set(te_idx.tolist()))
            assert set(val_idx.tolist()).isdisjoint(set(te_idx.tolist()))
            t0 = time.time()

            if is_nlp:
                if model_name == "TF-IDF-Ridge":
                    y_te, pred, prob = run_tfidf_ridge_fold(
                        docs_all, y_all, tr_sub, te_idx, max_features=args.b3_max_features, ridge_lam=args.ridge_lam
                    )
                elif model_name == "TF-IDF-Ridge-AutoLOO":
                    y_te, pred, prob = run_tfidf_ridge_autoloo_fold(
                        docs_all, y_all, tr_sub, te_idx, max_features=args.b3_max_features
                    )
                else:
                    raise ValueError(f"Unsupported NLP model for cross-dataset: {model_name}")
                sec_ep = time.time() - t0
                meta = {"n_train_sub": len(tr_sub), "n_val": len(val_idx), "n_test": len(te_idx)}
            else:
                y_te, last_prob, snap_prob, sec_ep, _, _, meta = train_gnn_fold(
                    model_name,
                    docs_all,
                    trees_all,
                    y_all,
                    tr_sub,
                    te_idx,
                    args,
                    device,
                    seed=seed,
                    fold=0,
                    plm_embs=None,
                    trees_by_deadline=None,
                    primary_mode=primary_mode,
                    event_groups=None,
                    explicit_val_idx=val_idx,
                )
                prob = snap_prob if primary_mode == "snapshot5" else last_prob
                pred = prob.argmax(axis=1)

            sec_list.append(float(sec_ep))
            m = compute_metrics(y_te, pred, prob)
            seed_records.append({"seed": int(seed), "sec_per_ep": float(sec_ep), **meta, **m})
            print(
                f"[{direction}][{model_name}] seed={seed} split=({len(tr_sub)}/{len(val_idx)}/{len(te_idx)}) "
                f"Acc={m['Accuracy']:.4f} F1={m['Macro-F1']:.4f} ({sec_ep:.2f}s)"
            )

        summary = _summarize_seed_records(seed_records)
        obj = {
            "arch_version": ARCH_VERSION,
            "direction": direction,
            "source_dataset": src_name,
            "target_dataset": tgt_name,
            "model": model_name,
            "primary_eval_mode": primary_mode,
            "device": str(device),
            "seeds": [int(s) for s in args.seeds],
            "n_source": int(n_src),
            "n_target_total": int(n_tgt_raw),
            "n_overlap_removed": int(n_removed),
            "n_target_unseen": int(n_tgt),
            "sec_per_epoch_mean": float(np.mean(sec_list)),
            "summary": summary,
            "per_seed_records": seed_records,
        }
        with open(item_path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        dir_results.append(obj)
        print(
            f"==> DONE [{direction}][{model_name}]: Acc={summary['mean']['Accuracy']:.5f}±{summary['std']['Accuracy']:.5f} | "
            f"F1={summary['mean']['Macro-F1']:.5f}±{summary['std']['Macro-F1']:.5f}"
        )

    return dir_results


def export_summary(all_results, save_dir):
    with open(os.path.join(save_dir, "cross_dataset_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    by_dir = {}
    for obj in all_results:
        by_dir.setdefault(obj["direction"], {})[obj["model"]] = obj

    rows = []
    for obj in all_results:
        d_name = obj["direction"]
        m_name = obj["model"]
        s = obj["summary"]
        recs = {r["seed"]: r for r in obj["per_seed_records"]}

        p_vs_ridge = float("nan")
        p_vs_bigcn = float("nan")
        for ref_name, setter in [("TF-IDF-Ridge", "ridge"), ("BiGCN-Base", "bigcn")]:
            if ref_name in by_dir[d_name] and ref_name != m_name:
                ref_recs = {r["seed"]: r for r in by_dir[d_name][ref_name]["per_seed_records"]}
                ck = sorted(set(recs) & set(ref_recs))
                if len(ck) >= 2:
                    pval = paired_significance_test(
                        [recs[k]["Accuracy"] for k in ck],
                        [ref_recs[k]["Accuracy"] for k in ck],
                    )["t_pvalue"]
                    if setter == "ridge":
                        p_vs_ridge = pval
                    else:
                        p_vs_bigcn = pval

        rows.append(
            {
                "Direction": d_name,
                "Model": m_name,
                "Seeds": s["n_seeds"],
                "N_Source": obj["n_source"],
                "Overlap_Removed": obj["n_overlap_removed"],
                "N_Target_Unseen": obj["n_target_unseen"],
                "Acc_Mean": s["mean"]["Accuracy"],
                "Acc_Std": s["std"]["Accuracy"],
                "F1_Mean": s["mean"]["Macro-F1"],
                "F1_Std": s["std"]["Macro-F1"],
                "Kappa": s["mean"]["Cohen-Kappa"],
                "AUC_ROC": s["mean"]["AUC-ROC"],
                "Seed_t_p_vs_Ridge": p_vs_ridge,
                "Seed_t_p_vs_BiGCNBase": p_vs_bigcn,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(save_dir, "cross_dataset_summary.csv"), index=False)

    md_lines = [
        "# Cross-Dataset Generalization Benchmark (`Twitter15 <-> Twitter16`, Zero-Overlap Deduplicated)",
        "",
        "| Chiều đánh giá | Mô hình | Seeds | Nguồn | Trùng bị loại | Đích sạch | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | AUC-ROC | Seed-t p vs Ridge | Seed-t p vs BiGCN-Base |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        pr = f"{r['Seed_t_p_vs_Ridge']:.4g}" if pd.notna(r["Seed_t_p_vs_Ridge"]) else "—"
        pb = f"{r['Seed_t_p_vs_BiGCNBase']:.4g}" if pd.notna(r["Seed_t_p_vs_BiGCNBase"]) else "—"
        md_lines.append(
            f"| {r['Direction']} | `{r['Model']}` | {int(r['Seeds'])} | {int(r['N_Source'])} | "
            f"{int(r['Overlap_Removed'])} | {int(r['N_Target_Unseen'])} | "
            f"{r['Acc_Mean']:.5f} ± {r['Acc_Std']:.5f} | {r['F1_Mean']:.5f} ± {r['F1_Std']:.5f} | "
            f"{r['AUC_ROC']:.5f} | {pr} | {pb} |"
        )
    with open(os.path.join(save_dir, "cross_dataset_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="CT255 Zero-Leakage Cross-Dataset Evaluation")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT_DIR, "configs", "default.yaml"))
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=DEFAULT_CROSS_MODELS, choices=ALL_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--sage_dim", type=int, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--tune_aux_on_val", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "results", "cross_dataset_v4"))
    parser.add_argument("--skip_existing", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    exp = cfg.get("experiment", {})
    b3 = cfg.get("branch3", {})

    args.seeds = args.seeds or exp.get("seeds", [42, 43, 44, 45, 46])
    args.epochs = args.epochs or exp.get("epochs", 100)
    args.batch_size = args.batch_size or exp.get("batch_size", 128)
    args.lr = args.lr or exp.get("lr", 0.0005)
    args.weight_decay = args.weight_decay or exp.get("weight_decay", 0.0001)
    args.hidden_dim = args.hidden_dim or exp.get("hidden_dim", 64)
    args.sage_dim = args.sage_dim or exp.get("sage_dim", 32)
    args.td_droprate = exp.get("td_droprate", 0.2)
    args.bu_droprate = exp.get("bu_droprate", 0.2)
    args.vocab_size = exp.get("vocab_size", 5000)
    args.snapshot_k = exp.get("snapshot_k", 5)
    args.val_ratio = exp.get("val_ratio", 0.125) if args.val_ratio is None else args.val_ratio
    args.patience = exp.get("early_stopping_patience", 20) if args.patience is None else args.patience
    args.snapshot_k_candidates = exp.get("snapshot_k_candidates", [1, 3, 5])
    args.aux_w1 = exp.get("aux_w1", 0.35)
    args.aux_w2 = exp.get("aux_w2", 0.25)
    args.aux_loss_candidates = exp.get("aux_loss_candidates", [[0.20, 0.15], [0.35, 0.25], [0.50, 0.35]])

    args.b3_max_features = b3.get("max_features", 40000)
    args.ridge_lam = b3.get("ridge_lam", 0.45)
    args.u_weight_full = b3.get("u_weight_full", 0.95)
    args.run_early = False

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = find_data_root(args.data_root)

    t15_bundle = load_dataset(data_root, "Twitter15")
    t16_bundle = load_dataset(data_root, "Twitter16")

    all_results = []
    all_results.extend(run_direction("Twitter15", "Twitter16", t15_bundle, t16_bundle, args.models, args, device))
    all_results.extend(run_direction("Twitter16", "Twitter15", t16_bundle, t15_bundle, args.models, args, device))
    export_summary(all_results, args.save_dir)
    print(f"\nSaved cross-dataset summary to {args.save_dir}")


if __name__ == "__main__":
    main()
