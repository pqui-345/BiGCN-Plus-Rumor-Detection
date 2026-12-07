# -*- coding: utf-8 -*-
"""
Quantitative Counterfactual What-If & XAI Deletion Faithfulness Evaluation.

Addresses Review Point 2.3.3:
  1. Measures exact prediction & per-branch (B1/B2/B3) probability shifts across the 4
     controlled propagation scenarios (`root_only`, `flat_star`, `deep_viral`, `slow_sparse`)
     across all unseen test events of the clean demo bundle.
  2. Evaluates XAI keyword faithfulness (Comprehensiveness / Deletion Test): deletes top-k
     positive-contribution keywords phi_{c,j} (k in {1, 3, 5}) and compares confidence drop
     & flip rate against matched-count random keyword deletions (5 random trials per sample),
     with paired t-test & Wilcoxon significance testing.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.bigcn_plus import BiGCNPlus
from src.data_loader import (
    LABELS,
    N_STRUCT_EXT,
    TOKEN_PAT,
    build_tree_from_raw,
    find_data_root,
    load_dataset,
    make_batch,
    transform_bow_texts,
    transform_sublinear_tfidf_texts,
)
from src.metrics import paired_significance_test

SCENARIOS = [
    ("root_only", "Nút đơn độc lập (|V|=1, sâu=0, 0p)"),
    ("flat_star", "Sao phẳng 1 lớp (|V|=65, sâu=1, 46,3p)"),
    ("deep_viral", "Lan tỏa đa tầng sâu (|V|=120, sâu=5)"),
    ("slow_sparse", "Thưa chậm kéo dài (|V|=14, sâu=3, 780p)"),
]


def build_template_tree(mode):
    """Exact controlled synthetic propagation topologies matching demo/app.py."""
    if mode == "root_only":
        return build_tree_from_raw(1, [], np.array([0.0], dtype=np.float32))

    if mode == "flat_star":
        n = 65
        edges = [(0, i) for i in range(1, n)]
        delays = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            delays[i] = round(1.5 + i * 0.7, 2)
        return build_tree_from_raw(n, edges, delays)

    if mode == "deep_viral":
        edges = []
        delays = [0.0]
        cur_level = [0]
        next_id = 1
        branch_plan = [6, 3, 2, 2, 1]
        for lvl_idx, b_fac in enumerate(branch_plan):
            nxt_level = []
            for p in cur_level:
                p_delay = delays[p]
                for c_idx in range(b_fac):
                    if next_id >= 120:
                        break
                    edges.append((p, next_id))
                    delays.append(round(p_delay + 2.0 + (lvl_idx + 1) * 4.5 + c_idx * 1.8, 2))
                    nxt_level.append(next_id)
                    next_id += 1
            cur_level = nxt_level
        return build_tree_from_raw(len(delays), edges, np.array(delays, dtype=np.float32))

    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5), (2, 6), (2, 7), (3, 8),
        (4, 9), (4, 10), (6, 11), (8, 12), (9, 13),
    ]
    delays = np.array(
        [0.0, 28.0, 45.0, 92.0, 115.0, 140.0, 180.0, 210.0, 265.0, 340.0, 410.0, 520.0, 640.0, 780.0],
        dtype=np.float32,
    )
    return build_tree_from_raw(14, edges, delays)


def _restore_fp32_state(sd):
    return {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}


def _compute_b3_logits(docs, trees, b3a):
    Xt = transform_sublinear_tfidf_texts(docs, b3a["vocab"], b3a["idf"])
    raw = (Xt @ b3a["W_text"]).astype(np.float32)
    if b3a["has_graph_var"] and b3a["best_g_weight"] > 0.0:
        gs = np.stack([t["graph_stats"] for t in trees], axis=0).astype(np.float32)
        gs_z = (gs - b3a["gs_mu"]) / b3a["gs_sd"]
        norms = np.maximum(np.linalg.norm(gs_z, axis=1, keepdims=True), 1e-6)
        gs_n = gs_z / norms
        raw = raw + (gs_n @ b3a["W_graph"]).astype(np.float32)
    logits = ((raw - raw.mean(axis=1, keepdims=True)) / b3a["std_tr"]).astype(np.float32)
    return logits, Xt


def _tree_to_tensor_dict(t):
    return {
        "n": int(t["n"]),
        "edge_index": torch.tensor(t["edge_index"], dtype=torch.long),
        "struct": torch.tensor(t["struct"][:, :N_STRUCT_EXT], dtype=torch.float32),
        "centrality": torch.tensor(t["centrality"], dtype=torch.float32),
    }


def _explain_batch(model, docs, trees, bow_vocab, b3a, y_dummy=None):
    text_np = transform_bow_texts(docs, bow_vocab)
    b3_np, Xt = _compute_b3_logits(docs, trees, b3a)
    trees_t = [_tree_to_tensor_dict(t) for t in trees]
    text_t = torch.tensor(text_np, dtype=torch.float32)
    b3_t = torch.tensor(b3_np, dtype=torch.float32)
    y_arr = np.zeros(len(docs), dtype=np.int64) if y_dummy is None else np.asarray(y_dummy, dtype=np.int64)
    y_t = torch.tensor(y_arr, dtype=torch.long)

    device = torch.device("cpu")
    idx = np.arange(len(docs), dtype=np.int64)
    batch = make_batch(idx, trees_t, text_t, y_t, device, n_struct=N_STRUCT_EXT, branch3_t=b3_t)
    ex = model.forward_explain(batch)
    return {
        "probs": ex["probs"].cpu().numpy(),
        "probs_b1": ex["probs_b1"].cpu().numpy(),
        "probs_b2": ex["probs_b2"].cpu().numpy(),
        "probs_b3": ex["probs_b3"].cpu().numpy(),
        "Xt": Xt,
    }


def _top_positive_words_for_doc(text, Xt_row, b3a, cls_idx):
    """Rank unigram/bigram words present in the document by exact linear contribution phi_{c,j}."""
    vocab = b3a["vocab"]
    W_text = b3a["W_text"]
    doc_words = set(TOKEN_PAT.findall(text.lower()))
    scored = []
    for idx, val in zip(Xt_row.indices, Xt_row.data):
        tok = vocab[idx]
        if tok.startswith("c3_") or tok.startswith("c4_"):
            continue
        score = float(val * W_text[idx, cls_idx])
        if score <= 0.0:
            continue
        parts = tok.split()
        if all(w in doc_words for w in parts):
            scored.append((tok, score))
    scored.sort(key=lambda x: -x[1])
    return scored


def _delete_tokens_from_text(doc_tokens, words_to_remove):
    rem = set(words_to_remove)
    kept = [w for w in doc_tokens if w not in rem]
    return " ".join(kept) if kept else "<empty>"


def evaluate_dataset(ds, bundle_path, data_root, seed=42):
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    hp = bundle["hparams"]
    b3a = bundle["branch3_artifacts"]
    bow_vocab = bundle["bow_vocab"]
    te_idx = bundle["te_idx"]

    model = BiGCNPlus(
        vocab=int(hp["vocab_size"]),
        hid=int(hp["hidden_dim"]),
        sage_hid=int(hp["sage_dim"]),
        n_cls=4,
        td_drop=float(hp["td_droprate"]),
        bu_drop=float(hp["bu_droprate"]),
        mode="clean",
        plm_dim=0,
    )
    model.load_state_dict(_restore_fp32_state(bundle["models"]["BiGCN-Plus-Clean"]))
    model.eval()

    ids, y, docs, trees = load_dataset(data_root, ds)
    te_ids = [ids[i] for i in te_idx]
    te_docs = [docs[i] for i in te_idx]
    te_y = y[te_idx]
    te_trees = [trees[i] for i in te_idx]

    # 1. What-If across 4 controlled topologies over all unseen test texts
    scen_outputs = {}
    for mode, _ in SCENARIOS:
        tpl_tree = build_template_tree(mode)
        trees_rep = [tpl_tree] * len(te_docs)
        scen_outputs[mode] = _explain_batch(model, te_docs, trees_rep, bow_vocab, b3a, te_y)

    base_out = scen_outputs["root_only"]
    base_pred = base_out["probs"].argmax(axis=1)

    whatif_rows = []
    for mode, desc in SCENARIOS:
        cur = scen_outputs[mode]
        probs = cur["probs"]
        preds = probs.argmax(axis=1)
        tvd_total = 0.5 * np.abs(probs - base_out["probs"]).sum(axis=1)
        tvd_b1 = 0.5 * np.abs(cur["probs_b1"] - base_out["probs_b1"]).sum(axis=1)
        tvd_b2 = 0.5 * np.abs(cur["probs_b2"] - base_out["probs_b2"]).sum(axis=1)
        tvd_b3 = 0.5 * np.abs(cur["probs_b3"] - base_out["probs_b3"]).sum(axis=1)
        flip_rate = float(np.mean(preds != base_pred))
        mean_p = probs.mean(axis=0)
        tpl = build_template_tree(mode)

        whatif_rows.append(
            {
                "Dataset": ds,
                "Scenario": mode,
                "Description": desc,
                "N_Nodes": int(tpl["n_full"]),
                "Max_Depth": int(tpl["max_depth"]),
                "Max_Delay_Min": float(tpl["raw_delays"].max()),
                "N_Test_Texts": len(te_docs),
                "Mean_P_NR": float(mean_p[0]),
                "Mean_P_FR": float(mean_p[1]),
                "Mean_P_TR": float(mean_p[2]),
                "Mean_P_UR": float(mean_p[3]),
                "Mean_Confidence": float(probs.max(axis=1).mean()),
                "Mean_TVD_Total_vs_Root": float(tvd_total.mean()),
                "Mean_TVD_B1_vs_Root": float(tvd_b1.mean()),
                "Mean_TVD_B2_vs_Root": float(tvd_b2.mean()),
                "Mean_TVD_B3_vs_Root": float(tvd_b3.mean()),
                "Flip_Rate_vs_Root": flip_rate,
            }
        )

    # Extract 4 concrete real-event What-If case studies (1 correctly predicted event per class on actual tree)
    actual_out = _explain_batch(model, te_docs, te_trees, bow_vocab, b3a, te_y)
    actual_probs = actual_out["probs"]
    actual_preds = actual_probs.argmax(axis=1)

    case_rows = []
    for cls_i, cls_lbl in enumerate(LABELS):
        cands = [
            idx
            for idx in range(len(te_docs))
            if int(te_y[idx]) == cls_i and int(actual_preds[idx]) == cls_i
        ]
        if not cands:
            continue
        # Pick event with highest sensitivity across root_only vs deep_viral among high-confidence true cases
        cands.sort(
            key=lambda idx: -(
                0.5
                * np.abs(
                    scen_outputs["deep_viral"]["probs"][idx] - scen_outputs["root_only"]["probs"][idx]
                ).sum()
                + 0.25 * float(actual_probs[idx, cls_i])
            )
        )
        pick = cands[0]
        top_w = _top_positive_words_for_doc(te_docs[pick], actual_out["Xt"].getrow(pick), b3a, cls_i)[:5]
        top_w_str = ", ".join(f"{w} ({s:+.3f})" for w, s in top_w)
        for mode, _ in SCENARIOS:
            p_vec = scen_outputs[mode]["probs"][pick]
            p_cls = int(p_vec.argmax())
            case_rows.append(
                {
                    "Dataset": ds,
                    "True_Label": cls_lbl,
                    "Event_ID": te_ids[pick],
                    "Snippet": te_docs[pick][:95].replace("\n", " "),
                    "Top_Keywords_Phi": top_w_str,
                    "Scenario": mode,
                    "Pred_Label": LABELS[p_cls],
                    "P_True_Class": float(p_vec[cls_i]),
                    "P_NR": float(p_vec[0]),
                    "P_FR": float(p_vec[1]),
                    "P_TR": float(p_vec[2]),
                    "P_UR": float(p_vec[3]),
                    "P_B1_True": float(scen_outputs[mode]["probs_b1"][pick, cls_i]),
                    "P_B2_True": float(scen_outputs[mode]["probs_b2"][pick, cls_i]),
                    "P_B3_True": float(scen_outputs[mode]["probs_b3"][pick, cls_i]),
                }
            )

    # 2. XAI Deletion Faithfulness (Top-k phi_{c,j} vs matched-count Random-k)
    rng = np.random.RandomState(seed)
    faith_rows = []
    orig_pred = actual_preds
    orig_conf = actual_probs[np.arange(len(te_docs)), orig_pred]
    orig_b3_conf = actual_out["probs_b3"][np.arange(len(te_docs)), orig_pred]

    for k in (1, 3, 5):
        valid_indices = []
        top_texts = []
        top_counts = []
        for idx, text in enumerate(te_docs):
            doc_tokens = TOKEN_PAT.findall(text.lower())
            if len(doc_tokens) < 6:
                continue
            scored = _top_positive_words_for_doc(text, actual_out["Xt"].getrow(idx), b3a, int(orig_pred[idx]))
            del_words = []
            seen_u = set()
            for tok, _ in scored:
                for u in tok.split():
                    if u not in seen_u:
                        seen_u.add(u)
                        del_words.append(u)
                    if len(del_words) >= k:
                        break
                if len(del_words) >= k:
                    break
            if not del_words:
                continue
            valid_indices.append(idx)
            top_texts.append(_delete_tokens_from_text(doc_tokens, del_words))
            top_counts.append(len(del_words))

        if not valid_indices:
            continue

        valid_trees = [te_trees[idx] for idx in valid_indices]
        top_out = _explain_batch(model, top_texts, valid_trees, bow_vocab, b3a)
        v_pred = orig_pred[valid_indices]
        top_conf = top_out["probs"][np.arange(len(valid_indices)), v_pred]
        top_b3_conf = top_out["probs_b3"][np.arange(len(valid_indices)), v_pred]

        drop_top = orig_conf[valid_indices] - top_conf
        drop_top_b3 = orig_b3_conf[valid_indices] - top_b3_conf
        flip_top = (top_out["probs"].argmax(axis=1) != v_pred).astype(np.float64)

        # 5 matched-count random deletions per valid event
        rand_drops = np.zeros(len(valid_indices), dtype=np.float64)
        rand_drops_b3 = np.zeros(len(valid_indices), dtype=np.float64)
        rand_flips = np.zeros(len(valid_indices), dtype=np.float64)
        n_trials = 5
        for _ in range(n_trials):
            rand_texts = []
            for j, idx in enumerate(valid_indices):
                doc_tokens = TOKEN_PAT.findall(te_docs[idx].lower())
                uniq_toks = list(dict.fromkeys(doc_tokens))
                n_del = min(top_counts[j], len(uniq_toks))
                chosen = rng.choice(uniq_toks, size=n_del, replace=False)
                rand_texts.append(_delete_tokens_from_text(doc_tokens, chosen))
            r_out = _explain_batch(model, rand_texts, valid_trees, bow_vocab, b3a)
            r_conf = r_out["probs"][np.arange(len(valid_indices)), v_pred]
            r_b3_conf = r_out["probs_b3"][np.arange(len(valid_indices)), v_pred]
            rand_drops += (orig_conf[valid_indices] - r_conf) / n_trials
            rand_drops_b3 += (orig_b3_conf[valid_indices] - r_b3_conf) / n_trials
            rand_flips += (r_out["probs"].argmax(axis=1) != v_pred).astype(np.float64) / n_trials

        sig_total = paired_significance_test(drop_top, rand_drops)
        sig_b3 = paired_significance_test(drop_top_b3, rand_drops_b3)
        faith_rows.append(
            {
                "Dataset": ds,
                "Top_K": int(k),
                "N_Evaluated": len(valid_indices),
                "TopK_Drop_Total": float(drop_top.mean()),
                "RandomK_Drop_Total": float(rand_drops.mean()),
                "Ratio_Total": float(drop_top.mean() / max(rand_drops.mean(), 1e-6)),
                "TopK_Flip_Rate": float(flip_top.mean()),
                "RandomK_Flip_Rate": float(rand_flips.mean()),
                "Paired_t_p_Total": float(sig_total["t_pvalue"]),
                "Wilcoxon_p_Total": float(sig_total["wilcoxon_pvalue"]),
                "TopK_Drop_B3": float(drop_top_b3.mean()),
                "RandomK_Drop_B3": float(rand_drops_b3.mean()),
                "Ratio_B3": float(drop_top_b3.mean() / max(rand_drops_b3.mean(), 1e-6)),
                "Wilcoxon_p_B3": float(sig_b3["wilcoxon_pvalue"]),
            }
        )

    return whatif_rows, case_rows, faith_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate What-If propagation sensitivity and XAI keyword faithfulness")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--bundle_dir", type=str, default=os.path.join(ROOT_DIR, "results", "demo_models"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(ROOT_DIR, "results", "tables"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data_root = find_data_root(args.data_root)

    all_whatif, all_cases, all_faith = [], [], []
    for ds in ("Twitter15", "Twitter16"):
        bpath = os.path.join(args.bundle_dir, f"{ds}_demo_bundle.pt")
        if not os.path.isfile(bpath):
            print(f"[SKIP] Missing bundle: {bpath}")
            continue
        w_rows, c_rows, f_rows = evaluate_dataset(ds, bpath, data_root, seed=args.seed)
        all_whatif.extend(w_rows)
        all_cases.extend(c_rows)
        all_faith.extend(f_rows)

    df_w = pd.DataFrame(all_whatif)
    df_c = pd.DataFrame(all_cases)
    df_f = pd.DataFrame(all_faith)

    df_w.to_csv(os.path.join(args.out_dir, "whatif_sensitivity.csv"), index=False)
    df_c.to_csv(os.path.join(args.out_dir, "whatif_cases.csv"), index=False)
    df_f.to_csv(os.path.join(args.out_dir, "xai_faithfulness.csv"), index=False)

    md = [
        "# Đánh giá Định lượng Kịch bản What-If & Độ trung thực Giải thích XAI ($\\phi_{c,j}$)",
        "",
        "## Phần 1. Độ nhạy hình thái qua 4 kịch bản What-If (trên toàn bộ tập kiểm thử chưa từng thấy)",
        "",
        "| Dataset | Kịch bản | Đỉnh / Sâu / Trễ max | Mean P(NR/FR/TR/UR) | TVD Tổng (vs root) | TVD B1 | TVD B2 | TVD B3 | Tỷ lệ đổi nhãn |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_w.iterrows():
        p_str = f"{r['Mean_P_NR']:.3f} / {r['Mean_P_FR']:.3f} / {r['Mean_P_TR']:.3f} / {r['Mean_P_UR']:.3f}"
        md.append(
            f"| {r['Dataset']} | `{r['Scenario']}` | {int(r['N_Nodes'])} / {int(r['Max_Depth'])} / {r['Max_Delay_Min']:.1f}p | "
            f"{p_str} | {r['Mean_TVD_Total_vs_Root']:.4f} | {r['Mean_TVD_B1_vs_Root']:.4f} | "
            f"{r['Mean_TVD_B2_vs_Root']:.4f} | {r['Mean_TVD_B3_vs_Root']:.4f} | {100.0 * r['Flip_Rate_vs_Root']:.2f}% |"
        )

    md.extend(
        [
            "",
            "## Phần 2. Kiểm chứng độ trung thực từ khóa XAI $\\phi_{c,j}$ (Comprehensiveness / Deletion vs Random Control)",
            "",
            "| Dataset | Top-k | Số mẫu | $\\Delta P$ Top-k (Tổng) | $\\Delta P$ Ngẫu nhiên | Tỷ số | Tỷ lệ lật nhãn Top-k / Ngẫu nhiên | Wilcoxon p (Tổng) | $\\Delta P$ Top-k / Rand (Nhánh 3) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, r in df_f.iterrows():
        md.append(
            f"| {r['Dataset']} | k={int(r['Top_K'])} | {int(r['N_Evaluated'])} | "
            f"{r['TopK_Drop_Total']:+.4f} | {r['RandomK_Drop_Total']:+.4f} | {r['Ratio_Total']:.2f}x | "
            f"{100.0 * r['TopK_Flip_Rate']:.2f}% / {100.0 * r['RandomK_Flip_Rate']:.2f}% | "
            f"{r['Wilcoxon_p_Total']:.3e} | {r['TopK_Drop_B3']:+.4f} / {r['RandomK_Drop_B3']:+.4f} |"
        )

    md.extend(
        [
            "",
            "## Phần 3. Ví dụ thực tế minh họa dịch chuyển xác suất qua 4 kịch bản What-If",
            "",
            "| Dataset | Nhãn thật (ID) | Top từ khóa $\\phi_{c,j}$ | Kịch bản | Nhãn dự đoán | P(Lớp thật) | P(B1 / B2 / B3 lớp thật) |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for _, r in df_c.iterrows():
        md.append(
            f"| {r['Dataset']} | {r['True_Label']} (`{r['Event_ID']}`) | {r['Top_Keywords_Phi']} | "
            f"`{r['Scenario']}` | `{r['Pred_Label']}` | {r['P_True_Class']:.4f} | "
            f"{r['P_B1_True']:.3f} / {r['P_B2_True']:.3f} / {r['P_B3_True']:.3f} |"
        )

    md_path = os.path.join(args.out_dir, "whatif_xai_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"Saved What-If & XAI evaluation tables to {args.out_dir}")


if __name__ == "__main__":
    main()
