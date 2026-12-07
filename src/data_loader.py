# -*- coding: utf-8 -*-
"""
Data loading, propagation tree parsing, structural feature extraction,
and zero-leakage text feature builders for rumdetect2017 (Twitter15/Twitter16).
"""
import ast
import os
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy import sparse

LABELS = ["NR", "FR", "TR", "UR"]
LABEL_MAP = {"non-rumor": 0, "false": 1, "true": 2, "unverified": 3}
TOKEN_PAT = re.compile(r"(?u)[#@]?\b\w+\b")

# 8 node-level structural/temporal features computed strictly from tree topology & delays:
# [0] is_root, [1] log1p(delay)/10, [2] log1p(depth), [3] log1p(out_degree),
# [4] temporal_order/(n-1), [5] is_leaf, [6] log1p(subtree_size)/log1p(n),
# [7] log1p(max(delay - parent_delay, 0))/10
N_STRUCT_BASE = 5
N_STRUCT_EXT = 8
N_GRAPH_STATS = 10
EARLY_DEADLINES_MIN = [0, 10, 30, 60, 120, 240, 720, -1]


def find_data_root(explicit_root=None):
    """Locate rumdetect2017 dataset across Colab, Google Drive, and local paths."""
    if explicit_root and os.path.exists(explicit_root):
        return explicit_root

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    workspace_root = os.path.abspath(os.path.join(repo_root, ".."))
    candidates = [
        os.path.join(repo_root, "data", "rumdetect2017", "rumor_detection_acl2017"),
        os.path.join(repo_root, "data", "rumor_detection_acl2017"),
        os.path.join(workspace_root, "rumdetect2017", "rumor_detection_acl2017"),
        "/content/data_local/rumor_detection_acl2017",
        "/content/drive/MyDrive/NghiepVuTM/dataset/rumdetect2017/rumor_detection_acl2017",
        "/content/drive/MyDrive/NghiepVuTM/dataset/rumor_detection_acl2017",
        r"G:\My Drive\NghiepVuTM\dataset\rumdetect2017\rumor_detection_acl2017",
    ]
    for path in candidates:
        if os.path.exists(os.path.join(path, "twitter15")):
            return path
    raise FileNotFoundError(
        "Khong tim thay thu muc du lieu rumdetect2017. "
        "Vui long truyen --data_root hoac dat du lieu theo data/README.md."
    )


def _compute_pagerank_centrality(edges, n_nodes, damping=0.85, iters=12):
    """Fast power-iteration node centrality on undirected + root-anchored tree."""
    if n_nodes <= 1 or not edges:
        return np.ones(n_nodes, dtype=np.float32) / max(n_nodes, 1)
    adj = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    pr = np.full(n_nodes, 1.0 / n_nodes, dtype=np.float64)
    base = (1.0 - damping) / n_nodes
    for _ in range(iters):
        new_pr = np.full(n_nodes, base, dtype=np.float64)
        for u in range(n_nodes):
            deg = len(adj[u])
            if deg > 0:
                share = damping * pr[u] / deg
                for v in adj[u]:
                    new_pr[v] += share
            else:
                new_pr += damping * pr[u] / n_nodes
        pr = new_pr
    return (pr / max(pr.max(), 1e-8)).astype(np.float32)


def build_tree_from_raw(n_full, edges, delays, u_cnt=None, max_tree_nodes=0):
    """Compute topology edge_index, 8-dim node features, centrality, and 10-dim graph_stats."""
    edges = sorted({(int(a), int(b)) for a, b in edges if int(a) != int(b)})
    delays = np.maximum(np.asarray(delays, dtype=np.float32), 0.0)
    e_full = len(edges)

    ei_full = np.array(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    children = np.bincount(ei_full[0], minlength=n_full) if ei_full.shape[1] else np.zeros(n_full, dtype=np.int64)

    depth = np.full(n_full, -1, dtype=np.int64)
    depth[0] = 0
    parent_delay = np.zeros(n_full, dtype=np.float32)
    adj = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
    bfs_order = [0]
    for u in bfs_order:
        for v in adj[u]:
            if depth[v] < 0:
                depth[v] = depth[u] + 1
                parent_delay[v] = delays[u]
                bfs_order.append(v)
    depth[depth < 0] = 1

    subtree = np.ones(n_full, dtype=np.float32)
    for u in reversed(bfs_order):
        for v in adj[u]:
            subtree[u] += subtree[v]

    order = np.argsort(np.argsort(delays, kind="stable"), kind="stable")
    struct = np.zeros((n_full, N_STRUCT_EXT), dtype=np.float32)
    struct[0, 0] = 1.0
    struct[:, 1] = np.log1p(delays) / 10.0
    struct[:, 2] = np.log1p(depth)
    struct[:, 3] = np.log1p(children)
    struct[:, 4] = order / max(n_full - 1, 1)
    struct[:, 5] = (children == 0).astype(np.float32)
    struct[:, 6] = np.log1p(subtree) / max(np.log1p(n_full), 1.0)
    struct[:, 7] = np.log1p(np.maximum(delays - parent_delay, 0.0)) / 10.0

    # Purely topological & temporal graph-level summary (no User IDs).
    # Explicit edge-case imputation when |V| == 1 (root-only tree, zero replies):
    #   - Denominators with (|V| - 1) use max(|V| - 1, 1) -> g_5 = 0.0, g_6 = 0.0.
    #   - Non-root delay statistics (g_7: mean log-delay, g_8: 90th-percentile log-delay,
    #     g_9: fraction of replies within 60 min) are explicitly imputed as 0.0,
    #     preventing both NaN and the false g_9 = 1.0 artifact from dummy [0.0] delays.
    if n_full > 1:
        non_root_delays = delays[1:]
        g7_mean_log_delay = float(np.log1p(non_root_delays).mean()) / 10.0
        g8_p90_log_delay = float(np.log1p(np.percentile(non_root_delays, 90))) / 10.0
        g9_burst60_ratio = float((non_root_delays <= 60.0).sum()) / float(len(non_root_delays))
    else:
        g7_mean_log_delay = 0.0
        g8_p90_log_delay = 0.0
        g9_burst60_ratio = 0.0

    graph_stats = np.array(
        [
            np.log1p(n_full) / 8.0,
            np.log1p(e_full) / 8.0,
            float(depth.max()) / 10.0,
            float(depth.mean()) / 5.0,
            float((children == 0).sum()) / max(n_full, 1),
            float((depth == 1).sum()) / max(n_full - 1, 1),
            float(children[0]) / max(n_full - 1, 1),
            g7_mean_log_delay,
            g8_p90_log_delay,
            g9_burst60_ratio,
        ],
        dtype=np.float32,
    )
    centrality = _compute_pagerank_centrality(edges, n_full)

    if max_tree_nodes > 0 and n_full > max_tree_nodes:
        keep = bfs_order[:max_tree_nodes]
        if 0 not in keep:
            keep[0] = 0
        keep = sorted(keep)
        k_map = {old: idx for idx, old in enumerate(keep)}
        sub_edges = [(k_map[a], k_map[b]) for a, b in edges if a in k_map and b in k_map]
        ei = np.array(sub_edges, dtype=np.int64).T if sub_edges else np.zeros((2, 0), dtype=np.int64)
        struct = struct[keep]
        centrality = centrality[keep]
        n_use = len(keep)
    else:
        ei = ei_full
        n_use = n_full

    return {
        "edge_index": ei,
        "struct": struct,
        "centrality": centrality,
        "graph_stats": graph_stats,
        "n": n_use,
        "n_full": n_full,
        "e_full": e_full,
        "max_depth": int(depth.max()) if len(depth) > 0 else 0,
        "u_cnt": u_cnt if u_cnt is not None else Counter(),
        "raw_edges": edges,
        "raw_delays": delays,
        "max_tree_nodes": max_tree_nodes,
    }


def truncate_tree_by_delay(tree, max_delay_minutes):
    """Return causally truncated subtree reachable from root within max_delay_minutes.

    All node features (s_v+) and 10 graph-level statistics (g_G) are recomputed strictly
    from the observed prefix G'_{Delta t} using |V_{Delta t}| (never the future full-tree
    |V_full|), with explicit 0.0 edge-case imputation on (g_5..g_9) when |V_{Delta t}| == 1.
    """
    if max_delay_minutes is None or max_delay_minutes < 0:
        return tree
    raw_edges = tree["raw_edges"]
    raw_delays = tree["raw_delays"]
    cutoff = float(max_delay_minutes)

    adj = defaultdict(list)
    for a, b in raw_edges:
        adj[a].append(b)

    keep_old = {0}
    queue = [0]
    for u in queue:
        for v in adj[u]:
            if v not in keep_old and float(raw_delays[v]) <= cutoff:
                keep_old.add(v)
                queue.append(v)

    keep_list = [0] + sorted(idx for idx in keep_old if idx != 0)
    old_to_new = {old: new for new, old in enumerate(keep_list)}
    sub_edges = sorted(
        {(old_to_new[a], old_to_new[b]) for a, b in raw_edges if a in old_to_new and b in old_to_new and a != b}
    )
    sub_delays = np.array([raw_delays[old] for old in keep_list], dtype=np.float32)
    if len(sub_delays) > 0:
        sub_delays[0] = 0.0

    return build_tree_from_raw(
        n_full=len(keep_list),
        edges=sub_edges,
        delays=sub_delays,
        u_cnt=Counter(),
        max_tree_nodes=tree.get("max_tree_nodes", 0),
    )


def parse_tree(path, tid, max_tree_nodes=0):
    """Parse one propagation tree file into topology edges, 8-dim node features, and graph stats."""
    node_id, delays = {}, []
    edges = set()
    root = None
    u_cnt = Counter()

    def nid(u, t, d_str):
        key = (u, t, d_str)
        if key not in node_id:
            node_id[key] = len(node_id)
            try:
                delays.append(max(float(d_str), 0.0))
            except ValueError:
                delays.append(0.0)
        return node_id[key]

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "->" not in line:
                continue
            q = line.split("'")
            if len(q) >= 12:
                p0, p1, p2 = q[1], q[3], q[5]
                c0, c1, c2 = q[7], q[9], q[11]
            else:
                p_str, c_str = line.split("->")
                p, c = ast.literal_eval(p_str), ast.literal_eval(c_str)
                p0, p1, p2 = str(p[0]), str(p[1]), str(p[2])
                c0, c1, c2 = str(c[0]), str(c[1]), str(c[2])
            if p0 == "ROOT":
                root = nid(c0, c1, c2)
                u_cnt["ROOT_U_" + c0] += 3
                continue
            u_cnt["U_" + c0] += 1
            u_cnt["P_" + p0] += 1
            a, b = nid(p0, p1, p2), nid(c0, c1, c2)
            if a != b:
                edges.add((a, b))

    if root is None:
        cands = [v for k, v in node_id.items() if k[1] == tid]
        root = cands[0] if cands else 0
    if not node_id:
        node_id[("x", tid, "0.0")] = 0
        delays.append(0.0)
        root = 0

    n_full = len(node_id)
    perm = list(range(n_full))
    perm[0], perm[root] = perm[root], perm[0]
    inv = {old: new for new, old in enumerate(perm)}
    edges = sorted({(inv[a], inv[b]) for a, b in edges})
    delays = np.array([delays[old] for old in perm], dtype=np.float32)

    return build_tree_from_raw(
        n_full=n_full,
        edges=edges,
        delays=delays,
        u_cnt=u_cnt,
        max_tree_nodes=max_tree_nodes,
    )


def load_dataset(data_root, dataset, max_tree_nodes=0):
    """Load sorted event IDs, integer labels, source tweet texts, and parsed trees."""
    ddir = os.path.join(data_root, dataset.lower())
    labels = {}
    with open(os.path.join(ddir, "label.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lab, tid = line.split(":")
            labels[tid] = LABEL_MAP[lab]

    texts = {}
    with open(os.path.join(ddir, "source_tweets.txt"), encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                texts[parts[0]] = parts[1]

    ids, ys, docs, trees = [], [], [], []
    for tid in sorted(labels.keys()):
        path = os.path.join(ddir, "tree", tid + ".txt")
        if not os.path.exists(path) or tid not in texts:
            continue
        trees.append(parse_tree(path, tid, max_tree_nodes=max_tree_nodes))
        ids.append(tid)
        ys.append(labels[tid])
        docs.append(texts[tid])
    return ids, np.array(ys, dtype=np.int64), docs, trees


def get_kfold_splits(y, n_folds=5, seed=42):
    """Stratified K-Fold splits using sklearn when available, deterministic fallback otherwise."""
    try:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [(np.asarray(tr), np.asarray(te)) for tr, te in skf.split(np.zeros(len(y)), y)]
    except ImportError:
        rng = np.random.RandomState(seed)
        fold_bins = [[] for _ in range(n_folds)]
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0].copy()
            rng.shuffle(cls_idx)
            for i, idx in enumerate(cls_idx):
                fold_bins[i % n_folds].append(int(idx))
        all_idx = np.arange(len(y))
        splits = []
        for k in range(n_folds):
            te = np.array(sorted(fold_bins[k]), dtype=np.int64)
            tr_mask = np.ones(len(y), dtype=bool)
            tr_mask[te] = False
            tr = all_idx[tr_mask]
            splits.append((tr, te))
        return splits


def split_train_val_indices(y, tr_idx, val_ratio=0.125, seed=42, groups=None):
    """
    Split outer training indices `tr_idx` (80% of full dataset) into strict disjoint
    `tr_sub` (70% of full dataset when val_ratio=0.125) and `val_idx` (10% of full dataset).
    When `groups` is provided, entire event groups stay together in either `tr_sub` or `val_idx`.
    """
    tr_arr = np.asarray(tr_idx, dtype=np.int64)
    if val_ratio is None or val_ratio <= 0.0:
        return tr_arr, np.array([], dtype=np.int64)

    y_tr = y[tr_arr]
    if groups is not None:
        rng = np.random.RandomState(seed)
        g_tr = np.asarray(groups, dtype=np.int64)[tr_arr]
        n_cls = int(max(y.max(), 3) + 1)
        g_members = defaultdict(list)
        for pos, g_id in enumerate(g_tr):
            g_members[int(g_id)].append(pos)

        # Sort groups largest-first with seeded random tie-break for balanced group assignment
        g_items = []
        for g_id, pos_list in g_members.items():
            cnt = np.bincount(y_tr[pos_list], minlength=n_cls).astype(np.float64)
            g_items.append((len(pos_list), float(rng.random()), g_id, pos_list, cnt))
        g_items.sort(key=lambda x: (-x[0], x[1]))

        val_target = np.bincount(y_tr, minlength=n_cls).astype(np.float64) * float(val_ratio)
        val_counts = np.zeros(n_cls, dtype=np.float64)
        val_pos, sub_pos = [], []
        n_groups_left = len(g_items)
        for _, _, _, pos_list, cnt in g_items:
            n_groups_left -= 1
            if not sub_pos and n_groups_left == 0:
                sub_pos.extend(pos_list)
                continue
            err_keep = float(np.sum((val_counts - val_target) ** 2))
            err_add = float(np.sum((val_counts + cnt - val_target) ** 2))
            if err_add < err_keep or (not val_pos and len(pos_list) < len(tr_arr)):
                val_pos.extend(pos_list)
                val_counts += cnt
            else:
                sub_pos.extend(pos_list)

        tr_sub = tr_arr[sorted(sub_pos)]
        val_idx = tr_arr[sorted(val_pos)]
        assert set(tr_sub.tolist()).isdisjoint(set(val_idx.tolist())), "Train-sub and Val indices overlap!"
        assert set(np.asarray(groups)[tr_sub].tolist()).isdisjoint(set(np.asarray(groups)[val_idx].tolist())), (
            "Event groups leak between Train-sub and Val!"
        )
        return tr_sub, val_idx

    try:
        from sklearn.model_selection import StratifiedShuffleSplit

        sss = StratifiedShuffleSplit(n_splits=1, test_size=float(val_ratio), random_state=seed)
        sub_pos, val_pos = next(sss.split(np.zeros(len(tr_arr)), y_tr))
        tr_sub = tr_arr[sub_pos]
        val_idx = tr_arr[val_pos]
    except (ImportError, ValueError):
        rng = np.random.RandomState(seed)
        sub_list, val_list = [], []
        for cls in np.unique(y_tr):
            cls_pos = np.where(y_tr == cls)[0].copy()
            rng.shuffle(cls_pos)
            n_val = max(1, int(round(len(cls_pos) * float(val_ratio))))
            if n_val >= len(cls_pos) and len(cls_pos) > 1:
                n_val = len(cls_pos) - 1
            val_list.extend(tr_arr[cls_pos[:n_val]].tolist())
            sub_list.extend(tr_arr[cls_pos[n_val:]].tolist())
        tr_sub = np.array(sorted(sub_list), dtype=np.int64)
        val_idx = np.array(sorted(val_list), dtype=np.int64)

    assert set(tr_sub.tolist()).isdisjoint(set(val_idx.tolist())), "Train-sub and Val indices overlap!"
    return tr_sub, val_idx


_EVENT_STOPWORDS = frozenset(
    {
        "the", "a", "an", "to", "of", "in", "for", "on", "at", "is", "are", "was", "were",
        "be", "and", "or", "by", "with", "from", "that", "this", "it", "as", "rt", "http",
        "https", "t", "co", "url", "amp", "s", "i", "you", "he", "she", "they", "we", "not",
        "no", "has", "have", "had", "will", "would", "can", "about", "after", "out", "up",
        "over", "new", "just", "now", "more", "all", "my", "your", "his", "her", "their",
        "our", "been", "into", "who", "what", "when", "where", "why", "how", "but", "if",
        "so", "do", "did", "does", "via",
    }
)
_EVENT_WORD_PAT = re.compile(r"(?u)[#@]?\b[a-z0-9_]{3,}\b")


def cluster_events_by_text(docs, sim_threshold=0.35):
    """
    Group source tweets discussing the same real-world event/topic via cosine similarity
    over content-word TF-IDF connected components (pure NumPy/SciPy, zero external deps).
    """
    from scipy.sparse.csgraph import connected_components

    n = len(docs)
    toks, df = [], Counter()
    for d in docs:
        words = [t for t in _EVENT_WORD_PAT.findall(d.lower()) if t not in _EVENT_STOPWORDS]
        c = Counter(words)
        toks.append(c)
        for w in c:
            df[w] += 1

    max_df = max(2, int(0.25 * n))
    vocab = [w for w, c in df.items() if 2 <= c <= max_df]
    if not vocab:
        return np.arange(n, dtype=np.int64)

    v2i = {w: idx for idx, w in enumerate(vocab)}
    idf = np.array([np.log((1.0 + n) / (1.0 + df[w])) + 1.0 for w in vocab], dtype=np.float32)
    rows, cols, vals = [], [], []
    for i, c in enumerate(toks):
        for w, cnt in c.items():
            j = v2i.get(w)
            if j is not None:
                rows.append(i)
                cols.append(j)
                vals.append((1.0 + np.log(cnt)) * idf[j])

    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab)), dtype=np.float32)
    norms = np.sqrt(np.array(X.power(2).sum(axis=1)).ravel())
    X = sparse.diags(1.0 / np.maximum(norms, 1e-8)) @ X
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0.0)
    adj = sparse.csr_matrix(sim >= float(sim_threshold))
    _, comp_labels = connected_components(adj, directed=False)
    return np.asarray(comp_labels, dtype=np.int64)


def get_event_disjoint_kfold_splits(y, docs, n_folds=5, seed=42, sim_threshold=0.35):
    """
    Stratified Group K-Fold over text-clustered event groups so tweets from the same
    topic/event never appear in both Train and Test folds.
    """
    groups = cluster_events_by_text(docs, sim_threshold=sim_threshold)
    n_cls = int(max(y.max(), 3) + 1)
    rng = np.random.RandomState(seed)

    g_members = defaultdict(list)
    for idx, g_id in enumerate(groups):
        g_members[int(g_id)].append(idx)

    g_items = []
    for g_id, idx_list in g_members.items():
        cnt = np.bincount(y[idx_list], minlength=n_cls).astype(np.float64)
        g_items.append((len(idx_list), float(rng.random()), g_id, idx_list, cnt))
    g_items.sort(key=lambda x: (-x[0], x[1]))

    target_per_fold = np.bincount(y, minlength=n_cls).astype(np.float64) / float(n_folds)
    target_total = len(y) / float(n_folds)
    fold_counts = np.zeros((n_folds, n_cls), dtype=np.float64)
    fold_totals = np.zeros(n_folds, dtype=np.float64)
    fold_bins = [[] for _ in range(n_folds)]

    for sz, _, _, idx_list, cnt in g_items:
        best_k = 0
        best_score = float("inf")
        for k in range(n_folds):
            # Minimize CHANGE in total squared class-count imbalance (delta, not absolute level)
            before = np.sum((fold_counts[k] - target_per_fold) ** 2)
            after = np.sum((fold_counts[k] + cnt - target_per_fold) ** 2)
            delta = float(after - before)
            size_pen = 0.05 * float(fold_totals[k] / max(target_total, 1.0))
            score = delta + size_pen
            if score < best_score:
                best_score = score
                best_k = k
        fold_bins[best_k].extend(idx_list)
        fold_counts[best_k] += cnt
        fold_totals[best_k] += sz

    all_idx = np.arange(len(y), dtype=np.int64)
    splits = []
    for k in range(n_folds):
        te = np.array(sorted(fold_bins[k]), dtype=np.int64)
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[te] = False
        tr = all_idx[tr_mask]
        assert set(groups[tr].tolist()).isdisjoint(set(groups[te].tolist())), f"Event leak in fold {k}!"
        assert set(tr.tolist()).isdisjoint(set(te.tolist()))
        splits.append((tr, te))
    return splits, groups


def get_temporal_split(ids, y, val_ratio=0.125, test_ratio=0.20):
    """
    Per-class chronological Train/Val/Test split ordered by Twitter Snowflake tweet ID
    (earliest tweets in Train, middle in Val, most recent 20% in Test) so every class
    is preserved while strictly preventing future-to-past leakage.
    """
    tids_int = np.array([int(t) for t in ids], dtype=np.int64)
    tr_sub_list, val_list, te_list = [], [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        cls_sorted = cls_idx[np.argsort(tids_int[cls_idx], kind="stable")]
        n_c = len(cls_sorted)
        n_te = max(1, int(round(n_c * float(test_ratio))))
        n_outer_tr = n_c - n_te
        outer_tr = cls_sorted[:n_outer_tr]
        te_c = cls_sorted[n_outer_tr:]
        if val_ratio is not None and val_ratio > 0.0 and n_outer_tr >= 2:
            n_val = max(1, int(round(n_outer_tr * float(val_ratio))))
            if n_val >= n_outer_tr:
                n_val = n_outer_tr - 1
            tr_c = outer_tr[: n_outer_tr - n_val]
            val_c = outer_tr[n_outer_tr - n_val :]
            assert tids_int[tr_c].max() <= tids_int[val_c].min() <= tids_int[val_c].max() <= tids_int[te_c].min()
        else:
            tr_c = outer_tr
            val_c = np.array([], dtype=np.int64)
            assert tids_int[tr_c].max() <= tids_int[te_c].min()
        tr_sub_list.extend(tr_c.tolist())
        val_list.extend(val_c.tolist())
        te_list.extend(te_c.tolist())

    tr_sub = np.array(sorted(tr_sub_list), dtype=np.int64)
    val_idx = np.array(sorted(val_list), dtype=np.int64)
    te_idx = np.array(sorted(te_list), dtype=np.int64)
    assert set(tr_sub.tolist()).isdisjoint(set(te_idx.tolist()))
    assert set(tr_sub.tolist()).isdisjoint(set(val_idx.tolist()))
    assert set(val_idx.tolist()).isdisjoint(set(te_idx.tolist()))
    return tr_sub, val_idx, te_idx


def fit_transform_bow_count(docs, tr_idx, max_features=5000, return_vectorizer=False):
    """Fit raw BoW CountVectorizer strictly on training indices."""
    try:
        from sklearn.feature_extraction.text import CountVectorizer

        vec = CountVectorizer(max_features=max_features, token_pattern=r"(?u)[#@]?\b\w+\b", lowercase=True)
        vec.fit([docs[i] for i in tr_idx])
        X = vec.transform(docs).toarray().astype(np.float32)
        if return_vectorizer:
            vocab = [str(w) for w in vec.get_feature_names_out()]
            return X, vocab
        return X
    except ImportError:
        doc_tokens = [TOKEN_PAT.findall(d.lower()) for d in docs]
        tf_counts = Counter()
        for i in tr_idx:
            for tok in doc_tokens[i]:
                tf_counts[tok] += 1
        vocab = sorted(tf_counts.keys(), key=lambda t: (-tf_counts[t], t))[:max_features]
        X = transform_bow_texts(docs, vocab)
        if return_vectorizer:
            return X, vocab
        return X


def transform_bow_texts(docs, vocab):
    """Transform list of strings into dense BoW count matrix matching an exported vocab."""
    v2i = {t: idx for idx, t in enumerate(vocab)}
    X = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for tok in TOKEN_PAT.findall(d.lower()):
            j = v2i.get(tok)
            if j is not None:
                X[i, j] += 1.0
    return X


def extract_sublinear_tfidf_counter(text):
    """Extract word (1,2)-gram + char (3,4)-gram counts for a single source text."""
    s = text.lower()
    w = TOKEN_PAT.findall(s)
    w2 = [w[j] + " " + w[j + 1] for j in range(len(w) - 1)]
    c3 = ["c3_" + s[j : j + 3] for j in range(len(s) - 2)]
    c4 = ["c4_" + s[j : j + 4] for j in range(len(s) - 3)]
    return Counter(w + w2 + c3 + c4)


def transform_sublinear_tfidf_counters(counters, vocab, idf):
    """Transform list of Counters into L2-normalized sparse CSR sublinear TF-IDF matrix."""
    v2i = {t: idx for idx, t in enumerate(vocab)}
    rows, cols, vals = [], [], []
    for i, cnt in enumerate(counters):
        for t, v in cnt.items():
            idx = v2i.get(t)
            if idx is not None and v > 0:
                rows.append(i)
                cols.append(idx)
                vals.append((1.0 + np.log(v)) * idf[idx])
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(counters), len(vocab)), dtype=np.float32)
    norms = np.sqrt(np.array(X.power(2).sum(axis=1)).ravel())
    return sparse.diags(1.0 / np.maximum(norms, 1e-8)) @ X


def transform_sublinear_tfidf_texts(docs, vocab, idf):
    """Transform raw strings into L2-normalized sparse CSR sublinear TF-IDF matrix."""
    counters = [extract_sublinear_tfidf_counter(d) for d in docs]
    return transform_sublinear_tfidf_counters(counters, vocab, idf)


def build_sublinear_tfidf_features(docs, tr_idx, max_features=40000, min_df=2, return_vectorizer=False):
    """Fit sublinear word (1,2)-gram + char (3,4)-gram TF-IDF strictly on tr_idx."""
    counters = [extract_sublinear_tfidf_counter(d) for d in docs]
    return _fit_sublinear_tfidf_from_counters(
        counters, tr_idx, max_features=max_features, min_df=min_df, return_vectorizer=return_vectorizer
    )


def build_user_tfidf_features(trees, tr_idx, max_features=40000, min_df=2, return_vectorizer=False):
    """Optional ablation-only: user participation tokens from propagation tree."""
    counters = [t["u_cnt"] for t in trees]
    return _fit_sublinear_tfidf_from_counters(
        counters, tr_idx, max_features=max_features, min_df=min_df, return_vectorizer=return_vectorizer
    )


def _fit_sublinear_tfidf_from_counters(counters, tr_idx, max_features=40000, min_df=2, return_vectorizer=False):
    n_tr = len(tr_idx)
    df_c = Counter()
    for i in tr_idx:
        for tok in counters[i]:
            df_c[tok] += 1
    vocab = [t for t, c in df_c.most_common(max_features) if c >= min_df]
    if not vocab:
        vocab = [t for t, _ in df_c.most_common(max_features)]
    idf = np.array([np.log((1.0 + n_tr) / (1.0 + df_c[t])) + 1.0 for t in vocab], dtype=np.float32)
    X = transform_sublinear_tfidf_counters(counters, vocab, idf)
    if return_vectorizer:
        return X, vocab, idf
    return X


class GraphBatch:
    """Compact batched propagation graph container without PyG dependency."""
    pass


def make_batch(idx, trees_t, text_t, y_t, device, n_struct=8, branch3_t=None, gstats_t=None, plm_t=None):
    xs, eis, batch, roots, cents = [], [], [], [], []
    off = 0
    for g, i in enumerate(idx):
        t = trees_t[i]
        xs.append(t["struct"][:, :n_struct])
        eis.append(t["edge_index"] + off)
        cents.append(t["centrality"])
        batch.append(torch.full((t["n"],), g, dtype=torch.long, device=device))
        roots.append(off)
        off += t["n"]

    b = GraphBatch()
    b.struct = torch.cat(xs, 0)
    b.edge_index = torch.cat(eis, 1)
    b.centrality = torch.cat(cents, 0)
    b.batch = torch.cat(batch, 0)
    b.root = torch.tensor(roots, dtype=torch.long, device=device)
    b.text = text_t[idx]
    b.y = y_t[idx]
    b.tfidf_logits = branch3_t[idx] if branch3_t is not None else None
    b.graph_stats = gstats_t[idx] if gstats_t is not None else None
    b.plm_emb = plm_t[idx] if plm_t is not None else None
    b.num_nodes = off
    b.num_graphs = len(idx)
    return b
