"""
Build ID co-occurrence graph and frequency tables for MMID (Step 6).
"""
from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


def build_cooccurrence_graph(sessions, n_items):
    """Build row-normalized co-occurrence adjacency in COO storage format."""
    print("Building co-occurrence graph...")
    co_occur = defaultdict(lambda: defaultdict(int))

    for session in sessions:
        items = list(set(session))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                co_occur[items[i]][items[j]] += 1
                co_occur[items[j]][items[i]] += 1

    row, col, data = [], [], []
    for item_id in range(1, n_items + 1):
        if item_id not in co_occur:
            continue
        for neighbor, count in co_occur[item_id].items():
            row.append(item_id - 1)
            col.append(neighbor - 1)
            data.append(count)

    adjacency = csr_matrix((data, (row, col)), shape=(n_items, n_items))
    degree = np.array(adjacency.sum(1)).flatten()
    degree[degree == 0] = 1
    adjacency_norm = np.diag(1.0 / degree) @ adjacency
    adjacency_coo = coo_matrix(adjacency_norm)
    adjacency_data = (adjacency_coo.data, adjacency_coo.row, adjacency_coo.col)

    print(f"Co-occurrence graph built: {len(data)} edges")
    return adjacency_data


def build_frequency_data(sessions, n_items, top_k=100, num_negatives=100, seed=2024):
    """Build positive/negative co-occurrence pairs for contrastive loss."""
    print("Building frequency data...")
    rng = np.random.default_rng(seed)
    co_occur = defaultdict(lambda: defaultdict(int))

    for session in sessions:
        items = list(set(session))
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                co_occur[items[i]][items[j]] += 1
                co_occur[items[j]][items[i]] += 1

    pos_items, neg_items, weights = [], [], []
    all_items = set(range(1, n_items + 1))

    for item_id in range(1, n_items + 1):
        if item_id in co_occur:
            co_items = sorted(co_occur[item_id].items(), key=lambda x: x[1], reverse=True)
            pos_list = [x[0] for x in co_items[:top_k]]
            weight_list = [x[1] for x in co_items[:top_k]]
        else:
            pos_list, weight_list = [], []

        while len(pos_list) < top_k:
            pos_list.append(0)
            weight_list.append(0)

        pos_items.append(pos_list)
        weights.append(weight_list)

        co_set = set(co_occur[item_id].keys()) if item_id in co_occur else set()
        neg_candidates = list(all_items - co_set - {item_id})
        if len(neg_candidates) >= num_negatives:
            neg_list = rng.choice(
                neg_candidates, size=num_negatives, replace=False
            ).tolist()
        else:
            neg_list = neg_candidates + [0] * (num_negatives - len(neg_candidates))
        neg_items.append(neg_list)

    print(f"Frequency data built: {len(pos_items)} items")
    return pos_items, neg_items, weights
