import pickle
import numpy as np
from collections import defaultdict
from scipy.sparse import csr_matrix
import argparse

def build_cooccurrence_graph(sessions, n_items):
    print("Building co-occurrence graph...")
    co_occur = defaultdict(lambda: defaultdict(int))
    for session in sessions:
        items = list(set(session))
        for i in range(len(items)):
            for j in range(i+1, len(items)):
                co_occur[items[i]][items[j]] += 1
                co_occur[items[j]][items[i]] += 1
    row, col, data = [], [], []
    for i in range(1, n_items + 1):
        if i in co_occur:
            for j, count in co_occur[i].items():
                row.append(i - 1)
                col.append(j - 1)
                data.append(count)    
    adjacency = csr_matrix((data, (row, col)), shape=(n_items, n_items))
    degree = np.array(adjacency.sum(1)).flatten()
    degree[degree == 0] = 1
    D_inv = np.diag(1.0 / degree)
    adjacency_norm = D_inv @ adjacency
    from scipy.sparse import coo_matrix
    adjacency_coo = coo_matrix(adjacency_norm)
    adjacency_data = (adjacency_coo.data, adjacency_coo.row, adjacency_coo.col)    
    print(f"Co-occurrence graph built: {len(data)} edges")
    return adjacency_data
def build_frequency_data(sessions, n_items, top_k=100, num_negatives=100):
    print("Building frequency data...")
    co_occur = defaultdict(lambda: defaultdict(int))
    for session in sessions:
        items = list(set(session))
        for i in range(len(items)):
            for j in range(i+1, len(items)):
                co_occur[items[i]][items[j]] += 1
                co_occur[items[j]][items[i]] += 1
    pos_items = []
    neg_items = []
    weights = []   
    all_items = set(range(1, n_items + 1)) 
    for item_id in range(1, n_items + 1):
        if item_id in co_occur:
            co_items = sorted(co_occur[item_id].items(), key=lambda x: x[1], reverse=True)
            pos_list = [x[0] for x in co_items[:top_k]]
            weight_list = [x[1] for x in co_items[:top_k]]
        else:
            pos_list = []
            weight_list = []

        while len(pos_list) < top_k:
            pos_list.append(0)
            weight_list.append(0)
        
        pos_items.append(pos_list)
        weights.append(weight_list)
 
        co_set = set(co_occur[item_id].keys()) if item_id in co_occur else set()
        neg_candidates = list(all_items - co_set - {item_id})
        
        if len(neg_candidates) >= num_negatives:
            neg_list = np.random.choice(neg_candidates, num_negatives, replace=False).tolist()
        else:
            neg_list = neg_candidates + [0] * (num_negatives - len(neg_candidates))
        
        neg_items.append(neg_list)
    
    print(f"Frequency data built: {len(pos_items)} items")
    return pos_items, neg_items, weights


def convert_session_to_mmid(dataset_name):
    
    print(f"\n{'='*60}")
    print(f"Converting {dataset_name} to MMID format")
    print(f"{'='*60}\n")
    
  
    if dataset_name == 'Cell_Phones_and_Accessories':
        n_node = 8614
    elif dataset_name == 'Grocery_and_Gourmet_Food':
        n_node = 11638
    elif dataset_name == 'Sports_and_Outdoors':
        n_node = 18796
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
 
    print("Loading train data...")
    split_train = pickle.load(open(f'../datasets/{dataset_name}/train.txt', 'rb'))
    print("Loading test data...")
    split_test = pickle.load(open(f'../datasets/{dataset_name}/test.txt', 'rb'))
    train_sessions = split_train[0]
    train_labels = split_train[5]
    test_sessions = split_test[0]
    test_labels = split_test[5]
    print(f"Train sessions: {len(train_sessions)}")
    print(f"Test sessions: {len(test_sessions)}")
    adjacency_data = build_cooccurrence_graph(train_sessions, n_node)
    pos_items, neg_items, weights = build_frequency_data(train_sessions, n_node)
    print("\nSaving frequency data...")
    frequency_data = [pos_items, neg_items, weights]
    with open(f'../datasets/{dataset_name}/frequence.txt', 'wb') as f:
        pickle.dump(frequency_data, f)
    print(f"Saved to ../datasets/{dataset_name}/frequence.txt")
    mmid_train = [train_sessions, adjacency_data, train_labels]
    mmid_test = [test_sessions, adjacency_data, test_labels]
    print("\nSaving MMID train data...")
    with open(f'../datasets/{dataset_name}/train.txt', 'wb') as f:
        pickle.dump(mmid_train, f)
    print(f"Saved to ../datasets/{dataset_name}/train.txt")
    print("Saving MMID test data...")
    with open(f'../datasets/{dataset_name}/test.txt', 'wb') as f:
        pickle.dump(mmid_test, f)
    print(f"Saved to ../datasets/{dataset_name}/test.txt")
    
    print(f"\n{'='*60}")
    print(f"Conversion completed for {dataset_name}!")
    print(f"{'='*60}\n")
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['Cell_Phones_and_Accessories', 'Grocery_and_Gourmet_Food', 'Sports_and_Outdoors'],
                        help='Dataset name')
    args = parser.parse_args()
    
    convert_session_to_mmid(args.dataset)
