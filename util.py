import numpy as np
from scipy.sparse import csr_matrix
import random
import torch


def init_seed(seed, reproducibility):
    """Initialize random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if reproducibility:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def data_masks(all_sessions, n_node):
    """Convert sessions to sparse matrix representation"""
    indptr, indices, data = [], [], []
    indptr.append(0)
    for j in range(len(all_sessions)):
        session = np.unique(all_sessions[j])
        length = len(session)
        s = indptr[-1]
        indptr.append((s + length))
        for i in range(length):
            indices.append(session[i] - 1)
            data.append(1)
    matrix = csr_matrix((data, indices, indptr), shape=(len(all_sessions), n_node))
    return matrix


def data_easy_masks(mat, n_row, n_col):
    """Build sparse matrix from pre-computed data"""
    data, row_indices, col_indices = mat[0], mat[1], mat[2]
    matrix = csr_matrix((data, (row_indices, col_indices)), shape=(n_row, n_col))
    return matrix


def split_validation(train_set, valid_portion):
    """Split training set into train and validation"""
    train_set_x, train_set_y = train_set
    n_samples = len(train_set_x)
    sidx = np.arange(n_samples, dtype='int32')
    np.random.shuffle(sidx)
    n_train = int(np.round(n_samples * (1. - valid_portion)))
    valid_set_x = [train_set_x[s] for s in sidx[n_train:]]
    valid_set_y = [train_set_y[s] for s in sidx[n_train:]]
    train_set_x = [train_set_x[s] for s in sidx[:n_train]]
    train_set_y = [train_set_y[s] for s in sidx[:n_train]]
    return (train_set_x, train_set_y), (valid_set_x, valid_set_y)



class Data():
    """Data loader for MMID model"""
    def __init__(self, data, shuffle=False, n_node=None):
        # data format: 0:id_seq, 1:adjacency_matrix, 2:labels
        self.raw = np.asarray(data[0], dtype=object)  # sessions, item_seq
        
        # Build adjacency matrix if provided
        if len(data) > 2:
            H_T = data_easy_masks(data[1], n_node, n_node)
            self.adjacency = H_T.tocoo()
        else:
            self.adjacency = None
        
        self.targets = np.asarray(data[-1])  # labels
        self.length = len(self.raw)
        self.shuffle = shuffle
        self.n_node = n_node

    def generate_batch(self, batch_size):
        """Generate batch indices"""
        if self.shuffle:
            shuffled_arg = np.arange(self.length)
            np.random.shuffle(shuffled_arg)
            self.raw = self.raw[shuffled_arg]
            self.targets = self.targets[shuffled_arg]
        
        n_batch = int(self.length / batch_size)
        if self.length % batch_size != 0:
            n_batch += 1
        slices = np.split(np.arange(n_batch * batch_size), n_batch)
        slices[-1] = np.arange(self.length - batch_size, self.length)
        return slices

    def get_slice(self, index):
        """Get a batch of data"""
        items, num_node = [], []
        inp = self.raw[index]

        for session in inp:
            num_node.append(len(np.nonzero(session)[0]))
        max_n_node = np.max(num_node)
        
        session_len = []
        reversed_sess_item = []
        mask = []
        
        for session in inp:
            nonzero_elems = np.nonzero(session)[0]
            session_len.append([len(nonzero_elems)])
            
            if max_n_node - len(nonzero_elems) == 0:
                items.append(session)
                mask.append([1] * len(nonzero_elems))
                reversed_sess_item.append(list(reversed(session)))
            else:
                items.append(session + (max_n_node - len(nonzero_elems)) * [0])
                mask.append([1] * len(nonzero_elems) + (max_n_node - len(nonzero_elems)) * [0])
                reversed_sess_item.append(list(reversed(session)) + (max_n_node - len(nonzero_elems)) * [0])

        return self.targets[index] - 1, session_len, items, reversed_sess_item, mask
