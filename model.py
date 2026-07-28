import datetime
import math
import numpy as np
import torch
from torch import nn
from torch.nn import Module, Parameter
import torch.nn.functional as F
import torch.sparse
from scipy.sparse import coo
import time


def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable


def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


class HyperConv(Module):
    def __init__(self, layers, emb_size, n_node):
        super(HyperConv, self).__init__()
        self.emb_size = emb_size
        self.layers = layers
        self.n_node = n_node
        self.dropout30 = nn.Dropout(0.3)
        self.cached_adjacency = None  # Cache the sparse tensor on CPU

    def forward(self, adjacency, id_embedding, mm_embedding):
        id_embeddings = self.dropout30(id_embedding)
        mm_embeddings = self.dropout30(mm_embedding)
        for i in range(self.layers):
            # ID path propagation
            item_id_emb = self.get_embedding(adjacency, id_embeddings)
            id_embeddings = id_embeddings + item_id_emb
            # Multi-modal path propagation
            item_mm_emb = self.get_embedding(adjacency, mm_embeddings)
            mm_embeddings = mm_embeddings + item_mm_emb
        return id_embeddings, mm_embeddings

    def get_embedding(self, adjacency, embedding):
        # Cache the sparse tensor on CPU to avoid CUDA sparse/cusparse issues
        if self.cached_adjacency is None:
            values = adjacency.data
            indices = np.vstack((adjacency.row, adjacency.col))
            i = torch.LongTensor(indices)
            v = torch.FloatTensor(values)
            shape = adjacency.shape
            adjacency_tensor = torch.sparse.FloatTensor(i, v, torch.Size(shape))
            self.cached_adjacency = adjacency_tensor.cpu()
        # Run sparse mm on CPU, then move result back to the original device
        device = embedding.device
        item_embeddings = torch.sparse.mm(self.cached_adjacency, embedding.cpu())
        return item_embeddings.to(device)


class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self, hidden_size, head_num=4, dropout=0.2, initializer_range=0.02):
        super(MultiHeadSelfAttention, self).__init__()
        self.hidden_size = hidden_size
        self.head_num = head_num
        if self.hidden_size % head_num != 0:
            raise ValueError("Hidden size must be divisible by head_num")
        self.head_dim = self.hidden_size // self.head_num
        self.query = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.key = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.value = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.concat_weight = torch.nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        torch.nn.init.normal_(self.query.weight, 0, initializer_range)
        torch.nn.init.normal_(self.key.weight, 0, initializer_range)
        torch.nn.init.normal_(self.value.weight, 0, initializer_range)
        torch.nn.init.normal_(self.concat_weight.weight, 0, initializer_range)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, encoder_outputs, mask=None):
        query = self.dropout(self.query(encoder_outputs))
        key = self.dropout(self.key(encoder_outputs))
        value = self.dropout(self.value(encoder_outputs))
        # Split into multiple heads
        querys = torch.stack(query.chunk(self.head_num, -1), 0)
        keys = torch.stack(key.chunk(self.head_num, -1), 0)
        values = torch.stack(value.chunk(self.head_num, -1), 0)
        # Attention scores
        dots = querys.matmul(keys.permute(0, 1, 3, 2)) / math.sqrt(self.head_dim)
        if mask is not None:
            eye = torch.eye(mask.shape[-1]).to('cuda' if torch.cuda.is_available() else 'cpu')
            new_mask = torch.clamp_max((1 - (1 - mask.float()).unsqueeze(1).permute(0, 2, 1).bmm(
                (1 - mask.float()).unsqueeze(1))) + eye, 1)
            dots = dots - new_mask * 1e12
            weights = F.softmax(dots, dim=-1)
            weights = weights * (1 - new_mask)
        else:
            weights = F.softmax(dots, dim=-1)
        # Apply attention
        outputs = weights.matmul(values)
        outputs = torch.cat([outputs[i] for i in range(outputs.shape[0])], dim=-1)
        outputs = self.dropout(self.concat_weight(outputs))
        return outputs


class PositionWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_size, initializer_range=0.02):
        super(PositionWiseFeedForward, self).__init__()
        self.final1 = torch.nn.Linear(hidden_size, hidden_size * 4, bias=True)
        self.final2 = torch.nn.Linear(hidden_size * 4, hidden_size, bias=True)
        torch.nn.init.normal_(self.final1.weight, 0, initializer_range)
        torch.nn.init.normal_(self.final2.weight, 0, initializer_range)

    def forward(self, x):
        x = F.relu(self.final1(x))
        x = self.final2(x)
        return x


class TransformerLayer(torch.nn.Module):
    def __init__(self, hidden_size, head_num=4, dropout=0.6, initializer_range=0.02):
        super(TransformerLayer, self).__init__()
        self.mh = MultiHeadSelfAttention(hidden_size=hidden_size, head_num=head_num,
                                         dropout=dropout, initializer_range=initializer_range)
        self.pffn = PositionWiseFeedForward(hidden_size, initializer_range=initializer_range)
        self.layer_norm = torch.nn.LayerNorm(hidden_size)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, encoder_outputs, mask=None):
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.mh(encoder_outputs, mask)))
        encoder_outputs = self.layer_norm(encoder_outputs + self.dropout(self.pffn(encoder_outputs)))
        return encoder_outputs


class MLP_trans(torch.nn.Module):
    def __init__(self, input_size, out_size, dropout=0.2):
        super(MLP_trans, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.activate = torch.nn.Tanh()
        self.mlp_1 = nn.Linear(input_size, out_size)
        self.mlp_2 = nn.Linear(out_size, out_size)

    def forward(self, emb_trans):
        emb_trans = self.dropout(self.activate(self.mlp_1(emb_trans)))
        emb_trans = self.dropout(self.activate(self.mlp_2(emb_trans)))
        return emb_trans


class MLP_adp(torch.nn.Module):
    def __init__(self, input_size, out_size, dropout=0.2):
        super(MLP_adp, self).__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.activate = torch.nn.Tanh()
        self.mlp_1 = nn.Linear(input_size, input_size // 4)
        self.mlp_2 = nn.Linear(input_size // 4, input_size // 8)
        self.mlp_3 = nn.Linear(input_size // 8, out_size)

    def forward(self, x):
        x = self.dropout(self.activate(self.mlp_1(x)))
        x = self.dropout(self.activate(self.mlp_2(x)))
        x = self.dropout(self.activate(self.mlp_3(x)))
        return x


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class MMID(Module):
    def __init__(self, adjacency, n_node, lr, co_layers, l2, lambda_contrast, lambda_cooccur,
                 dataset, num_heads=4, emb_size=100, img_emb_size=64, text_emb_size=64,
                 feature_emb_size=64, batch_size=100, num_negatives=100, transformer_layers=6,
                 feature_num=4, use_gated_mm=False, lambda_sess=0.01,
                 sess_contrast_uniform=False, single_path_hyper=False):
        super(MMID, self).__init__()

        # Basic parameters
        self.emb_size = emb_size
        self.img_emb_size = img_emb_size
        self.text_emb_size = text_emb_size
        self.feature_emb_size = feature_emb_size
        self.batch_size = batch_size
        self.n_node = n_node
        self.L2 = l2
        self.lr = lr
        self.co_layers = co_layers
        self.lambda_contrast = lambda_contrast
        self.lambda_cooccur = lambda_cooccur
        self.lambda_sess = lambda_sess
        self.num_negatives = num_negatives
        self.num_heads = num_heads
        self.feature_num = feature_num
        self.transformer_layers = transformer_layers
        self.use_gated_mm = use_gated_mm  # New parameter for gated attention
        self.sess_contrast_uniform = sess_contrast_uniform
        self.single_path_hyper = single_path_hyper

        # Co-occurrence graph
        self.adjacency = adjacency
        self.HyperGraph = HyperConv(self.co_layers, self.emb_size, self.n_node)

        # ID Embedding 
        self.embedding = nn.Embedding(self.n_node, self.emb_size)

        # Multi-modal embeddings 
        img_path = './datasets/' + dataset + '/imgMatrixpca.npy'
        imgWeights = np.load(img_path)
        self.image_embedding = nn.Embedding(self.n_node, img_emb_size)
        self.image_embedding.weight.data.copy_(torch.from_numpy(imgWeights))

        text_path = './datasets/' + dataset + '/textMatrixpca.npy'
        textWeights = np.load(text_path)
        self.text_embedding = nn.Embedding(self.n_node, text_emb_size)
        self.text_embedding.weight.data.copy_(torch.from_numpy(textWeights))

        imgText_path = './datasets/' + dataset + '/imgTextMatrixpca.npy'
        imgTextWeights = np.load(imgText_path)
        self.text_img_embedding = nn.Embedding(self.n_node, text_emb_size)
        self.text_img_embedding.weight.data.copy_(torch.from_numpy(imgTextWeights))

        textImg_path = './datasets/' + dataset + '/textImgMatrixpca.npy'
        textImgWeights = np.load(textImg_path)
        self.img_text_embedding = nn.Embedding(self.n_node, img_emb_size)
        self.img_text_embedding.weight.data.copy_(torch.from_numpy(textImgWeights))

        self.star_emb1 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb2 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb3 = nn.Embedding(self.n_node, self.feature_emb_size)
        self.star_emb4 = nn.Embedding(self.n_node, self.feature_emb_size)
        torch.nn.init.normal_(self.star_emb1.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb2.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb3.weight, 0, 0.02)
        torch.nn.init.normal_(self.star_emb4.weight, 0, 0.02)

        # Transformer layers for multi-modal fusion
        self.transformers = torch.nn.ModuleList([
            TransformerLayer(feature_emb_size, head_num=num_heads, dropout=0.6)
            for _ in range(transformer_layers)
        ])

        # MLPs for image and text feature extraction
        self.mlp_img = torch.nn.ModuleList([
            MLP_trans(img_emb_size, feature_emb_size, dropout=0.6)
            for _ in range(feature_num)
        ])
        self.mlp_text = torch.nn.ModuleList([
            MLP_trans(text_emb_size, feature_emb_size, dropout=0.6)
            for _ in range(feature_num)
        ])

        # Final fusion layers
        self.mlp_star_f1 = nn.Linear(self.feature_emb_size * 4, self.emb_size)
        self.mlp_star_f2 = nn.Linear(self.emb_size, self.emb_size)

        # Self-attention for session encoding
        self.query_id = nn.Linear(self.emb_size, self.emb_size)
        self.key_id = nn.Linear(self.emb_size, self.emb_size)
        self.value_id = nn.Linear(self.emb_size, self.emb_size)

        if self.use_gated_mm:
            # Gated attention for multi-modal path 
            self.glu1_mm = nn.Linear(self.emb_size, self.emb_size)
            self.glu2_mm = nn.Linear(self.emb_size, self.emb_size, bias=False)
            self.w_2_mm = nn.Linear(self.emb_size, 1)
        else:
            # Standard multi-head self-attention for multi-modal path
            self.query_mm = nn.Linear(self.emb_size, self.emb_size)
            self.key_mm = nn.Linear(self.emb_size, self.emb_size)
            self.value_mm = nn.Linear(self.emb_size, self.emb_size)

        # Co-occurrence contrastive loss components 
        import pickle
        frequence = pickle.load(open('./datasets/' + dataset + '/frequence.txt', 'rb'))
        self.pos_item = np.array(frequence[0])
        self.neg_item = np.array(frequence[1])
        self.pos_weight = np.array(frequence[2])

        # Dropout layers
        self.dropout = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.2)
        self.dropout3 = nn.Dropout(0.3)
        self.dropout5 = nn.Dropout(0.5)
        self.dropout6 = nn.Dropout(0.6)  # For attention layers
        self.dropout7 = nn.Dropout(0.7)  # For fusion MLP layers

        # Cosine similarity
        self.cos_sim = nn.CosineSimilarity(dim=-1)

        # Layer normalization
        self.LayerNorm = LayerNorm(self.emb_size, eps=1e-12)

        # Activation
        self.active = nn.ReLU()

        # Session-level contrastive loss modules
        # ID path vs MM path as two views of the same session
        self.sess_con_mlp_id = MLP_trans(emb_size, emb_size, dropout=0.5)
        self.sess_con_mlp_mm = MLP_trans(emb_size, emb_size, dropout=0.5)
        if not self.sess_contrast_uniform:
            self.mlp_adp_sess = MLP_adp(emb_size * 3, 1, dropout=0.5)

        # Loss and optimizer
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

        self.init_parameters()

    def init_parameters(self):
        stdv = 1.0 / math.sqrt(self.emb_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def fusion_img_text(self, image_emb, text_emb, star_emb1, star_emb2, star_emb3, star_emb4):
        # Extract multiple features from image and text
        for img_feature_num in range(self.feature_num):
            if img_feature_num == 0:
                img_feature_seq = self.mlp_img[img_feature_num](image_emb).unsqueeze(1)
            else:
                img_feature_seq = torch.cat((img_feature_seq,
                                             self.mlp_img[img_feature_num](image_emb).unsqueeze(1)), 1)
        for text_feature_num in range(self.feature_num):
            if text_feature_num == 0:
                text_feature_seq = self.mlp_text[text_feature_num](text_emb).unsqueeze(1)
            else:
                text_feature_seq = torch.cat((text_feature_seq,
                                              self.mlp_text[text_feature_num](text_emb).unsqueeze(1)), 1)
        # Alternating transformer layers
        for sa_i in range(0, self.transformer_layers, 2):
            # Text path with stars
            trans_text_item = torch.cat([star_emb1.unsqueeze(1), star_emb2.unsqueeze(1),
                                         star_emb3.unsqueeze(1), star_emb4.unsqueeze(1),
                                         text_feature_seq], 1)
            text_output = self.transformers[sa_i + 1](trans_text_item)
            star_emb1 = (text_output[:, 0, :] + star_emb1) / 2
            star_emb2 = (text_output[:, 1, :] + star_emb2) / 2
            star_emb3 = (text_output[:, 2, :] + star_emb3) / 2
            star_emb4 = (text_output[:, 3, :] + star_emb4) / 2
            text_feature_seq = text_output[:, 4:self.feature_num + 4, :] + text_feature_seq
            # Image path with stars
            trans_img_item = torch.cat([star_emb1.unsqueeze(1), star_emb2.unsqueeze(1),
                                        star_emb3.unsqueeze(1), star_emb4.unsqueeze(1),
                                        img_feature_seq], 1)
            img_output = self.transformers[sa_i](trans_img_item)
            star_emb1 = (img_output[:, 0, :] + star_emb1) / 2
            star_emb2 = (img_output[:, 1, :] + star_emb2) / 2
            star_emb3 = (img_output[:, 2, :] + star_emb3) / 2
            star_emb4 = (img_output[:, 3, :] + star_emb4) / 2
            img_feature_seq = img_output[:, 4:self.feature_num + 4, :] + img_feature_seq
        # Fuse all star embeddings
        item_emb_trans = self.dropout7(torch.cat([star_emb1, star_emb2, star_emb3, star_emb4], 1))
        item_emb_trans = self.dropout7(self.active(self.mlp_star_f1(item_emb_trans)))
        item_emb_trans = self.dropout7(self.active(self.mlp_star_f2(item_emb_trans)))
        return item_emb_trans

    def pseudo_modal_contrastive(self, img_emb, text_emb, img_gen_emb, text_gen_emb):
        tau = 1
        num_neg = self.num_negatives
        n_items = img_emb.shape[0]
        # Sample a subset of items to avoid OOM (use 2000 items max)
        sample_size = min(2000, n_items)
        sample_indices = torch.randperm(n_items)[:sample_size]
        img_emb_sample = img_emb[sample_indices]
        text_emb_sample = text_emb[sample_indices]
        img_gen_emb_sample = img_gen_emb[sample_indices]
        text_gen_emb_sample = text_gen_emb[sample_indices]
        # Image vs Generated-Image (sampled)
        img_textimg_mat = torch.matmul(img_emb_sample, img_gen_emb_sample.permute(1, 0)) / tau
        img_textimg_mat = torch.exp(img_textimg_mat)
        topk_img_values, _ = torch.topk(img_textimg_mat, k=min(num_neg, sample_size), dim=1)
        img_loss_one = torch.sum(torch.log10(torch.diag(img_textimg_mat) + 1e-8))
        img_loss_two = torch.sum(torch.log10(torch.sum(topk_img_values, 1) + 1e-8))
        img_con_loss = img_loss_two - img_loss_one
        # Text vs Generated-Text (sampled)
        text_imgtext_mat = torch.matmul(text_emb_sample, text_gen_emb_sample.permute(1, 0)) / tau
        text_imgtext_mat = torch.exp(text_imgtext_mat)
        topk_text_values, _ = torch.topk(text_imgtext_mat, k=min(num_neg, sample_size), dim=1)
        text_loss_one = torch.sum(torch.log10(torch.diag(text_imgtext_mat) + 1e-8))
        text_loss_two = torch.sum(torch.log10(torch.sum(topk_text_values, 1) + 1e-8))
        text_con_loss = text_loss_two - text_loss_one
        return img_con_loss + text_con_loss

    def id_cooccurrence_loss(self, item_emb, pos_item, neg_item, weights):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        zeros = torch.zeros(1, self.emb_size, device=device)
        item_emb_table = torch.cat([zeros, item_emb], 0)
        # Process in batches to avoid memory issues
        item_batch = torch.chunk(item_emb, self.n_node // 512, 0)
        pos_batch = torch.chunk(torch.tensor(pos_item), self.n_node // 512, 0)
        neg_batch = torch.chunk(torch.tensor(neg_item), self.n_node // 512, 0)
        weight_batch = torch.chunk(torch.tensor(weights), self.n_node // 512, 0)
        con_loss = 0
        tau = 1
        for id_temp_emb, pos_temp, neg_temp, weight_temp in zip(
                item_batch, pos_batch, neg_batch, weight_batch):
            pos_temp_emb = item_emb_table[pos_temp]
            neg_temp_emb = item_emb_table[neg_temp]
            # Normalize weights
            weight_temp = -trans_to_cuda(weight_temp)
            weight_temp = weight_temp / (torch.sum(weight_temp, 1).unsqueeze(1).repeat(
                1, weight_temp.shape[1]) + 1e-8)
            # Weighted positive embeddings
            pos_temp_emb = pos_temp_emb * weight_temp.unsqueeze(2).repeat(1, 1, pos_temp_emb.shape[2])
            pos_mean_emb = torch.sum(pos_temp_emb, 1)
            # Positive similarity
            pos_dis = self.cos_sim(id_temp_emb, pos_mean_emb) / tau
            fenzi = torch.exp(pos_dis)
            # Negative similarity
            id_temp_emb_expand = id_temp_emb.unsqueeze(1).repeat(1, neg_temp_emb.shape[1], 1)
            neg_dis = torch.exp(self.cos_sim(id_temp_emb_expand, neg_temp_emb) / tau)
            fenmu = fenzi + torch.sum(neg_dis, 1)
            # InfoNCE loss
            temp_loss = torch.sum(torch.log10(fenmu) - torch.log10(fenzi), 0)
            con_loss += temp_loss
        return con_loss

    def sess_contrastive(self, sess_id_emb, sess_mm_emb):
        tau = 1
        # Project to contrastive space
        anchor = self.sess_con_mlp_id(sess_id_emb)   # [B, emb_size]
        pos    = self.sess_con_mlp_mm(sess_mm_emb)   # [B, emb_size]
        # neg[i] = all sessions' pos embeddings -> [B, B, emb_size]
        neg     = pos.unsqueeze(0).expand(anchor.shape[0], -1, -1)
        avg_neg = neg.mean(dim=1)                     # [B, emb_size]
        # Adaptive weight via MLP([anchor, pos, avg_neg]) or uniform weighting for ablation
        if self.sess_contrast_uniform:
            adp_lamda = torch.full((anchor.shape[0],), 1.0 / anchor.shape[0], device=anchor.device)
        else:
            adp_lamda = self.mlp_adp_sess(
                torch.cat([anchor, pos, avg_neg], dim=-1)).squeeze(-1)   # [B]
            adp_lamda = torch.softmax(adp_lamda, dim=0)                  # sum=1 over batch
        # Positive score (cosine similarity, weighted by adp_lamda)
        pos_sim = torch.sum(anchor * pos, dim=1) / (
            torch.norm(anchor, 2, 1) * torch.norm(pos, 2, 1) + 1e-12)
        pos_score = torch.sum(adp_lamda * torch.log10(torch.exp(pos_sim / tau) + 1e-8))
        # Negative score
        anchor_exp = anchor.unsqueeze(1).expand_as(neg)
        neg_sim = torch.sum(neg * anchor_exp, dim=2) / (
            torch.norm(anchor_exp, 2, 2) * torch.norm(neg, 2, 2) + 1e-12)
        neg_score = torch.sum(torch.log10(torch.sum(torch.exp(neg_sim / tau), dim=1) + 1e-8))
        return neg_score - pos_score

    def generate_sess_emb(self, id_embedding, mm_embedding, session_item, session_len, mask):
        """Dual-path session encoding: ID path and Multi-modal path
        ID path: always uses standard multi-head self-attention
        MM path: uses gated attention if use_gated_mm=True, otherwise standard self-attention"""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        zeros = torch.zeros(1, self.emb_size, device=device)
        mask = mask.float().unsqueeze(-1)
        id_emb_table = torch.cat([zeros, id_embedding], 0)
        mm_emb_table = torch.cat([zeros, mm_embedding], 0)
        # Get sequence embeddings
        get_id = lambda i: id_emb_table[session_item[i]]
        seq_id = torch.zeros(self.batch_size, list(session_item.shape)[1], self.emb_size, device=device)
        for i in torch.arange(session_item.shape[0]):
            seq_id[i] = get_id(i)
        get_mm = lambda i: mm_emb_table[session_item[i]]
        seq_mm = torch.zeros(self.batch_size, list(session_item.shape)[1], self.emb_size, device=device)
        for i in torch.arange(session_item.shape[0]):
            seq_mm[i] = get_mm(i)
        # ID path: standard multi-head self-attention
        sess_id_emb = self._encode_id_path_standard(seq_id, mask, device)
        # Multi-modal path: gated or standard attention
        if self.use_gated_mm:
            sess_mm_emb = self._encode_mm_path_gated(seq_mm, session_len, mask, device)
        else:
            sess_mm_emb = self._encode_mm_path_standard(seq_mm, mask, device)
        return sess_id_emb, sess_mm_emb

    def _encode_id_path_standard(self, seq_id, mask, device):
        """ID path: standard multi-head self-attention"""
        attention_mask = mask.permute(0, 2, 1).unsqueeze(1)
        attention_mask = (1.0 - attention_mask) * -10000.0
        mixed_query_layer_id = self.query_id(seq_id)
        mixed_key_layer_id = self.key_id(seq_id)
        mixed_value_layer_id = self.value_id(seq_id)
        attention_head_size = int(self.emb_size / self.num_heads)
        query_layer_id = self.transpose_for_scores(mixed_query_layer_id, attention_head_size)
        key_layer_id = self.transpose_for_scores(mixed_key_layer_id, attention_head_size)
        value_layer_id = self.transpose_for_scores(mixed_value_layer_id, attention_head_size)
        attention_scores_id = torch.matmul(query_layer_id, key_layer_id.transpose(-1, -2))
        attention_scores_id = attention_scores_id / math.sqrt(attention_head_size)
        attention_scores_id = attention_scores_id + attention_mask
        attention_probs_id = nn.Softmax(dim=-1)(attention_scores_id)
        attention_probs_id = self.dropout6(attention_probs_id)
        context_layer_id = torch.matmul(attention_probs_id, value_layer_id)
        context_layer_id = context_layer_id.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer_id.size()[:-2] + (self.emb_size,)
        sa_result_id = context_layer_id.view(*new_context_layer_shape)
        # Extract last hidden state
        item_pos = torch.tensor(range(1, seq_id.size()[1] + 1), device=device)
        item_pos = item_pos.unsqueeze(0).expand_as(seq_id[:, :, 0])
        item_pos = item_pos.type(torch.FloatTensor).to(device) * mask.squeeze(2)
        item_last_num = torch.max(item_pos, 1)[0].unsqueeze(1).expand_as(item_pos)
        last_pos_t = torch.where(item_pos - item_last_num >= 0,
                                 torch.tensor([1.0], device=device),
                                 torch.tensor([0.0], device=device))
        as_last_unit_id = last_pos_t.unsqueeze(2).expand_as(sa_result_id) * sa_result_id
        sess_id_emb = torch.sum(as_last_unit_id, 1)
        return sess_id_emb

    def _encode_mm_path_gated(self, seq_mm, session_len, mask, device):
        hs = torch.div(torch.sum(seq_mm, 1), session_len.type(torch.FloatTensor).to(device))
        seq_len = seq_mm.shape[1]
        hs = hs.unsqueeze(-2).repeat(1, seq_len, 1)
        nh = seq_mm
        nh = torch.sigmoid(self.glu1_mm(nh) + self.glu2_mm(hs))
        beta = self.w_2_mm(nh)
        beta = beta * mask
        sess_mm_emb = torch.sum(beta * seq_mm, 1)
        return sess_mm_emb

    def _encode_mm_path_standard(self, seq_mm, mask, device):
        """Multi-modal path: standard multi-head self-attention"""
        attention_mask = mask.permute(0, 2, 1).unsqueeze(1)
        attention_mask = (1.0 - attention_mask) * -10000.0
        mixed_query_layer_mm = self.query_mm(seq_mm)
        mixed_key_layer_mm = self.key_mm(seq_mm)
        mixed_value_layer_mm = self.value_mm(seq_mm)
        attention_head_size = int(self.emb_size / self.num_heads)
        query_layer_mm = self.transpose_for_scores(mixed_query_layer_mm, attention_head_size)
        key_layer_mm = self.transpose_for_scores(mixed_key_layer_mm, attention_head_size)
        value_layer_mm = self.transpose_for_scores(mixed_value_layer_mm, attention_head_size)
        attention_scores_mm = torch.matmul(query_layer_mm, key_layer_mm.transpose(-1, -2))
        attention_scores_mm = attention_scores_mm / math.sqrt(attention_head_size)
        attention_scores_mm = attention_scores_mm + attention_mask
        attention_probs_mm = nn.Softmax(dim=-1)(attention_scores_mm)
        attention_probs_mm = self.dropout6(attention_probs_mm)
        context_layer_mm = torch.matmul(attention_probs_mm, value_layer_mm)
        context_layer_mm = context_layer_mm.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer_mm.size()[:-2] + (self.emb_size,)
        sa_result_mm = context_layer_mm.view(*new_context_layer_shape)
        # Extract last hidden state
        item_pos = torch.tensor(range(1, seq_mm.size()[1] + 1), device=device)
        item_pos = item_pos.unsqueeze(0).expand_as(seq_mm[:, :, 0])
        item_pos = item_pos.type(torch.FloatTensor).to(device) * mask.squeeze(2)
        item_last_num = torch.max(item_pos, 1)[0].unsqueeze(1).expand_as(item_pos)
        last_pos_t = torch.where(item_pos - item_last_num >= 0,
                                 torch.tensor([1.0], device=device),
                                 torch.tensor([0.0], device=device))
        as_last_unit_mm = last_pos_t.unsqueeze(2).expand_as(sa_result_mm) * sa_result_mm
        sess_mm_emb = torch.sum(as_last_unit_mm, 1)
        return sess_mm_emb

    def transpose_for_scores(self, x, attention_head_size):
        new_x_shape = x.size()[:-1] + (self.num_heads, attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, session_item, session_len, mask):
        """Forward pass of MMID model"""
        # Get all embeddings
        id_emb = trans_to_cuda(self.embedding.weight)
        image_emb = self.image_embedding.weight
        text_emb = self.text_embedding.weight
        star_emb1 = self.star_emb1.weight
        star_emb2 = self.star_emb2.weight
        star_emb3 = self.star_emb3.weight
        star_emb4 = self.star_emb4.weight
        img_gen_emb = self.img_text_embedding.weight
        text_gen_emb = self.text_img_embedding.weight
        # Multi-modal fusion
        mm_emb_final = self.fusion_img_text(image_emb, text_emb, star_emb1, star_emb2, star_emb3, star_emb4)
        # HyperGraph propagation
        id_emb_global, mm_emb_global = self.HyperGraph(self.adjacency, id_emb, mm_emb_final)
        # Session encoding (dual-path)
        sess_id_emb, sess_mm_emb = self.generate_sess_emb(
            id_emb_global, mm_emb_global, session_item, session_len, mask)
        # Compute auxiliary losses only during training
        if self.training:
            # Pseudo-modal contrastive loss
            contrast_loss = self.pseudo_modal_contrastive(image_emb, text_emb, img_gen_emb, text_gen_emb)
            # ID co-occurrence loss
            cooccur_loss = self.id_cooccurrence_loss(id_emb_global, self.pos_item, self.neg_item, self.pos_weight)
            # Session-level contrastive loss (ID path vs MM path)
            sess_loss = self.sess_contrastive(sess_id_emb, sess_mm_emb)
            # Total auxiliary loss
            aux_loss = (self.lambda_contrast * contrast_loss
                        + self.lambda_cooccur * cooccur_loss
                        + self.lambda_sess * sess_loss)
        else:
            aux_loss = torch.tensor(0.0, device=id_emb.device)
        return id_emb_global, mm_emb_global, sess_id_emb, sess_mm_emb, aux_loss


def perform(model, i, data):
    """Perform forward pass for a batch"""
    tar, session_len, session_item, reversed_sess_item, mask = data.get_slice(i)
    session_item = trans_to_cuda(torch.Tensor(session_item).long())
    session_len = trans_to_cuda(torch.Tensor(session_len).long())
    tar = trans_to_cuda(torch.Tensor(tar).long())
    mask = trans_to_cuda(torch.Tensor(mask).long())
    id_emb, mm_emb, sess_id_emb, sess_mm_emb, aux_loss = model(session_item, session_len, mask)
    # Compute scores
    scores_id = torch.mm(sess_id_emb, torch.transpose(id_emb, 1, 0))
    scores_mm = torch.mm(sess_mm_emb, torch.transpose(mm_emb, 1, 0))
    scores = scores_id + scores_mm
    scores = trans_to_cuda(scores)
    return tar, scores, aux_loss


def train_test(model, train_data, test_data):
    """Training and testing loop"""
    print('start training: ', datetime.datetime.now())
    torch.autograd.set_detect_anomaly(True)
    total_loss = 0.0
    slices = train_data.generate_batch(model.batch_size)
    for i in slices:
        model.zero_grad()
        targets, scores, aux_loss = perform(model, i, train_data)
        loss = model.loss_function(scores + 1e-8, targets)
        loss = loss + aux_loss
        loss.backward()
        model.optimizer.step()
        total_loss += loss.item()  # Use .item() to avoid memory accumulation
    print('\tLoss:\t%.3f' % total_loss)
    # Evaluation
    top_K = [1, 5, 10, 20]
    metrics = {}
    for K in top_K:
        metrics['hit%d' % K] = []
        metrics['mrr%d' % K] = []
        metrics['ndcg%d' % K] = []
    print('start predicting: ', datetime.datetime.now())
    model.eval()
    slices = test_data.generate_batch(model.batch_size)
    with torch.no_grad():
        for i in slices:
            tar, scores, aux_loss = perform(model, i, test_data)
            scores = trans_to_cpu(scores).detach().numpy()
            index = np.argsort(-scores, 1)
            tar = trans_to_cpu(tar).detach().numpy()
            for K in top_K:
                for prediction, target in zip(index[:, :K], tar):
                    metrics['hit%d' % K].append(np.isin(target, prediction))
                    if len(np.where(prediction == target)[0]) == 0:
                        metrics['mrr%d' % K].append(0)
                        metrics['ndcg%d' % K].append(0)
                    else:
                        metrics['mrr%d' % K].append(1 / (np.where(prediction == target)[0][0] + 1))
                        metrics['ndcg%d' % K].append(1 / (np.log2(np.where(prediction == target)[0][0] + 2)))
    return metrics, total_loss