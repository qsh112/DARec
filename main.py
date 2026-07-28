import argparse
import pickle
import time
from util import Data, split_validation, init_seed
from model import *
import os


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='Sports_and_Outdoors', 
                    help='dataset name: Cell_Phones_and_Accessories/Grocery_and_Gourmet_Food/Sports_and_Outdoors')
parser.add_argument('--epoch', type=int, default=30, help='number of epochs to train for')
parser.add_argument('--batchSize', type=int, default=100, help='input batch size')
parser.add_argument('--embSize', type=int, default=100, help='ID embedding size')
parser.add_argument('--imgEmbSize', type=int, default=64, help='image embedding size')
parser.add_argument('--textEmbSize', type=int, default=64, help='text embedding size')
parser.add_argument('--featureEmbSize', type=int, default=64, help='feature embedding size')
parser.add_argument('--co_layer', type=int, default=1, help='number of co-occurrence graph layers')
parser.add_argument('--transformer_layer', type=int, default=6, help='number of transformer layers')
parser.add_argument('--num_heads', type=int, default=4, help='number of attention heads')
parser.add_argument('--feature_num', type=int, default=4, help='number of generated features')
parser.add_argument('--l2', type=float, default=1e-5, help='l2 penalty')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--num_negatives', type=int, default=100, help='number of negatives')
parser.add_argument('--lambda_contrast', type=float, default=0.01, help='pseudo-modal contrastive loss weight')
parser.add_argument('--lambda_cooccur', type=float, default=0.001, help='co-occurrence loss weight')
parser.add_argument('--lambda_sess', type=float, default=0.01, help='session-level contrastive loss weight')
parser.add_argument('--use_gated_mm', action='store_true', help='use gated attention for multi-modal path')
parser.add_argument('--sess_contrast_uniform', action='store_true',
                    help='use uniform weights in session-level contrastive loss for MMID-sc-uni')
parser.add_argument('--single_path_hyper', action='store_true',
                    help='run hypergraph convolution on ID path only for ablation')
parser.add_argument('--min_sess_len', type=int, default=1, help='minimum session length filter (1=no filter)')

opt = parser.parse_args()
print(opt)

# Set device
if torch.cuda.is_available():
    torch.cuda.set_device(0)
    print("Using GPU")
else:
    print("Using CPU")


def main():
    # Load data
    train_data = pickle.load(open('./datasets/' + opt.dataset + '/train.txt', 'rb'))
    test_data = pickle.load(open('./datasets/' + opt.dataset + '/test.txt', 'rb'))
    
    # Set random seed
    # init_seed(2024, True)
    
    # Dataset-specific parameters
    if opt.dataset == 'Cell_Phones_and_Accessories':
        n_node = 8614
    elif opt.dataset == 'Grocery_and_Gourmet_Food':
        n_node = 11638
    elif opt.dataset == 'Sports_and_Outdoors':
        n_node = 18796
    else:
        print("Unknown dataset")
        return
    
    # Prepare data
    if opt.min_sess_len > 1:
        def filter_by_length(data, min_len):
            sessions, adj, labels = data[0], data[1], data[2]
            keep = [i for i, s in enumerate(sessions)
                    if len([x for x in s if x != 0]) >= min_len]
            filtered_sessions = [sessions[i] for i in keep]
            filtered_labels   = [labels[i]   for i in keep]
            print(f'Filter len>={min_len}: {len(keep)}/{len(sessions)} sessions kept')
            return (filtered_sessions, adj, filtered_labels)
        train_data = filter_by_length(train_data, opt.min_sess_len)
        test_data  = filter_by_length(test_data,  opt.min_sess_len)

    train_data = Data(train_data, shuffle=True, n_node=n_node)
    test_data = Data(test_data, shuffle=False, n_node=n_node)
    
    # Initialize model
    model = trans_to_cuda(MMID(
        adjacency=train_data.adjacency,
        n_node=n_node,
        lr=opt.lr,
        co_layers=opt.co_layer,
        l2=opt.l2,
        lambda_contrast=opt.lambda_contrast,
        lambda_cooccur=opt.lambda_cooccur,
        dataset=opt.dataset,
        num_heads=opt.num_heads,
        emb_size=opt.embSize,
        img_emb_size=opt.imgEmbSize,
        text_emb_size=opt.textEmbSize,
        feature_emb_size=opt.featureEmbSize,
        batch_size=opt.batchSize,
        num_negatives=opt.num_negatives,
        transformer_layers=opt.transformer_layer,
        feature_num=opt.feature_num,
        use_gated_mm=opt.use_gated_mm,
        single_path_hyper=opt.single_path_hyper,
        lambda_sess=opt.lambda_sess,
        sess_contrast_uniform=opt.sess_contrast_uniform
    ))
    
    # Learning rate scheduler (StepLR: reduce lr every 5 epochs)
    scheduler = torch.optim.lr_scheduler.StepLR(
        model.optimizer, 
        step_size=5,      # Reduce lr every 5 epochs
        gamma=0.5         # Multiply lr by 0.5
    )
    
    # Track best results
    top_K = [1, 5, 10, 20]
    best_results = {}
    for K in top_K:
        best_results['epoch%d' % K] = [0, 0, 0]
        best_results['metric%d' % K] = [0, 0, 0]
    
    # Training loop
    for epoch in range(opt.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)
        print('Current learning rate: %.6f' % scheduler.get_last_lr()[0])
        metrics, total_loss = train_test(model, train_data, test_data)
        
        # Update learning rate
        scheduler.step()
        
        # Calculate metrics
        for K in top_K:
            metrics['hit%d' % K] = np.mean(metrics['hit%d' % K]) * 100
            metrics['mrr%d' % K] = np.mean(metrics['mrr%d' % K]) * 100
            metrics['ndcg%d' % K] = np.mean(metrics['ndcg%d' % K]) * 100
            
            if best_results['metric%d' % K][0] < metrics['hit%d' % K]:
                best_results['metric%d' % K][0] = metrics['hit%d' % K]
                best_results['epoch%d' % K][0] = epoch
            if best_results['metric%d' % K][1] < metrics['mrr%d' % K]:
                best_results['metric%d' % K][1] = metrics['mrr%d' % K]
                best_results['epoch%d' % K][1] = epoch
            if best_results['metric%d' % K][2] < metrics['ndcg%d' % K]:
                best_results['metric%d' % K][2] = metrics['ndcg%d' % K]
                best_results['epoch%d' % K][2] = epoch
        
        print(metrics)
        print('P@1\tP@5\tM@5\tN@5\tP@10\tM@10\tN@10\tP@20\tM@20\tN@20\t')
        print("%.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f\t %.2f" % (
            best_results['metric1'][0], best_results['metric5'][0], best_results['metric5'][1],
            best_results['metric5'][2], best_results['metric10'][0], best_results['metric10'][1],
            best_results['metric10'][2], best_results['metric20'][0], best_results['metric20'][1],
            best_results['metric20'][2]))
        print("%d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d\t %d" % (
            best_results['epoch1'][0], best_results['epoch5'][0], best_results['epoch5'][1],
            best_results['epoch5'][2], best_results['epoch10'][0], best_results['epoch10'][1],
            best_results['epoch10'][2], best_results['epoch20'][0], best_results['epoch20'][1],
            best_results['epoch20'][2]))


if __name__ == '__main__':
    main()
