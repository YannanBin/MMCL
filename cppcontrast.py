import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
import torch
import dgl
import time
import torch.nn as nn
from tqdm import tqdm
import random
import gc
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.metrics import accuracy_score , confusion_matrix
from sklearn.metrics import roc_auc_score, average_precision_score
import csv
from torch.utils.tensorboard import SummaryWriter
import dgl.nn
import dgl.nn.pytorch
class Contrast(nn.Module):
    def __init__(self, hidden_dim, output_dim, tau, lam):
        super(Contrast, self).__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, output_dim)
        )
        self.tau = tau
        self.lam = lam
        for model in self.proj:
            if isinstance(model, nn.Linear):
                nn.init.xavier_normal_(model.weight, gain=1.414)

    def sim(self, z1, z2):
        z1_norm = torch.norm(z1, dim=-1, keepdim=True)
        z2_norm = torch.norm(z2, dim=-1, keepdim=True)
        z1_norm = z1_norm + 1e-8
        z2_norm = z2_norm + 1e-8
        dot_numerator = torch.mm(z1, z2.t())
        dot_denominator = torch.mm(z1_norm, z2_norm.t())
        sim_matrix = torch.exp(dot_numerator / dot_denominator / self.tau)
        return sim_matrix

    def forward(self, z_graph, z_seq):
        # 投影到对比学习空间
        z_graph_proj = self.proj(z_graph)
        z_seq_proj = self.proj(z_seq)

        # 计算相似性矩阵
        sim_matrix = self.sim(z_graph_proj, z_seq_proj)
        sim_matrix_t = sim_matrix.t()

        # 计算正样本和负样本相似性
        batch_size = z_graph.size(0)
        positive_sim_a2b = torch.diag(sim_matrix)  # graph -> seq 的正样本
        negative_sim_a2b = sim_matrix.sum(dim=1) - positive_sim_a2b

        positive_sim_b2a = torch.diag(sim_matrix_t)  # seq -> graph 的正样本
        negative_sim_b2a = sim_matrix_t.sum(dim=1) - positive_sim_b2a

        # 计算两个方向的损失
        loss_a2b = -torch.log(positive_sim_a2b / (negative_sim_a2b + 1e-8)).mean()
        loss_b2a = -torch.log(positive_sim_b2a / (negative_sim_b2a + 1e-8)).mean()

        # 合并损失
        loss = self.lam * loss_a2b + (1 - self.lam) * loss_b2a
        loss = loss.sum() / batch_size  # 或者直接使用框架提供的自动平均功能
        return loss,z_graph_proj, z_seq_proj
class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, dir_path, indexes=None, add_self_loop=False):
        super(GraphDataset, self).__init__()
        self.dir_path = dir_path
        self.graphs, _ = dgl.load_graphs(self.dir_path + '/dgl_graph.bin')
        self.df = pd.read_csv('aop_index.csv', index_col=0)
        self.add_self_loop = add_self_loop
        self.uni_to_index = {uni: idx for idx, uni in enumerate(self.df['sequence'])}
        if indexes is None:
            self.indexes = self.df.index
        else:
            self.indexes = indexes

        # Print summary for debugging
        print(f"Loaded {len(self.graphs)} graphs from {self.dir_path}/dgl_graph.bin")
        print(f"Total sequences in dataset: {len(self.df)}")
        print(f"Unique sequences mapped: {len(self.uni_to_index)}")

    def __getitem__(self, i):
        idx = self.indexes[i]
        row = self.df.loc[idx]
        uni_id = row['sequence']
        graph_index = self.uni_to_index[uni_id]
        graph = self.graphs[graph_index].clone()
        if self.add_self_loop:
            graph = dgl.add_self_loop(graph)

        wildtype_feature = np.load(self.dir_path + '/' + row.sequence + '.npz')
        wildtype_seq = wildtype_feature['wildtype_seq']
        graph.ndata['wildtype_seq'] = torch.from_numpy(wildtype_seq)

        # 加载 esm 特征
        esm_feature_path = f"esm_mamba_features/{row.sequence}.csv"
        esm_feature = pd.read_csv(esm_feature_path, header=None).values.squeeze()
        esm_feature = torch.from_numpy(esm_feature).float()
        label = row['label']
        return graph, label,esm_feature, idx
    def __len__(self):
        return len(self.indexes)
class GIN(torch.nn.Module):
    def __init__(self, in_dim, layer_num=4):
        super(GIN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.activations = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        for i in range(layer_num):
            self.convs.append(
                dgl.nn.pytorch.GINConv(torch.nn.Sequential(
                    torch.nn.Linear(in_dim, in_dim, bias=False),
                    torch.nn.BatchNorm1d(in_dim),
                    torch.nn.LeakyReLU(),
                    torch.nn.Linear(in_dim, in_dim, bias=False),
                ), learn_eps=False))
            self.activations.append(torch.nn.LeakyReLU())
            self.batch_norms.append(torch.nn.BatchNorm1d(in_dim))
        self.layer_num = layer_num
        self.out_dim = in_dim * (layer_num+1)
    def forward(self, g, h):
        hs = [h]
        for conv, batch_norm, act in zip(self.convs, self.batch_norms, self.activations):
            h = conv(g, h)
            h = batch_norm(h)
            h = act(h)
            hs.append(h)
        return torch.cat(hs, dim=-1)   
class GNNModel(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, dropout_rate=0.5, contrast_hidden_dim=1024, contrast_output_dim=512, tau=0.1, lam=0.5):
        super(GNNModel, self).__init__()
        self.comp = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.LeakyReLU()
        )
        self.gcn = GIN(hidden_dim)
        # 投影层，将图特征从 2560 投影到 1024
        self.graph_projection = nn.Linear(2560, 1024)
        self.esm_projection = nn.Linear(2048, 1024)
        self.contrastive_module = Contrast(hidden_dim=contrast_hidden_dim, output_dim=contrast_output_dim, tau=tau, lam=lam)

        # 分类器模块
        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(1024, 512),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(512, 128),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(128, 64),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(64, 1),
            torch.nn.Sigmoid(),
        )

    def forward(self, g, wildtype_seq, esm_feature):
        # 1. 提取图结构特征
        wildtype_h = self.comp(wildtype_seq)
        gcn_h = self.gcn(g, wildtype_h)

        with g.local_scope():
            g.ndata['h'] = gcn_h
            hg = dgl.readout_nodes(g, 'h', op='mean')  # 图特征汇聚
        # 投影图特征到 1024
        hg = self.graph_projection(hg)
        esm_feature = self.esm_projection(esm_feature)
        # print(hg.shape)
        # print(esm_feature.shape)
        contrastive_loss, hg_proj, esm_proj = self.contrastive_module(hg, esm_feature)
        # print(contrastive_loss)
        combined_features = torch.cat([hg_proj, esm_proj], dim=-1)
        pred = self.classifier(combined_features)
        # print(pred.shape)
        return pred, contrastive_loss
def calc_metrics(y_pred, y_true):
    y_pred_labels = (y_pred > 0.5).long()
    accuracy = accuracy_score(y_true, y_pred_labels)
    f1 = f1_score(y_true, y_pred_labels)
    mcc = matthews_corrcoef(y_true, y_pred_labels)
    return accuracy, f1, mcc
def some_function():
    local_var = 10
    a = 20
    for name in dir():
        if not name.startswith('__'):
            print(name, '=', eval(name))
def one_fold(train_indexes, val_indexes, filename, model_output_dir, device, cv_num=0):
    writer_log = SummaryWriter(f'{model_output_dir}/CV_{cv_num}')
    print(f'CV{cv_num}==================================')
    seed = 7
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    dgl.seed(seed)
    lambda_contrast = 0.5
    device = device
    hidden_dim = 512  
    epochs = 500
    batch_size = 256  
    lr = 1e-4
    weight_decay = 1e-2
    total_train_loss = 0
    total_val_loss = 0
    patience = 50
    min_val_loss = 1e5
    min_not_update_count = 0 
    best_mcc = 0
    criterion = torch.nn.BCELoss(reduction='mean')
    train_dataset = GraphDataset('graph_data', train_indexes)
    train_dataloader = dgl.dataloading.GraphDataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    val_dataset = GraphDataset('graph_data', val_indexes)
    val_dataloader = dgl.dataloading.GraphDataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    graph, esm_feature, label, original_index = next(iter(train_dataloader))
    feature_dim = graph.ndata['wildtype_seq'].shape[-1]
    print(feature_dim)
    model = GNNModel(feature_dim, hidden_dim,dropout_rate=0.5, contrast_hidden_dim=1024, contrast_output_dim=512, tau=0.8, lam=0.5).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    st = time.time()

    print("start")
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0  
        count = 0
        for graph, label, esm_feature,original_index in tqdm(train_dataloader, leave=True):
            if random.random() < 1:  
                n_nodes_to_drop = random.randint(1, max(1, graph.num_nodes() // 10))  
                nodes_to_drop = np.random.choice(graph.nodes(), n_nodes_to_drop, replace=False)
                graph = dgl.remove_nodes(graph, nodes_to_drop)
            graph = graph.to(device)
            esm_feature = esm_feature.to(device)
            label = label.float().to(device).unsqueeze(1)
            wildtype_seq = graph.ndata['wildtype_seq']
            pred_labels, contrastive_loss = model(graph, wildtype_seq,esm_feature)
            pred_labels = pred_labels.squeeze(1)  
            label = label.squeeze(1) 
            classification_loss = criterion(pred_labels, label)
            # 总损失 = 分类损失 + 对比学习损失
            loss = (1-lambda_contrast)*classification_loss + lambda_contrast * contrastive_loss
            writer_log.add_scalar('Loss/train', loss.item(), epoch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            count += 1  
            total_train_loss += loss.item()  
        avg_train_loss = total_train_loss / count 
        count = 0
        total_val_loss = 0
        model.eval()
        y_pred, y_true = [], []
        scheduler.step()
        with torch.no_grad():
            for graph, labels, esm_feature, original_index in tqdm(val_dataloader, leave=True):
                graph = graph.to(device)
                esm_feature = esm_feature.to(device)
                labels = labels.float().to(device)
                wildtype_seq = graph.ndata['wildtype_seq']
                pred_labels, contrastive_loss = model(graph, wildtype_seq,esm_feature)
                # 只对预测结果调用 .squeeze(1)
                pred_labels = pred_labels.squeeze(1)
                classification_loss = criterion(pred_labels, labels)
                count += 1
                loss = classification_loss
                total_val_loss += loss.item() 
                y_pred.extend(pred_labels.cpu().numpy())
                y_true.extend(labels.cpu().numpy())
                writer_log.add_scalar('Loss/val', loss.item(), epoch)

        y_true_array = np.array(y_true)
        y_pred_array = np.array(y_pred)


        auROC = roc_auc_score(y_true_array, y_pred_array)
        auPRC = average_precision_score(y_true_array, y_pred_array)

        threshold = 0.5
        y_pred_binary = (y_pred_array > threshold).astype(np.int32)
        tn, fp, fn, tp = confusion_matrix(y_true_array, y_pred_binary).ravel()

        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        fdr = fp / (tp + fp)  

        print(f'cv_num {cv_num}: auROC: {auROC}, auPRC: {auPRC}, Sensitivity: {sensitivity}, Specificity: {specificity}, FDR: {fdr}')

        spent_time = time.time() - st
        avg_val_loss = total_val_loss / count
        accuracy, f1, mcc = calc_metrics(torch.tensor(y_pred), torch.tensor(y_true))
        print(f'time: {np.around(spent_time/60, decimals=2)}min  Accuracy: {accuracy}, F1: {f1}, MCC: {mcc}')
        print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')

        writer_log.add_scalar('Accuracy/val', accuracy, epoch)
        writer_log.add_scalar('F1_Score/val', f1, epoch)
        writer_log.add_scalar('MCC/val', mcc, epoch)
        writer_log.add_scalar('AUROC/val', auROC, epoch)
        writer_log.add_scalar('AUPRC/val', auPRC, epoch)
        writer_log.add_scalar('Sensitivity/val', sensitivity, epoch)
        writer_log.add_scalar('Specificity/val', specificity, epoch)
        writer_log.add_scalar('FDR/val', fdr, epoch)

        with open(filename, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([cv_num, epoch, auROC, auPRC, accuracy, f1, mcc, avg_train_loss, avg_val_loss, sensitivity, specificity, fdr])

        if best_mcc <= mcc:
            best_mcc = mcc
            min_not_update_count = 0
            best_results = [auROC, auPRC, accuracy, f1, mcc, avg_train_loss, avg_val_loss, sensitivity, specificity, fdr]
            torch.save(model.state_dict(), f'{model_output_dir}/best_model{cv_num}.pth')
        else:
            min_not_update_count += 1
        if min_not_update_count > patience:
            print('Early stopping!')
            break
        # if spent_time > 6000:
        #     print('timeover')
        #     break
    writer_log.close()
    print(f'CV{cv_num} finish! min_val_loss={best_mcc}')
    return best_results


def run():
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(device)
    df = pd.read_csv('aop_index.csv', index_col=0)
    labels = df['label'].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)  
    model_output_dir = 'aopoutput_end'  
    os.makedirs(model_output_dir, exist_ok=True)  
    initial_time = time.strftime("%Y%m%d-%H%M%S")
    filename = f"{model_output_dir}/training_log_{initial_time}.csv"

    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['CV', 'Epoch', 'AUROC', 'AUPRC', 'Accuracy', 'F1', 'MCC', 'Train Loss', 'Val Loss','SN','SP',"FDR"])
    results = []
    for cv_num, (train_idx, val_idx) in enumerate(skf.split(df, labels)):
        train_indexes = df.iloc[train_idx].index
        val_indexes = df.iloc[val_idx].index
        # 在每一折训练完成后，从 one_fold 返回最佳结果
        best_results = one_fold(train_indexes, val_indexes, filename, model_output_dir, device, cv_num)
        results.append(best_results)
        gc.collect()
    # 计算每个指标的平均值
    results = np.array(results)
    mean_results = results.mean(axis=0)
    # 输出平均值
    print("\nAverage Results across all folds:")
    print(f"AUROC: {mean_results[0]:.4f}, AUPRC: {mean_results[1]:.4f}, Accuracy: {mean_results[2]:.4f}, "
        f"F1: {mean_results[3]:.4f}, MCC: {mean_results[4]:.4f}")
    print(f"Train Loss: {mean_results[5]:.4f}, Val Loss: {mean_results[6]:.4f}, "
        f"Sensitivity (SN): {mean_results[7]:.4f}, Specificity (SP): {mean_results[8]:.4f}, FDR: {mean_results[9]:.4f}")
    final_time = time.strftime("%Y%m%d-%H%M%S")
    final_filename = f"final_training_log_{final_time}.csv"
    os.rename(filename, final_filename)
    print(f"Training complete. Results saved to {final_filename}")
    some_function()

if __name__ == "__main__":
    run()