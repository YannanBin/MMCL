import os
import torch
import dgl
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch.nn as nn
import dgl.nn.pytorch

# === 补充你的 GIN、GNNModel、GraphDataset 定义 ===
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
        z_graph_proj = self.proj(z_graph)
        z_seq_proj = self.proj(z_seq)
        sim_matrix = self.sim(z_graph_proj, z_seq_proj)
        sim_matrix_t = sim_matrix.t()

        batch_size = z_graph.size(0)
        positive_sim_a2b = torch.diag(sim_matrix)
        negative_sim_a2b = sim_matrix.sum(dim=1) - positive_sim_a2b

        positive_sim_b2a = torch.diag(sim_matrix_t)
        negative_sim_b2a = sim_matrix_t.sum(dim=1) - positive_sim_b2a

        loss_a2b = -torch.log(positive_sim_a2b / (negative_sim_a2b + 1e-8)).mean()
        loss_b2a = -torch.log(positive_sim_b2a / (negative_sim_b2a + 1e-8)).mean()

        loss = self.lam * loss_a2b + (1 - self.lam) * loss_b2a
        loss = loss.sum() / batch_size
        return loss, z_graph_proj, z_seq_proj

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
        self.graph_projection = nn.Linear(2560, 1024)
        self.esm_projection = nn.Linear(2048, 1024)
        self.contrastive_module = Contrast(hidden_dim=contrast_hidden_dim, output_dim=contrast_output_dim, tau=tau, lam=lam)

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
        wildtype_h = self.comp(wildtype_seq)
        gcn_h = self.gcn(g, wildtype_h)

        with g.local_scope():
            g.ndata['h'] = gcn_h
            hg = dgl.readout_nodes(g, 'h', op='mean')

        hg = self.graph_projection(hg)
        esm_feature = self.esm_projection(esm_feature)

        # 注意！推理阶段不需要计算对比loss，只要用投影后的特征
        hg_proj = self.contrastive_module.proj(hg)
        esm_proj = self.contrastive_module.proj(esm_feature)

        combined_features = torch.cat([hg_proj, esm_proj], dim=-1)
        pred = self.classifier(combined_features)
        return pred


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, dir_path, indexes=None, add_self_loop=False):
        super(GraphDataset, self).__init__()
        self.dir_path = dir_path
        self.graphs, _ = dgl.load_graphs(self.dir_path + '/dgl_graph.bin')
        self.df = pd.read_csv('amp_uniprot_index.csv', index_col=0)
        self.add_self_loop = add_self_loop
        self.uni_to_index = {uni: idx for idx, uni in enumerate(self.df['sequence'])}
        if indexes is None:
            self.indexes = self.df.index
        else:
            self.indexes = indexes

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

        esm_feature_path = f"amp_uniprot_esm_mamba_features/{row.sequence}.csv"
        esm_feature = pd.read_csv(esm_feature_path, header=None).values.squeeze()
        esm_feature = torch.from_numpy(esm_feature).float()
        
        label = row['label'] if 'label' in row else 0
        return graph, label, esm_feature, idx

    def __len__(self):
        return len(self.indexes)

# ==== 推理主程序 ====

def predict_unknown():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_path = '/user/data1/wangziheng/jiegou/aop/aopoutput_end/best_model3.pth'  # <<< 指定你想用哪个best_model.pth，比如best_model0.pth
    graph_dir = '/user/data1/wangziheng/jiegou/aop/amp_uniprot_graphdata'          # <<< 未知序列所在图文件夹
    output_csv = 'aop_uniprot_jieguo.csv'  # 输出结果
    feature_dim = 1833  # <<< wildtype_seq的特征维度，改成你的实际值
    hidden_dim = 512

    # 加载模型
    model = GNNModel(feature_dim, hidden_dim, dropout_rate=0.5, contrast_hidden_dim=1024, contrast_output_dim=512, tau=0.8, lam=0.5)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # 加载未知数据集
    dataset = GraphDataset(graph_dir)
    dataloader = dgl.dataloading.GraphDataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)

    preds = []
    indexes = []

    with torch.no_grad():
        for graph, _, esm_feature, idx in tqdm(dataloader):
            graph = graph.to(device)
            esm_feature = esm_feature.to(device)
            wildtype_seq = graph.ndata['wildtype_seq']
            pred = model(graph, wildtype_seq, esm_feature)
            pred = pred.squeeze(1)
            preds.extend(pred.cpu().numpy())
            indexes.extend(idx.numpy())

    # 生成完整预测表
    pred_df = pd.DataFrame({'Index': indexes, 'Predicted_Probability': preds})
    pred_df = pred_df.sort_values(by='Predicted_Probability', ascending=False)

    # 筛选概率大于0.5的
    filtered_pred_df = pred_df[pred_df['Predicted_Probability'] > 0]

    # 用 amp.csv 中的 Index → sequence 映射替换
    meta_df = pd.read_csv('amp_uniprot_index.csv', index_col=0)
    filtered_pred_df['sequence'] = filtered_pred_df['Index'].apply(lambda idx: meta_df.loc[idx, 'sequence'])

    # 重新排列列顺序：sequence 放在前面
    filtered_pred_df = filtered_pred_df[['sequence', 'Predicted_Probability']]

    # 保存结果
    filtered_pred_df.to_csv(output_csv, index=False)
    print(f"筛选后（概率>0）的未知肽序列（含序列名）已保存到: {output_csv}")


if __name__ == "__main__":
    predict_unknown()
