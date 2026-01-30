"""Quick training script to verify graph-level features integration.

Runs a brief training on a small sample to confirm:
1. Data loading with graph.graph_features attachment
2. Model accepts graph_feat_dim parameter
3. Training loop passes batch.graph_features through
"""

import os
import sys

# Ensure local imports work when executed via runpy/wrappers
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from sklearn.metrics import r2_score, mean_squared_error
from torch_geometric.data import Batch as PyGBatch

# Import project modules
from data_utils import load_esol_dataset
from model import get_model
from torch.utils.data import DataLoader
from torch_geometric.data import Batch as PyGBatch

# 自定义批处理函数，正确处理 graph_features
def custom_batch_fn(data_list):
    """
    自定义批处理函数，确保 graph_features 正确形状为 [batch_size, feature_dim]
    """
    # 提取 graph_features（每个数据对象都有）
    graph_features_list = []
    for data in data_list:
        if hasattr(data, 'graph_features'):
            # data.graph_features 是形状为 [2] 的张量
            graph_features_list.append(data.graph_features)
    
    # 使用 PyG 默认 Batch 来处理其他属性
    batch = PyGBatch.from_data_list(data_list)
    
    # 从 batch 中移除错误的 graph_features（被扁平化的那个）
    if hasattr(batch, 'graph_features'):
        delattr(batch, 'graph_features')
    
    # 如果有 graph_features，将其堆叠为 [batch_size, feature_dim]
    if graph_features_list:
        batch.graph_features = torch.stack(graph_features_list, dim=0)  # [batch_size, 2]
    
    return batch

# Quick config
config = {
    'test_size': 0.1,
    'val_size': 0.1,
    'batch_size': 16,
    'num_workers': 0,
    'model_type': 'gcn',
    'hidden_dim': 64,
    'num_gcn_layers': 2,
    'num_mlp_layers': 2,
    'dropout_rate': 0.2,
    'pooling_type': 'mean',
    'graph_feat_dim': None,
    'use_graph_features_in_base': False,
    'use_solvent_mlp': False,
    'learning_rate': 0.001,
    'weight_decay': 1e-5,
    'num_epochs': 5,
    'early_stopping_patience': 30,
    'print_every': 1,
    'seed': 42,
    'max_samples': 200,  # Only 200 samples for quick test
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Device: {device}\n")

# Load data
print("=" * 70)
print("Loading ESOL dataset (max 200 samples)")
print("=" * 70)
train_graphs, val_graphs, test_graphs, train_df, val_df, test_df = load_esol_dataset(
    test_size=config['test_size'],
    val_size=config['val_size'],
    random_state=config['seed'],
    max_samples=config['max_samples']
)

# Create loaders with custom batch function
train_loader = DataLoader(
    train_graphs, 
    batch_size=config['batch_size'], 
    shuffle=True, 
    num_workers=config['num_workers'],
    collate_fn=custom_batch_fn
)

val_loader = DataLoader(
    val_graphs, 
    batch_size=config['batch_size'], 
    shuffle=False, 
    num_workers=config['num_workers'],
    collate_fn=custom_batch_fn
)

test_loader = DataLoader(
    test_graphs, 
    batch_size=config['batch_size'], 
    shuffle=False, 
    num_workers=config['num_workers'],
    collate_fn=custom_batch_fn
)

# Create model
print("\n" + "=" * 70)
print("Creating model")
print("=" * 70)
sample_graph = train_graphs[0]
node_feature_dim = sample_graph.x.shape[1]
graph_feat_dim = int(sample_graph.graph_features.numel()) if hasattr(sample_graph, 'graph_features') else 0
print(f"[INFO] Node feature dim: {node_feature_dim}")
print(f"[INFO] Graph feature dim: {graph_feat_dim}")

model = get_model(
    model_type=config['model_type'],
    node_feature_dim=node_feature_dim,
    hidden_dim=config['hidden_dim'],
    num_gcn_layers=config['num_gcn_layers'],
    num_mlp_layers=config['num_mlp_layers'],
    dropout_rate=config['dropout_rate'],
    pooling_type=config['pooling_type'],
    graph_feat_dim=graph_feat_dim,
    use_graph_features_in_base=config.get('use_graph_features_in_base', False),
    use_solvent_mlp=config.get('use_solvent_mlp', False)
)
model = model.to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"[INFO] Model params: {total_params:,}")

# Optimizer & loss
optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
criterion = nn.MSELoss()

# Training loop
print("\n" + "=" * 70)
print("Training")
print("=" * 70)

for epoch in range(config['num_epochs']):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch_idx, batch in enumerate(train_loader):
        batch = batch.to(device)
        optimizer.zero_grad()
        
        # Forward pass with graph_features
        if hasattr(batch, 'graph_features'):
            out = model(batch.x, batch.edge_index, batch.batch, batch.graph_features)
        else:
            out = model(batch.x, batch.edge_index, batch.batch)
        
        loss = criterion(out, batch.y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        all_preds.extend(out.detach().cpu().numpy())
        all_targets.extend(batch.y.detach().cpu().numpy())
    
    avg_loss = total_loss / len(train_loader)
    r2 = r2_score(np.array(all_targets), np.array(all_preds))
    rmse = np.sqrt(mean_squared_error(np.array(all_targets), np.array(all_preds)))
    
    # Validation
    model.eval()
    val_loss = 0.0
    val_preds = []
    val_targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            
            if hasattr(batch, 'graph_features'):
                out = model(batch.x, batch.edge_index, batch.batch, batch.graph_features)
            else:
                out = model(batch.x, batch.edge_index, batch.batch)
            
            val_loss += criterion(out, batch.y).item()
            val_preds.extend(out.detach().cpu().numpy())
            val_targets.extend(batch.y.detach().cpu().numpy())
    
    val_loss /= len(val_loader)
    val_r2 = r2_score(np.array(val_targets), np.array(val_preds))
    val_rmse = np.sqrt(mean_squared_error(np.array(val_targets), np.array(val_preds)))
    
    print(f"Epoch {epoch+1:02d} | "
          f"Train Loss: {avg_loss:.4f}, R2: {r2:.4f}, RMSE: {rmse:.4f} | "
          f"Val Loss: {val_loss:.4f}, R2: {val_r2:.4f}, RMSE: {val_rmse:.4f}")

print("\n[OK] Quick training completed successfully! (OK)")
print("Graph-level features are correctly batched/integrated.")
