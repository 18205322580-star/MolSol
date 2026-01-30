"""
【化学背景解释】
本模块实现GNN模型的训练流程，将化学直觉转化为可学习的模型参数。

【训练过程的化学直觉】

想象你是一位经验丰富的化学家，通过观察数千个分子的结构和溶解度，
逐渐总结出规律：
- "这个分子有很多-OH基团，应该很易溶"
- "这个大芳香环系统可能是疏水的"
- "这个分子既亲水又疏水，溶解度可能中等"

GNN的训练过程就是在模拟这种"经验积累"：

1. 前向传播（Forward）：
   模型"观察"一个分子的结构，基于当前的知识（参数）预测溶解度
   
2. 计算损失（Loss）：
   比较预测值与真实值的差距
   化学意义："我的预测与实验值差了多少？"
   
3. 反向传播（Backward）：
   计算每个参数对预测误差的贡献（梯度）
   化学意义："哪些'化学经验'需要调整？"
   
4. 参数更新（Optimizer Step）：
   根据梯度调整模型参数，使下次预测更准确
   化学意义："更新我的化学直觉"

【早停机制（Early Stopping）】

就像学生做题：
- 训练集 = 练习题（反复做来提高）
- 验证集 = 模拟考试（检验真实水平）
- 测试集 = 最终考试（完全没见过的题）

如果模拟考试成绩开始下降，说明"过拟合"了：
- 模型记住了练习题的具体答案，而不是学习通用规律
- 就像学生背下了所有练习题的答案，但遇到新题就不会

早停机制：当验证集性能连续多轮不提升时，停止训练，
保存验证集表现最好的模型。

【评估指标】

1. R²（决定系数）：
   - 范围：(-∞, 1]，越接近1越好
   - 含义：模型解释了目标变量多少比例的方差
   - R² = 0.8 表示模型解释了80%的溶解度变化
   - 化学意义：模型的"解释力"有多强

2. RMSE（均方根误差）：
   - 单位：与目标变量相同（这里是logS）
   - 含义：预测值与真实值的平均偏差
   - RMSE = 0.5 表示平均偏差约0.5 logS单位
   - 化学意义：预测的"精确度"
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import json
import time
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.metrics import r2_score, mean_squared_error
from tqdm import tqdm

# 导入自定义模块
from data_utils import load_esol_dataset, load_combined_dataset, create_data_loaders
from model import get_model
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.loader import DataLoader as PyGDataLoader

# 自定义批处理函数，确保 graph_features 正确形状为 [batch_size, feature_dim]
def custom_batch_fn(data_list):
    graph_features_list = []
    for data in data_list:
        if hasattr(data, 'graph_features'):
            graph_features_list.append(data.graph_features)
    batch = PyGBatch.from_data_list(data_list)
    if hasattr(batch, 'graph_features'):
        delattr(batch, 'graph_features')
    if graph_features_list:
        batch.graph_features = torch.stack(graph_features_list, dim=0)
    return batch


# ============================================================================
# 第一部分：评估指标计算
# ============================================================================

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    计算回归任务的评估指标
    
    Args:
        y_true: 真实值数组
        y_pred: 预测值数组
    
    Returns:
        包含R²和RMSE的字典
    """
    # R²分数：衡量模型解释数据方差的能力
    # R² = 1 - SS_res/SS_tot
    # SS_res: 残差平方和（预测误差）
    # SS_tot: 总平方和（数据本身的方差）
    r2 = r2_score(y_true, y_pred)
    
    # RMSE：均方根误差
    # RMSE = sqrt(mean((y_true - y_pred)^2))
    # 对异常值敏感，惩罚大误差
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAE：平均绝对误差（辅助指标）
    # MAE = mean(|y_true - y_pred|)
    # 更鲁棒，不受异常值影响
    mae = np.mean(np.abs(y_true - y_pred))
    
    return {
        'r2': r2,
        'rmse': rmse,
        'mae': mae
    }


# ============================================================================
# 第二部分：训练一个Epoch
# ============================================================================

def train_epoch(model: nn.Module, 
                train_loader: torch.utils.data.DataLoader,
                optimizer: optim.Optimizer,
                criterion: nn.Module,
                device: torch.device) -> Tuple[float, Dict[str, float]]:
    """
    训练一个Epoch
    
    【流程】
    1. 将模型设为训练模式（启用Dropout和BatchNorm的训练行为）
    2. 遍历训练集的每个batch
    3. 对每个batch：前向传播 → 计算损失 → 反向传播 → 更新参数
    4. 记录平均损失和评估指标
    
    Args:
        model: GNN模型
        train_loader: 训练数据加载器
        optimizer: 优化器（Adam等）
        criterion: 损失函数（MSELoss等）
        device: 计算设备（CPU或GPU）
    
    Returns:
        (平均损失, 评估指标字典)
    """
    # 设置模型为训练模式
    # 这会启用Dropout（随机丢弃神经元）和BatchNorm的训练统计
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    # 使用tqdm显示进度条
    # 化学家的视角："正在学习第N批分子的经验..."
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for batch_idx, batch in enumerate(pbar):
        # 将数据移动到指定设备（GPU/CPU）
        batch = batch.to(device)
        
        # ==================== 清零梯度 ====================
        # 每次迭代前必须清零，否则梯度会累积
        optimizer.zero_grad()
        
        # ==================== 前向传播 ====================
        # 模型"观察"分子结构，输出溶解度预测
        if hasattr(batch, 'graph_features'):
            out = model(batch.x, batch.edge_index, batch.batch, graph_features=batch.graph_features, edge_attr=getattr(batch, 'edge_attr', None))
        else:
            out = model(batch.x, batch.edge_index, batch.batch, edge_attr=getattr(batch, 'edge_attr', None))
        
        # ==================== 计算损失 ====================
        # MSELoss：均方误差，回归任务的标准选择
        # loss = mean((prediction - target)^2)
        # 平方操作会放大大的误差，使模型更关注预测偏差大的样本
        loss = criterion(out, batch.y)
        
        # ==================== 反向传播 ====================
        # 计算损失对每个参数的梯度（即参数应该如何调整以减少损失）
        # 这是自动微分的核心，PyTorch会自动计算
        loss.backward()
        
        # ==================== 参数更新 ====================
        # 根据梯度和学习率更新模型参数
        # 化学家的视角："根据这次预测的误差，调整我的化学经验"
        optimizer.step()
        
        # ==================== 记录统计信息 ====================
        total_loss += loss.item()
        
        # 收集预测值和真实值，用于计算评估指标
        # .detach()：从计算图中分离，避免内存泄漏
        # .cpu()：移回CPU（如果之前在GPU上）
        # .numpy()：转换为numpy数组
        all_preds.extend(out.detach().cpu().numpy())
        all_targets.extend(batch.y.detach().cpu().numpy())
        
        # 更新进度条显示
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # 计算平均损失
    avg_loss = total_loss / len(train_loader)
    
    # 计算评估指标
    metrics = calculate_metrics(np.array(all_targets), np.array(all_preds))
    metrics['loss'] = avg_loss
    
    return avg_loss, metrics


# ============================================================================
# 第三部分：验证/测试
# ============================================================================

def evaluate(model: nn.Module,
             data_loader: torch.utils.data.DataLoader,
             criterion: nn.Module,
             device: torch.device) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """
    评估模型（验证或测试）
    
    【与训练的区别】
    1. 不计算梯度（torch.no_grad()），节省内存和计算
    2. 不更新模型参数
    3. 关闭Dropout（使用所有神经元）
    4. BatchNorm使用训练时统计的均值和方差
    
    Args:
        model: GNN模型
        data_loader: 数据加载器
        criterion: 损失函数
        device: 计算设备
    
    Returns:
        (平均损失, 评估指标字典, 所有预测值, 所有真实值)
    """
    # 设置模型为评估模式
    # 这会关闭Dropout，BatchNorm使用固定统计
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    # 不计算梯度，节省内存和加速
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating", leave=False):
            batch = batch.to(device)

            # 前向传播（与训练相同）
            if hasattr(batch, 'graph_features'):
                out = model(batch.x, batch.edge_index, batch.batch, graph_features=batch.graph_features, edge_attr=getattr(batch, 'edge_attr', None))
            else:
                out = model(batch.x, batch.edge_index, batch.batch, edge_attr=getattr(batch, 'edge_attr', None))
            
            # 计算损失
            loss = criterion(out, batch.y)
            total_loss += loss.item()
            
            # 收集预测值和真实值
            all_preds.extend(out.detach().cpu().numpy())
            all_targets.extend(batch.y.detach().cpu().numpy())
    
    # 计算平均损失和评估指标
    avg_loss = total_loss / len(data_loader)
    metrics = calculate_metrics(np.array(all_targets), np.array(all_preds))
    metrics['loss'] = avg_loss
    
    return avg_loss, metrics, np.array(all_preds), np.array(all_targets)


# ============================================================================
# 第四部分：早停机制
# ============================================================================

class EarlyStopping:
    """
    早停机制：防止过拟合，保存最佳模型
    
    【工作原理】
    1. 监控验证集的某个指标（如R²或损失）
    2. 如果指标连续多轮（patience）没有改善，停止训练
    3. 保存验证集表现最好的模型
    
    【为什么要早停？】
    在分子性质预测中，模型可能会"记住"训练集中的特定分子模式，
    而不是学习通用的化学规律。早停确保我们保留泛化能力最强的模型。
    
    类比：就像学生不应该过度刷同一套题，而应该保持对新题的适应能力。
    """
    
    def __init__(self, patience: int = 20, min_delta: float = 0.0, 
                 mode: str = 'max', verbose: bool = True):
        """
        初始化早停器
        
        Args:
            patience: 容忍多少轮没有改善（耐心值）
            min_delta: 改善的最小阈值（小于此值视为无改善）
            mode: 'max'（指标越大越好，如R²）或'min'（指标越小越好，如loss）
            verbose: 是否打印日志
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        # 根据mode确定比较函数
        if mode == 'max':
            # 对于R²，越大越好
            self.is_better = lambda new, best: new > best + min_delta
            self.best_value = -np.inf  # 初始化为负无穷
        elif mode == 'min':
            # 对于loss，越小越好
            self.is_better = lambda new, best: new < best - min_delta
            self.best_value = np.inf   # 初始化为正无穷
        else:
            raise ValueError(f"mode必须是'max'或'min'，得到{mode}")
        
        # 计数器：记录连续没有改善的轮数
        self.counter = 0
        # 是否触发早停
        self.early_stop = False
        # 最佳模型的epoch
        self.best_epoch = 0
    
    def __call__(self, value: float, epoch: int) -> bool:
        """
        检查是否应该早停
        
        Args:
            value: 当前指标值
            epoch: 当前epoch数
        
        Returns:
            是否保存了新的最佳模型
        """
        if self.is_better(value, self.best_value):
            # 有新的最佳值
            self.best_value = value
            self.counter = 0
            self.best_epoch = epoch
            if self.verbose:
                print(f"  [EarlyStopping] 新的最佳值: {value:.4f} (epoch {epoch})")
            return True  # 保存模型
        else:
            # 没有改善
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] 未改善计数: {self.counter}/{self.patience}")
            
            # 如果连续patience轮没有改善，触发早停
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"  [EarlyStopping] 触发早停！最佳epoch: {self.best_epoch}")
            
            return False  # 不保存模型


# ============================================================================
# 第五部分：主训练流程
# ============================================================================

def train_model(config: Dict) -> Dict:
    """
    完整的模型训练流程
    
    【主要步骤】
    1. 加载数据并创建DataLoader
    2. 创建模型、优化器、损失函数
    3. 训练循环：遍历多个epoch
    4. 每个epoch后评估验证集
    5. 早停机制保存最佳模型
    6. 最终评估测试集
    
    Args:
        config: 训练配置字典，包含所有超参数
    
    Returns:
        训练历史记录和最佳模型信息
    """
    print("=" * 70)
    print("开始训练GNN溶解度预测模型")
    print("=" * 70)
    
    # ==================== 设置随机种子 ====================
    # 保证实验可重复
    seed = config.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # ==================== 设置设备 ====================
    # 优先使用GPU（CUDA），否则使用CPU
    # 即使是CPU，现代笔记本通常也能在30分钟内完成训练
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] 使用设备: {device}")
    
    # ==================== 加载数据 ====================
    print("\n" + "=" * 70)
    print("加载数据")
    print("=" * 70)
    
    dataset = str(config.get('dataset', 'esol')).lower()
    if dataset not in {'esol', 'combined'}:
        raise ValueError("config['dataset'] must be 'esol' or 'combined'")

    if dataset == 'combined':
        combined_path = config.get('combined_path', 'data/combined_with_solvent_props.csv')
        train_graphs, val_graphs, test_graphs, train_df, val_df, test_df = load_combined_dataset(
            combined_path=combined_path,
            test_size=config.get('test_size', 0.1),
            val_size=config.get('val_size', 0.1),
            random_state=seed,
            max_samples=config.get('max_samples', None)
        )



        # Quick sanity check: solvent diversity
        if isinstance(train_df, pd.DataFrame) and 'solvent' in train_df.columns:
            n_solvents = int(train_df['solvent'].astype(str).str.lower().nunique())
            if n_solvents <= 1:
                print('[WARN] Combined dataset appears to contain only one solvent (likely water).')
                print('[WARN] Solvent-conditioned learning will not be possible without multi-solvent labels.')
    else:
        train_graphs, val_graphs, test_graphs, train_df, val_df, test_df = load_esol_dataset(
            test_size=config.get('test_size', 0.1),
            val_size=config.get('val_size', 0.1),
            random_state=seed,
            max_samples=config.get('max_samples', None)  # 用于快速测试
        )
    
    # 使用 PyG DataLoader 并传入自定义 collate_fn，确保 graph_features 正确批处理
    train_loader = PyGDataLoader(
        train_graphs,
        batch_size=config.get('batch_size', 64),
        shuffle=True,
        num_workers=config.get('num_workers', 0),
        collate_fn=custom_batch_fn
    )
    val_loader = PyGDataLoader(
        val_graphs,
        batch_size=config.get('batch_size', 64),
        shuffle=False,
        num_workers=config.get('num_workers', 0),
        collate_fn=custom_batch_fn
    )
    test_loader = PyGDataLoader(
        test_graphs,
        batch_size=config.get('batch_size', 64),
        shuffle=False,
        num_workers=config.get('num_workers', 0),
        collate_fn=custom_batch_fn
    )
    
    # ==================== 创建模型 ====================
    print("\n" + "=" * 70)
    print("创建模型")
    print("=" * 70)
    
    # 获取节点特征维度（从第一个样本推断）
    sample_graph = train_graphs[0]
    node_feature_dim = sample_graph.x.shape[1]
    print(f"[INFO] 节点特征维度: {node_feature_dim}")
    
    # 推断图级特征维度（如果存在）
    inferred_graph_feat_dim = 0
    if hasattr(sample_graph, 'graph_features') and sample_graph.graph_features is not None:
        inferred_graph_feat_dim = int(sample_graph.graph_features.numel())

    # 若未显式指定，则使用推断值（避免数据/配置不一致）
    if 'graph_feat_dim' not in config or config.get('graph_feat_dim') is None:
        config['graph_feat_dim'] = inferred_graph_feat_dim

    # 默认策略：
    # - ESOL/单溶剂数据：不要依赖graph_features
    # - 未来如果有多溶剂数据：可以显式开启 use_graph_features_in_base/use_solvent_mlp
    if dataset != 'combined':
        config.setdefault('use_graph_features_in_base', False)
        config.setdefault('use_solvent_mlp', False)

    model = get_model(
        model_type=config.get('model_type', 'gcn'),
        node_feature_dim=node_feature_dim,
        hidden_dim=config.get('hidden_dim', 128),
        num_gcn_layers=config.get('num_gcn_layers', 3),
        num_mlp_layers=config.get('num_mlp_layers', 2),
        dropout_rate=config.get('dropout_rate', 0.3),
        pooling_type=config.get('pooling_type', 'mean'),
        graph_feat_dim=config.get('graph_feat_dim', inferred_graph_feat_dim),
        # 安全默认：训练数据若缺少多溶剂变化，不要让主预测头依赖graph_features
        use_graph_features_in_base=config.get('use_graph_features_in_base', False),
        # 安全默认：除非显式开启，否则不启用基于graph_features的校正头（避免推断外推）
        use_solvent_mlp=config.get('use_solvent_mlp', False)
    )
    
    # 将模型移动到设备
    model = model.to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] 模型类型: {config.get('model_type', 'gcn').upper()}")
    print(f"[INFO] 可训练参数数量: {total_params:,}")
    
    # ==================== 设置优化器和损失函数 ====================
    
    # 优化器：Adam（自适应学习率，适合大多数情况）
    # lr: 学习率，控制参数更新的步长
    # weight_decay: L2正则化，防止过拟合
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.get('learning_rate', 0.001),
        weight_decay=config.get('weight_decay', 1e-5)
    )
    
    # 学习率调度器：当验证集性能停滞时降低学习率
    # 有助于更精细地收敛到最优解
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',           # 监控验证损失，越小越好
        factor=0.5,           # 学习率衰减因子（减半）
        patience=10           # 容忍10轮没有改善
    )
    
    # 损失函数：均方误差（MSE），回归任务的标准选择
    criterion = nn.MSELoss()
    
    # ==================== 早停机制 ====================
    early_stopping = EarlyStopping(
        patience=config.get('early_stopping_patience', 30),
        min_delta=config.get('early_stopping_delta', 0.0),
        mode='max',  # 监控R²，越大越好
        verbose=True
    )
    
    # ==================== 训练循环 ====================
    print("\n" + "=" * 70)
    print("开始训练")
    print("=" * 70)
    
    num_epochs = config.get('num_epochs', 200)
    history = {
        'train_loss': [],
        'train_r2': [],
        'train_rmse': [],
        'val_loss': [],
        'val_r2': [],
        'val_rmse': [],
        'learning_rate': []
    }
    
    best_model_path = config.get('model_save_path', 'models/best_model.pt')
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        # ---------------- 训练阶段 ----------------
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # ---------------- 验证阶段 ----------------
        val_loss, val_metrics, _, _ = evaluate(
            model, val_loader, criterion, device
        )
        
        # ---------------- 记录历史 ----------------
        history['train_loss'].append(train_loss)
        history['train_r2'].append(train_metrics['r2'])
        history['train_rmse'].append(train_metrics['rmse'])
        history['val_loss'].append(val_loss)
        history['val_r2'].append(val_metrics['r2'])
        history['val_rmse'].append(val_metrics['rmse'])
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # ---------------- 打印进度 ----------------
        if (epoch + 1) % config.get('print_every', 10) == 0:
            print(f"Epoch [{epoch+1:03d}/{num_epochs:03d}] "
                  f"Train Loss: {train_loss:.4f}, R2: {train_metrics['r2']:.4f}, RMSE: {train_metrics['rmse']:.4f} | "
                  f"Val Loss: {val_loss:.4f}, R2: {val_metrics['r2']:.4f}, RMSE: {val_metrics['rmse']:.4f}")
        
        # ---------------- 学习率调度 ----------------
        scheduler.step(val_loss)
        
        # ---------------- 早停检查 ----------------
        # 监控验证集R²，保存最佳模型
        if early_stopping(val_metrics['r2'], epoch + 1):
            # 保存最佳模型
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_r2': val_metrics['r2'],
                'val_rmse': val_metrics['rmse'],
                'config': config
            }, best_model_path)
            print(f"  [INFO] Saved best model (Val R2: {val_metrics['r2']:.4f})")
        
        # 检查是否应该早停
        if early_stopping.early_stop:
            print(f"\n[INFO] 早停触发，停止训练")
            break
    
    training_time = time.time() - start_time
    print(f"\n[INFO] 训练完成，耗时: {training_time:.2f}秒 ({training_time/60:.2f}分钟)")
    
    # ==================== 测试集评估 ====================
    print("\n" + "=" * 70)
    print("测试集评估")
    print("=" * 70)
    
    # 加载最佳模型
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"[INFO] Loaded best model (epoch {checkpoint['epoch']}, Val R2: {checkpoint['val_r2']:.4f})")
    
    # 在测试集上评估
    test_loss, test_metrics, test_preds, test_targets = evaluate(
        model, test_loader, criterion, device
    )
    
    print(f"\n测试集性能:")
    print(f"  - R2: {test_metrics['r2']:.4f}")
    print(f"  - RMSE: {test_metrics['rmse']:.4f}")
    print(f"  - MAE: {test_metrics['mae']:.4f}")
    
    # ==================== 保存训练历史 ====================
    history_path = config.get('history_save_path', 'results/training_history.json')
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    
    # 将numpy类型转换为Python原生类型（便于JSON序列化）
    history_serializable = {
        k: [float(v) for v in vals] for k, vals in history.items()
    }
    
    with open(history_path, 'w') as f:
        json.dump({
            'history': history_serializable,
            'test_metrics': {
                'r2': float(test_metrics['r2']),
                'rmse': float(test_metrics['rmse']),
                'mae': float(test_metrics['mae'])
            },
            'config': config,
            'training_time': training_time
        }, f, indent=2)
    
    print(f"[INFO] 训练历史已保存到: {history_path}")
    
    # ==================== 返回结果 ====================
    return {
        'model': model,
        'history': history,
        'test_metrics': test_metrics,
        'test_preds': test_preds,
        'test_targets': test_targets,
        'best_epoch': checkpoint['epoch'],
        'training_time': training_time
    }


# ============================================================================
# 第六部分：命令行入口
# ============================================================================

if __name__ == "__main__":
    """
    主函数：运行完整的训练流程
    
    可以通过修改config字典来调整超参数
    """
    
    # ==================== 训练配置 ====================
    # 这些超参数经过调优，在ESOL数据集上通常能达到R² > 0.75
    
    config = {
        # 数据相关
        'dataset': 'combined',     # 'esol' 或 'combined'
        # BigSolDB2：推荐使用 LogS(mol/L) 尺度以配合互溶上限（logS=2）的清洗/约束
        'combined_path': 'data/bigsoldb2_molL_for_training.csv',
        'test_size': 0.1,           # 测试集比例
        'val_size': 0.1,            # 验证集比例（从训练集中划分）
        'batch_size': 64,           # 批量大小（根据GPU内存调整）
        'num_workers': 0,           # 数据加载进程数

        
        # 模型架构
        'model_type': 'gcn',        # 'gcn' 或 'gin'
        'hidden_dim': 128,          # 隐藏层维度（64-256）
        'num_gcn_layers': 3,        # GCN层数（2-4）
        'num_mlp_layers': 2,        # MLP层数（1-3）
        'dropout_rate': 0.3,        # Dropout比率（0.2-0.5）
        'pooling_type': 'mean',     # 池化类型
        
        # 优化器
        'learning_rate': 0.001,     # 学习率（0.001-0.01）
        'weight_decay': 1e-5,       # L2正则化
        
        # 训练
        'num_epochs': 200,          # 最大训练轮数
        'early_stopping_patience': 30,  # 早停耐心值
        'early_stopping_delta': 0.0,    # 改善阈值
        
        # 日志
        'print_every': 10,          # 每多少轮打印一次
        
        # 保存路径
        'model_save_path': 'models/best_model_bigsoldb2_molL.pt',
        'history_save_path': 'results/training_history_bigsoldb2_molL.json',
        
        # 其他
        'seed': 42,                 # 随机种子
        'max_samples': 20000,        # 用于快速测试（设为100/20000/None）
        # 图级特征维度建议不手写，训练时会自动从数据推断并写回config
        'graph_feat_dim': None,
        # BigSolDBv2 是多溶剂数据，启用条件特征进入主干头
        'use_graph_features_in_base': True,
        'use_solvent_mlp': False
    }
    
    print("训练配置:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # 运行训练
    results = train_model(config)
    
    print("\n" + "=" * 70)
    print("训练完成!")
    print("=" * 70)
    print(f"Best val R2: {max(results['history']['val_r2']):.4f}")
    print(f"Test R2: {results['test_metrics']['r2']:.4f}")
    print(f"测试集RMSE: {results['test_metrics']['rmse']:.4f}")
