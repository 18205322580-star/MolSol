"""
【化学背景解释】
本模块实现模型推断和结果可视化，将GNN的预测结果转化为可解释的化学洞察。

【推断流程】
1. 加载训练好的模型
2. 输入新的分子SMILES
3. 模型输出预测的溶解度
4. 可视化预测结果，分析模型表现

【可视化目标】
- 散点图：直观展示预测值与真实值的一致性
- 误差分析：找出模型预测不准的分子类型，理解模型的局限性
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors
from typing import List, Tuple, Optional, Dict
import os
import json

# 导入自定义模块
from data_utils import smiles_to_graph, load_esol_dataset, get_solvent_feature_vector
from model import get_model

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 第一部分：模型加载与单分子预测
# ============================================================================

class SolubilityPredictor:
    """
    溶解度预测器：封装了模型加载和预测逻辑
    
    使用示例：
        predictor = SolubilityPredictor('models/best_model.pt')
        logS = predictor.predict('CCO')  # 预测乙醇的溶解度
    """
    
    def __init__(self, model_path: str, device: str = None):
        """
        初始化预测器
        
        Args:
            model_path: 模型checkpoint路径
            device: 计算设备（None则自动选择）
        """
        self.model_path = model_path
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        # 加载模型
        self.model, self.config = self._load_model()
        self.model.eval()  # 设置为评估模式
        
        print(f"[INFO] Model loaded: {model_path}")
        print(f"[INFO] Device: {self.device}")
        print(f"[INFO] Model type: {self.config.get('model_type', 'gcn').upper()}")
    
    def _load_model(self) -> Tuple[torch.nn.Module, Dict]:
        """
        从checkpoint加载模型
        
        Returns:
            (模型实例, 配置字典)
        """
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        
        # 加载checkpoint
        # 兼容不同PyTorch版本的weights_only问题
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        except:
            checkpoint = torch.load(self.model_path, map_location=self.device)
        config = checkpoint['config']
        
        # 创建模型（需要知道节点特征维度，从配置或样本推断）
        # 这里使用一个示例分子来推断特征维度
        sample_graph = smiles_to_graph('CCO')
        node_feature_dim = sample_graph.x.shape[1]

        # Infer legacy architecture choices from checkpoint tensors
        hidden_dim = int(config.get('hidden_dim', 128))
        graph_feat_dim = int(config.get('graph_feat_dim', 0))
        ckpt_state = checkpoint.get('model_state_dict', {})

        # Legacy versions concatenated graph_features into the base MLP input.
        # If so, mlp.0.weight second dim should be hidden_dim + graph_feat_dim.
        use_graph_features_in_base = bool(config.get('use_graph_features_in_base', False))
        w = ckpt_state.get('mlp.0.weight', None)
        if w is not None and hasattr(w, 'shape') and graph_feat_dim > 0:
            try:
                if int(w.shape[1]) == hidden_dim + graph_feat_dim:
                    use_graph_features_in_base = True
            except Exception:
                pass

        # Only enable solvent_mlp if checkpoint actually has it
        use_solvent_mlp = bool(config.get('use_solvent_mlp', False))
        if any(k.startswith('solvent_mlp.') for k in ckpt_state.keys()):
            use_solvent_mlp = True
        
        model = get_model(
            model_type=config.get('model_type', 'gcn'),
            node_feature_dim=node_feature_dim,
            hidden_dim=hidden_dim,
            num_gcn_layers=config.get('num_gcn_layers', 3),
            num_mlp_layers=config.get('num_mlp_layers', 2),
            dropout_rate=0.0,  # 推理时不需要dropout
            pooling_type=config.get('pooling_type', 'mean'),
            graph_feat_dim=graph_feat_dim,
            use_graph_features_in_base=use_graph_features_in_base,
            use_solvent_mlp=use_solvent_mlp
        )
        
        # 加载模型权重（为兼容老checkpoint：
        # 1) strict=False 仍会在“张量形状不一致”时报错
        # 2) 因此先过滤掉形状不匹配的参数再加载
        # Reuse ckpt_state defined above
        model_state = model.state_dict()
        filtered_state = {}
        skipped = []
        for k, v in ckpt_state.items():
            if k in model_state and hasattr(v, 'shape') and hasattr(model_state[k], 'shape'):
                if tuple(v.shape) == tuple(model_state[k].shape):
                    filtered_state[k] = v
                else:
                    skipped.append(k)
            else:
                skipped.append(k)

        missing, unexpected = model.load_state_dict(filtered_state, strict=False)
        if skipped:
            print(f"[WARN] Skipped {len(skipped)} incompatible params due to architecture changes")
        if missing or unexpected:
            print(f"[WARN] Checkpoint does not fully match current model (loaded compatibly)")
            if missing:
                print(f"[WARN] Missing keys: {missing}")
            if unexpected:
                print(f"[WARN] Unexpected keys: {unexpected}")
        model = model.to(self.device)
        
        return model, config

    def _canonical_smiles(self, smiles: str) -> Optional[str]:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            return None


    def _build_graph_features(self, graph_feat_dim: int, solvent: Optional[str], dielectric: Optional[float], temp: float) -> Optional[torch.Tensor]:
        if graph_feat_dim <= 0:
            return None

        if graph_feat_dim == 2:
            # 兼容旧模型：只使用 [dielectric, temp]
            diel = 78.5 if dielectric is None else float(dielectric)
            return torch.tensor([[float(diel), float(temp)]], dtype=torch.float, device=self.device)

        # 新特征：使用 data_utils 里的向量定义，并按需要padding/截断
        v = get_solvent_feature_vector(solvent=solvent, dielectric=dielectric, temp=temp)
        if int(v.numel()) < graph_feat_dim:
            pad = torch.zeros(graph_feat_dim - int(v.numel()), dtype=v.dtype)
            v = torch.cat([v, pad], dim=0)
        elif int(v.numel()) > graph_feat_dim:
            v = v[:graph_feat_dim]
        return v.view(1, -1).to(self.device)
    
    def predict(
        self,
        smiles: str,
        solvent: str = None,
        dielectric: float = None,
        temp: float = 25.0,
    ) -> Optional[float]:
        """
        预测单个分子的溶解度（可条件化于溶剂/温度）

        Args:
            smiles: 分子的SMILES字符串
            solvent: 可选的溶剂名称（会从 `data/solvent_properties.csv` 中查找介电常数）
            dielectric: 可直接提供介电常数（优先于 solvent）
            temp: 温度（摄氏度），默认25.0

        Returns:
            预测的溶解度值（logS），如果SMILES无效则返回None
        """
        # 将SMILES转换为图
        graph = smiles_to_graph(smiles)

        if graph is None:
            print(f"[WARNING] 无效的SMILES: {smiles}")
            return None

        # 将图数据移动到设备
        graph = graph.to(self.device)

        # 附加图级特征并推理（不计算梯度）
        with torch.no_grad():
            # batch向量：单个分子的batch索引全为0
            batch = torch.zeros(graph.num_nodes, dtype=torch.long, device=self.device)

            # 图级特征：形状 [1, graph_feat_dim]
            gf = self._build_graph_features(
                graph_feat_dim=int(self.config.get('graph_feat_dim', 2)),
                solvent=solvent,
                dielectric=dielectric,
                temp=float(temp)
            )

            # 前向传播（传入 graph_features）
            if gf is not None:
                prediction = self.model(
                    graph.x,
                    graph.edge_index,
                    batch,
                    graph_features=gf,
                    edge_attr=graph.edge_attr if hasattr(graph, 'edge_attr') else None
                )
            else:
                prediction = self.model(
                    graph.x,
                    graph.edge_index,
                    batch,
                    edge_attr=graph.edge_attr if hasattr(graph, 'edge_attr') else None
                )

            pred_value = float(prediction.item())

            return pred_value
    
    def predict_batch(self, smiles_list: List[str]) -> List[Optional[float]]:
        """
        批量预测多个分子的溶解度
        
        Args:
            smiles_list: SMILES字符串列表
        
        Returns:
            预测值列表（无效的SMILES对应None）
        """
        predictions = []
        for smiles in smiles_list:
            pred = self.predict(smiles)
            predictions.append(pred)
        return predictions


# ============================================================================
# 第二部分：可视化函数
# ============================================================================

def plot_predictions_vs_actuals(y_true: np.ndarray, 
                                y_pred: np.ndarray,
                                save_path: str = 'results/prediction_scatter.png',
                                title: str = 'GNN溶解度预测结果') -> None:
    """
    绘制预测值 vs 真实值的散点图
    
    【图表解读】
    - 每个点代表一个分子
    - X轴：实验测量的真实溶解度（logS）
    - Y轴：GNN预测的溶解度（logS）
    - 对角线（y=x）：完美预测的位置
    - 点越靠近对角线，预测越准确
    
    【化学意义】
    - 理想情况下，所有点应该落在对角线上
    - 偏离对角线的点表示模型预测有偏差
    - 系统性偏差（如所有点都在对角线下方）可能表示数据分布问题
    
    Args:
        y_true: 真实值数组
        y_pred: 预测值数组
        save_path: 图片保存路径
        title: 图表标题
    """
    # 计算评估指标
    from sklearn.metrics import r2_score, mean_squared_error
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(y_true - y_pred))
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制散点图
    # alpha: 透明度，处理重叠点
    # s: 点的大小
    ax.scatter(y_true, y_pred, alpha=0.6, s=50, c='steelblue', edgecolors='white', linewidth=0.5)
    
    # 绘制理想对角线（y=x）
    # 这条线代表完美预测
    min_val = min(y_true.min(), y_pred.min()) - 0.5
    max_val = max(y_true.max(), y_pred.max()) + 0.5
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想预测 (y=x)')
    
    # 绘制误差带（±1 RMSE）
    # 表示"合理预测"的范围
    ax.fill_between([min_val, max_val], 
                    [min_val - rmse, max_val - rmse],
                    [min_val + rmse, max_val + rmse],
                    alpha=0.1, color='red', label=f'±1 RMSE ({rmse:.2f})')
    
    # 设置标签和标题
    ax.set_xlabel('真实溶解度 (logS)', fontsize=14)
    ax.set_ylabel('预测溶解度 (logS)', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    # 添加评估指标文本框
    textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
    
    # 添加图例
    ax.legend(loc='lower right', fontsize=11)
    
    # 设置网格
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 设置等比例坐标轴
    ax.set_aspect('equal', adjustable='box')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] 散点图已保存: {save_path}")
    
    plt.show()


def plot_residuals(y_true: np.ndarray,
                   y_pred: np.ndarray,
                   save_path: str = 'results/residual_plot.png') -> None:
    """
    绘制残差图（预测误差分析）
    
    【残差图解读】
    - 残差 = 真实值 - 预测值
    - 正残差：模型低估（预测值 < 真实值）
    - 负残差：模型高估（预测值 > 真实值）
    
    【化学意义】
    - 理想情况下，残差应该随机分布，没有明显模式
    - 如果残差随真实值增大而增大：模型对高溶解度分子预测不准
    - 如果残差有系统性偏移：模型存在偏差（bias）
    
    Args:
        y_true: 真实值数组
        y_pred: 预测值数组
        save_path: 图片保存路径
    """
    residuals = y_true - y_pred
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # ---------------- 左图：残差 vs 真实值 ----------------
    ax1.scatter(y_true, residuals, alpha=0.6, s=50, c='steelblue', edgecolors='white', linewidth=0.5)
    ax1.axhline(y=0, color='r', linestyle='--', lw=2, label='零误差线')
    
    # 添加平滑趋势线（LOESS）
    try:
        from scipy.stats import linregress
        z = np.polyfit(y_true, residuals, 1)
        p = np.poly1d(z)
        ax1.plot(sorted(y_true), p(sorted(y_true)), "g--", alpha=0.8, lw=2, label='趋势线')
    except:
        pass
    
    ax1.set_xlabel('真实溶解度 (logS)', fontsize=12)
    ax1.set_ylabel('残差 (真实值 - 预测值)', fontsize=12)
    ax1.set_title('残差图', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # ---------------- 右图：残差分布直方图 ----------------
    ax2.hist(residuals, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(x=0, color='r', linestyle='--', lw=2, label='零误差')
    ax2.axvline(x=np.mean(residuals), color='g', linestyle='--', lw=2, label=f'均值 ({np.mean(residuals):.3f})')
    
    ax2.set_xlabel('残差', fontsize=12)
    ax2.set_ylabel('频数', fontsize=12)
    ax2.set_title('残差分布', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] 残差图已保存: {save_path}")
    
    plt.show()


def plot_error_distribution_by_range(y_true: np.ndarray,
                                     y_pred: np.ndarray,
                                     save_path: str = 'results/error_by_range.png') -> None:
    """
    按溶解度范围分析误差分布
    
    【化学意义】
    不同溶解度范围的分子可能有不同的预测难度：
    - 高溶解度分子（logS > 0）：通常有很多亲水基团，模式明显
    - 中等溶解度分子：可能同时有亲水和疏水基团，预测较难
    - 低溶解度分子（logS < -4）：大疏水分子，可能训练数据较少
    
    Args:
        y_true: 真实值数组
        y_pred: 预测值数组
        save_path: 图片保存路径
    """
    residuals = np.abs(y_true - y_pred)  # 绝对误差
    
    # 定义溶解度范围
    ranges = [
        ('高溶解度\n(logS > 0)', y_true > 0),
        ('中等溶解度\n(-2 < logS ≤ 0)', (y_true > -2) & (y_true <= 0)),
        ('低溶解度\n(-4 < logS ≤ -2)', (y_true > -4) & (y_true <= -2)),
        ('极低溶解度\n(logS ≤ -4)', y_true <= -4)
    ]
    
    range_names = []
    range_errors = []
    range_counts = []
    
    for name, mask in ranges:
        if mask.sum() > 0:  # 确保该范围有数据
            range_names.append(name)
            range_errors.append(residuals[mask].mean())
            range_counts.append(mask.sum())
    
    # 创建柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars = ax.bar(range_names, range_errors, color='steelblue', alpha=0.7, edgecolor='black')
    
    # 在柱子上添加样本数标签
    for bar, count in zip(bars, range_counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'n={count}',
                ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('溶解度范围', fontsize=12)
    ax.set_ylabel('平均绝对误差 (MAE)', fontsize=12)
    ax.set_title('不同溶解度范围的预测误差', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[INFO] 误差分布图已保存: {save_path}")
    
    plt.show()


# ============================================================================
# 第三部分：误差分析（化学可解释性）
# ============================================================================

def analyze_worst_predictions(y_true: np.ndarray,
                              y_pred: np.ndarray,
                              smiles_list: List[str],
                              top_n: int = 10,
                              save_path: str = 'results/worst_predictions.csv') -> pd.DataFrame:
    """
    分析预测误差最大的分子
    
    【化学可解释性分析】
    通过查看预测最差的分子，我们可以：
    1. 发现模型的弱点（如某些化学结构处理不好）
    2. 识别数据中的异常值（标注错误的样本）
    3. 理解模型的"盲区"（哪些类型的分子预测不准）
    
    常见的问题模式：
    - 大分子（>50个原子）：训练数据中可能较少
    - 复杂环系：拓扑结构复杂，消息传递可能不充分
    - 带电分子：形式电荷的处理可能不够精细
    - 含金属的分子：ESOL主要是有机分子，含金属样本少
    
    Args:
        y_true: 真实值数组
        y_pred: 预测值数组
        smiles_list: SMILES字符串列表
        top_n: 显示误差最大的前N个
        save_path: 结果保存路径
    
    Returns:
        包含误差分析结果的DataFrame
    """
    # 计算绝对误差
    abs_errors = np.abs(y_true - y_pred)
    
    # 创建DataFrame
    df = pd.DataFrame({
        'smiles': smiles_list,
        'true_logS': y_true,
        'pred_logS': y_pred,
        'abs_error': abs_errors,
        'error': y_true - y_pred  # 正=低估，负=高估
    })
    
    # 按误差排序
    df_sorted = df.sort_values('abs_error', ascending=False)
    
    # 添加分子描述符（用于分析）
    df_sorted['num_atoms'] = df_sorted['smiles'].apply(
        lambda s: Chem.MolFromSmiles(s).GetNumAtoms() if Chem.MolFromSmiles(s) else 0
    )
    df_sorted['molecular_weight'] = df_sorted['smiles'].apply(
        lambda s: Descriptors.MolWt(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else 0
    )
    df_sorted['logP'] = df_sorted['smiles'].apply(
        lambda s: Descriptors.MolLogP(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else 0
    )
    
    # 打印最差预测
    print("\n" + "=" * 70)
    print(f"预测误差最大的前{top_n}个分子")
    print("=" * 70)
    
    for idx, row in df_sorted.head(top_n).iterrows():
        print(f"\n排名: {idx + 1}")
        print(f"  SMILES: {row['smiles']}")
        print(f"  真实值: {row['true_logS']:.3f}, 预测值: {row['pred_logS']:.3f}")
        print(f"  绝对误差: {row['abs_error']:.3f} ({'低估' if row['error'] > 0 else '高估'})")
        print(f"  分子量: {row['molecular_weight']:.1f}, 原子数: {row['num_atoms']}, logP: {row['logP']:.2f}")
    
    # 保存到CSV
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df_sorted.to_csv(save_path, index=False)
    print(f"\n[INFO] 误差分析结果已保存: {save_path}")
    
    return df_sorted


def visualize_molecules(smiles_list: List[str],
                       labels: List[str],
                       save_path: str = 'results/molecule_examples.png',
                       mols_per_row: int = 5) -> None:
    """
    可视化分子结构
    
    Args:
        smiles_list: SMILES字符串列表
        labels: 每个分子的标签（显示在图片下方）
        save_path: 图片保存路径
        mols_per_row: 每行显示的分子数
    """
    from rdkit.Chem import Draw
    
    # 将SMILES转换为分子对象
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mols = [m for m in mols if m is not None]  # 过滤无效的
    
    if len(mols) == 0:
        print("[WARNING] 没有有效的分子可以可视化")
        return
    
    # 绘制分子
    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=(250, 250),
        legends=labels[:len(mols)]
    )
    
    # 保存图片
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    img.save(save_path)
    print(f"[INFO] 分子结构图已保存: {save_path}")
    
    # 显示图片
    display(img)


# ============================================================================
# 第四部分：完整评估流程
# ============================================================================

def evaluate_on_test_set(model_path: str = 'models/best_model.pt',
                         save_results: bool = True) -> Dict:
    """
    在测试集上完整评估模型，并生成可视化
    
    Args:
        model_path: 模型路径
        save_results: 是否保存结果
    
    Returns:
        评估结果字典
    """
    print("=" * 70)
    print("测试集完整评估")
    print("=" * 70)
    
    # 加载预测器
    predictor = SolubilityPredictor(model_path)
    
    # 加载测试集
    _, _, _, _, _, test_df = load_esol_dataset()
    
    # 获取测试集的SMILES和目标值
    smiles_list = test_df['smiles'].tolist()
    target_col = [col for col in test_df.columns if 'solubility' in col.lower()][0]
    y_true = test_df[target_col].values
    
    # 批量预测
    print("\n[INFO] 正在进行预测...")
    y_pred = []
    valid_smiles = []
    valid_y_true = []
    
    for smiles, true_val in zip(smiles_list, y_true):
        pred = predictor.predict(smiles)
        if pred is not None:
            y_pred.append(pred)
            valid_smiles.append(smiles)
            valid_y_true.append(true_val)
    
    y_pred = np.array(y_pred)
    y_true = np.array(valid_y_true)
    
    # 计算评估指标
    from sklearn.metrics import r2_score, mean_squared_error
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = np.mean(np.abs(y_true - y_pred))
    
    print(f"\n测试集性能:")
    print(f"  - 样本数: {len(y_true)}")
    print(f"  - R²: {r2:.4f}")
    print(f"  - RMSE: {rmse:.4f}")
    print(f"  - MAE: {mae:.4f}")
    
    if save_results:
        # 绘制散点图
        plot_predictions_vs_actuals(y_true, y_pred)
        
        # 绘制残差图
        plot_residuals(y_true, y_pred)
        
        # 按范围分析误差
        plot_error_distribution_by_range(y_true, y_pred)
        
        # 分析最差预测
        analyze_worst_predictions(y_true, y_pred, valid_smiles)
    
    return {
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'y_true': y_true,
        'y_pred': y_pred,
        'smiles': valid_smiles
    }


# ============================================================================
# 第五部分：命令行入口
# ============================================================================

if __name__ == "__main__":
    """
    主函数：运行完整评估流程
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='GNN溶解度预测 - 评估与可视化')
    parser.add_argument('--model_path', type=str, default='models/best_model.pt',
                       help='模型checkpoint路径')
    parser.add_argument('--smiles', type=str, default=None,
                       help='预测单个分子的SMILES（可选）')
    parser.add_argument('--solvent', type=str, default=None, help='可选：溶剂名称（用于条件化推理）')
    parser.add_argument('--temp', type=float, default=25.0, help='可选：温度（摄氏度）')
    
    args = parser.parse_args()
    
    if args.smiles:
        # 单分子预测模式
        predictor = SolubilityPredictor(args.model_path)
        prediction = predictor.predict(
            args.smiles,
            solvent=args.solvent,
            temp=float(args.temp),
        )
        if prediction is not None:
            print(f"\nSMILES: {args.smiles}")
            if args.solvent:
                print(f"Solvent: {args.solvent}  Temp(C): {float(args.temp):.1f}")
            print(f"预测溶解度 (logS): {prediction:.3f}")
            
            # 解释预测结果
            if prediction > 0:
                print("溶解性: 高溶解度（易溶）")
            elif prediction > -2:
                print("溶解性: 中等溶解度")
            elif prediction > -4:
                print("溶解性: 低溶解度（难溶）")
            else:
                print("溶解性: 极低溶解度（几乎不溶）")
    else:
        # 完整评估模式
        evaluate_on_test_set(args.model_path)
