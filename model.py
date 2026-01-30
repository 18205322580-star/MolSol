"""
【化学背景解释】
本模块实现图神经网络(GNN)模型，用于学习分子拓扑特征并预测溶解度。

【GNN在化学中的核心思想 - 消息传递机制】

想象你是一个化学家，想要预测一个新分子的溶解度。你会怎么做？
你可能会观察分子中每个原子的"化学环境"：
- 这个原子是什么元素？（原子类型）
- 它连接了哪些原子？（邻居信息）
- 这些邻居又连接了什么？（更高阶的环境）

GNN正是模拟了这种"观察化学环境"的过程：

1. 消息传递(Message Passing)：
   每个原子收集其邻居的信息（消息），就像化学家查看一个原子周围连接了什么。
   例如：一个氧原子如果连接了氢（-OH基团），它会收到"我是氢"的消息。

2. 特征更新(Update)：
   原子将自己的特征与收到的邻居消息结合，更新自己的表示。
   化学意义：-OH基团中的氧与羰基中的氧（C=O）有不同的化学环境，
   因此它们对溶解度的贡献也不同。

3. 多层堆叠：
   每一层GNN将信息传播一步（到直接邻居）。
   两层GNN可以看到距离为2的邻居（邻居的邻居）。
   这就像化学家不仅看直接连接，还看更远的基团影响。

【为什么GNN适合预测溶解度？】

溶解度取决于分子与水分子相互作用的能力：
- 亲水基团（-OH, -NH2, -COOH）能与水形成氢键 → 增加溶解度
- 疏水基团（芳香环、长链烷基）排斥水 → 降低溶解度

GNN能够自动学习这些基团的"指纹"：
- 通过消息传递，-OH基团中的O和H会相互影响，形成独特的特征表示
- 全局池化将所有原子的贡献聚合，得到分子级别的溶解度预测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, global_mean_pool, global_add_pool, global_max_pool
from torch.nn import Sequential, Linear, ReLU, BatchNorm1d, Dropout


class GCNPredictor(nn.Module):
    """
    图卷积网络(GCN)溶解度预测模型
    
    【模型架构说明】
    
    输入: 分子图（节点特征x，边索引edge_index，边特征edge_attr）
    输出: 预测的溶解度值（标量）
    
    模型结构（从下到上）：
    
    1. 节点特征投影层（Embedding）
       - 将原始节点特征映射到隐藏维度
       - 化学意义：为每个原子创建一个"化学描述符"向量
    
    2. 多层图卷积层（GCNConv）
       - 每一层执行一次消息传递和特征更新
       - 化学意义：扩展原子的"化学环境"感知范围
       - 第1层：看到直接邻居（1-hop）
       - 第2层：看到邻居的邻居（2-hop）
    
    3. 批归一化(BatchNorm) + Dropout
       - 防止过拟合，提高泛化能力
    
    4. 全局池化层（Global Pooling）
       - 将所有节点的特征聚合成一个分子级别的特征向量
       - 化学意义：溶解度是分子整体性质，需要综合所有原子的贡献
       - 使用mean_pooling：假设每个原子对溶解度有相等贡献
    
    5. 全连接层（MLP）
       - 将分子特征映射到溶解度预测值
       - 化学意义：学习"分子特征→溶解度"的非线性关系
    
    【GCN卷积的数学原理】
    
    GCN的更新公式：H^(l+1) = σ(D^(-1/2) * A * D^(-1/2) * H^(l) * W^(l))
    
    其中：
    - H^(l): 第l层的节点特征矩阵
    - A: 邻接矩阵（加自环A = A + I，每个原子也考虑自己）
    - D: 度矩阵（对角矩阵，D[i][i] = 节点i的邻居数）
    - W^(l): 可学习的权重矩阵
    - σ: 激活函数（ReLU）
    
    化学直觉解释：
    - 每个新特征 = 邻居特征的平均（归一化）+ 线性变换
    - 度矩阵归一化：连接多的原子（如中心碳）不会主导特征
    - 自环：保留原子自身的特征信息
    """
    
    def __init__(self, 
                 node_feature_dim: int = 74,  # 节点特征维度（由data_utils.py决定）
                 hidden_dim: int = 128,        # 隐藏层维度（超参数）
                 num_gcn_layers: int = 3,      # GCN层数（超参数）
                 num_mlp_layers: int = 2,      # MLP层数
                 dropout_rate: float = 0.3,    # Dropout比率（防止过拟合）
                 pooling_type: str = 'mean',   # 池化类型
                 graph_feat_dim: int = 0,       # 图级特征维度（如介电常数、温度等）
                 use_graph_features_in_base: bool = False,  # 是否把图级特征拼接进主预测头
                 use_solvent_mlp: bool = True):  # 是否启用基于图级特征的校正头
        """
        初始化GCN预测模型
        
        Args:
            node_feature_dim: 输入节点特征的维度
            hidden_dim: 隐藏层维度（通常64-256）
            num_gcn_layers: GCN卷积层数（通常2-4层）
            num_mlp_layers: 全连接层数（通常1-3层）
            dropout_rate: Dropout概率（0.2-0.5）
            pooling_type: 全局池化类型 ('mean', 'add', 'max')
        """
        super(GCNPredictor, self).__init__()
        
        # ==================== 保存配置参数 ====================
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_gcn_layers = num_gcn_layers
        self.dropout_rate = dropout_rate
        self.graph_feat_dim = graph_feat_dim
        self.use_graph_features_in_base = use_graph_features_in_base
        self.use_solvent_mlp = use_solvent_mlp
        
        # ==================== 节点特征投影层 ====================
        # 化学意义：将原始原子特征（元素类型、电荷等）映射到一个连续的向量空间
        # 这个投影层学习"哪些原子特征对溶解度预测更重要"
        self.node_embedding = Linear(node_feature_dim, hidden_dim)
        
        # ==================== GCN卷积层 ====================
        # 使用ModuleList存储多个卷积层，便于灵活调整层数
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # 构建每一层GCN
        for i in range(num_gcn_layers):
            # GCNConv: 图卷积层，执行消息传递
            # 参数说明：
            # - in_channels: 输入特征维度
            # - out_channels: 输出特征维度
            # - add_self_loops: 是否添加自环（默认True，推荐开启）
            #   化学意义：每个原子在更新时也考虑自己的特征
            
            if i == 0:
                # 第一层：从embedding维度到hidden_dim
                self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True))
            else:
                # 后续层：保持hidden_dim
                self.convs.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=True))
            
            # 批归一化：稳定训练，加速收敛
            # 对每个节点的特征进行归一化
            self.batch_norms.append(BatchNorm1d(hidden_dim))
        
        # ==================== Dropout层 ====================
        # 随机丢弃一部分神经元，防止过拟合
        # 在分子数据中，防止模型过度记忆特定基团的模式
        self.dropout = Dropout(dropout_rate)
        
        # ==================== 全局池化层 ====================
        # 选择池化方式：mean（平均）、add（求和）、max（最大）
        # 化学意义：
        # - mean: 假设每个原子对溶解度贡献相等（推荐，最稳定）
        # - add: 大分子会有更大的值（可能偏向大分子）
        # - max: 关注最显著的基团（可能丢失信息）
        if pooling_type == 'mean':
            self.pool = global_mean_pool
        elif pooling_type == 'add':
            self.pool = global_add_pool
        elif pooling_type == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError(f"不支持的池化类型: {pooling_type}")
        
        # ==================== MLP预测头 ====================
        # 将聚合后的分子特征映射到溶解度值
        # 这是一个回归问题，输出维度为1
        
        mlp_layers = []
        mlp_input_dim = hidden_dim + (graph_feat_dim if use_graph_features_in_base else 0)
        
        # 构建隐藏层
        for _ in range(num_mlp_layers - 1):
            mlp_layers.append(Linear(mlp_input_dim, hidden_dim // 2))
            mlp_layers.append(ReLU())
            mlp_layers.append(Dropout(dropout_rate))
            mlp_input_dim = hidden_dim // 2
        
        # 输出层：预测溶解度（无激活函数，因为是回归问题）
        mlp_layers.append(Linear(mlp_input_dim, 1))
        
        self.mlp = Sequential(*mlp_layers)

        # ==================== 溶剂/条件校正头（可选） ====================
        # 设计目标：当训练数据中溶剂/条件基本恒定时，避免主预测头在推断阶段
        # 对未见过的 graph_features 发生不可控外推。
        # 因此默认不把 graph_features 拼进主预测头（use_graph_features_in_base=False），
        # 而是通过一个独立的小MLP输出一个标量偏置项进行校正。
        self.solvent_mlp = None
        if graph_feat_dim > 0 and use_solvent_mlp:
            self.solvent_mlp = Sequential(
                Linear(graph_feat_dim, hidden_dim // 2),
                ReLU(),
                Linear(hidden_dim // 2, 1)
            )
        
        # ==================== 初始化权重 ====================
        # 使用Xavier初始化，有助于稳定训练
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        权重初始化
        
        Xavier初始化：根据输入输出维度调整初始权重的范围
        有助于避免梯度消失/爆炸，加速收敛
        """
        for m in self.modules():
            if isinstance(m, Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, edge_index, batch, graph_features=None, edge_attr=None):
        """
        前向传播
        
        【流程说明】
        输入分子图 → 节点嵌入 → 多层GCN → 全局池化 → MLP → 溶解度预测
        
        Args:
            x: 节点特征矩阵 [num_nodes, node_feature_dim]
               num_nodes = 批次中所有分子的原子总数
            edge_index: 边索引 [2, num_edges]
               COO格式，定义原子之间的连接
            batch: 批次分配向量 [num_nodes]
               指示每个节点属于哪个分子（用于全局池化）
               例如：[0,0,0,1,1,2,2,2,2] 表示前3个原子属于分子0，接下来2个属于分子1，等等
            graph_features: 图级特征（可选，例如溶剂介电常数、温度）[num_molecules, graph_feat_dim]
            edge_attr: 边特征（可选，本模型暂未使用）
        
        Returns:
            溶解度预测值 [num_molecules, 1]
        """
        
        # ==================== 步骤1: 节点特征投影 ====================
        # 将原始节点特征映射到隐藏维度
        # 化学意义：为每个原子创建一个可学习的"化学指纹"
        x = self.node_embedding(x)  # [num_nodes, hidden_dim]
        
        # 应用ReLU激活，引入非线性
        # 非线性使模型能够学习复杂的化学关系
        x = F.relu(x)
        
        # ==================== 步骤2: 多层图卷积 ====================
        # 逐层执行消息传递和特征更新
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            # 【消息传递】GCNConv内部执行：
            # 1. 聚合邻居特征（加权平均）
            # 2. 线性变换（W * aggregated_features）
            # 3. 添加自环特征
            
            x = conv(x, edge_index)  # [num_nodes, hidden_dim]
            
            # 【批归一化】稳定训练，减少内部协变量偏移
            # 对每个特征维度在所有节点上进行归一化
            x = bn(x)
            
            # 【激活函数】引入非线性
            # ReLU: 负值截断为0，正值保持不变
            # 化学意义：某些化学特征组合可能"激活"（正值）或"抑制"（负值）溶解度
            x = F.relu(x)
            
            # 【Dropout】随机丢弃部分神经元
            # 只在训练时生效，推理时自动关闭
            # 防止模型过度依赖特定基团模式
            x = self.dropout(x)
        
        # ==================== 步骤3: 全局池化 ====================
        # 将所有节点的特征聚合成分子级别的特征
        # 化学意义：溶解度是分子整体性质，需要综合所有原子的贡献
        
        # batch参数指示每个节点属于哪个分子
        # 结果形状: [num_molecules, hidden_dim]
        x = self.pool(x, batch)

        gf = None
        if graph_features is not None:
            gf = graph_features.to(x.device, dtype=x.dtype)
            # 确保图特征是 2D (形状为 [batch_size, feature_dim])
            # 某些 DataLoader/Batch 行为会把每个图的 1D graph_features 拼成 1D 长向量。
            if gf.dim() == 1:
                batch_size = int(x.shape[0])
                if batch_size > 0 and int(gf.numel()) % batch_size == 0:
                    gf = gf.view(batch_size, -1)
                else:
                    gf = gf.unsqueeze(0)

        # 主预测头输入：默认只使用分子表示（防止对graph_features外推）
        base_input = x
        if self.use_graph_features_in_base and (gf is not None):
            base_input = torch.cat([base_input, gf], dim=-1)
        
        # ==================== 步骤4: MLP预测 ====================
        # 将分子特征映射到溶解度值
        # 这是一个回归问题，输出一个实数值（logS）
        
        pred = self.mlp(base_input)  # [num_molecules, 1]

        # 溶剂/条件校正项（可选）
        if (self.solvent_mlp is not None) and (gf is not None):
            pred = pred + self.solvent_mlp(gf)

        return pred.squeeze(-1)  # [num_molecules]


class GINPredictor(nn.Module):
    """
    图同构网络(GIN)溶解度预测模型
    
    【GIN vs GCN】
    
    GIN (Graph Isomorphism Network) 是理论上更强大的图神经网络。
    
    GCN的问题：
    - 使用归一化的邻居聚合（加权平均）
    - 这会丢失邻居数量的信息
    - 例如：连接2个氢的碳 vs 连接3个氢的碳，在GCN中可能得到相似的特征
    
    GIN的改进：
    - 使用求和聚合（sum aggregation）
    - 保留邻居数量的信息
    - 能区分不同的图结构（理论上与WL图同构测试等价）
    
    GIN的更新公式：
    h_v^(k) = MLP^(k)((1 + ε^(k)) * h_v^(k-1) + Σ_{u∈N(v)} h_u^(k-1))
    
    其中：
    - h_v^(k): 节点v在第k层的特征
    - ε: 可学习的参数（控制自环权重）
    - N(v): 节点v的邻居集合
    - MLP: 多层感知机（比单层线性变换更强大）
    
    【化学意义】
    GIN更适合化学任务，因为：
    - 能区分不同取代程度的原子（如CH3 vs CH2 vs CH）
    - 能捕捉基团的数量信息（如分子中有几个-OH）
    - 在分子性质预测任务中通常表现更好
    """
    
    def __init__(self,
                 node_feature_dim: int = 74,
                 hidden_dim: int = 128,
                 num_gin_layers: int = 3,
                 num_mlp_layers: int = 2,
                 dropout_rate: float = 0.3,
                 pooling_type: str = 'mean',
                 train_eps: bool = True,  # 是否学习ε参数
                 graph_feat_dim: int = 0,  # 图级特征维度
                 use_graph_features_in_base: bool = False,
                 use_solvent_mlp: bool = True):
        """
        初始化GIN预测模型
        
        Args:
            train_eps: 是否将ε作为可学习参数（True通常更好）
            graph_feat_dim: 图级特征维度（如介电常数、温度等）
        """
        super(GINPredictor, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.num_gin_layers = num_gin_layers
        self.dropout_rate = dropout_rate
        self.graph_feat_dim = graph_feat_dim
        self.use_graph_features_in_base = use_graph_features_in_base
        self.use_solvent_mlp = use_solvent_mlp
        
        # 节点特征投影层
        self.node_embedding = Linear(node_feature_dim, hidden_dim)
        
        # ==================== GIN卷积层 ====================
        # GINConv需要一个MLP作为邻居聚合后的变换
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_gin_layers):
            # 构建每个GIN层的MLP
            # MLP比单层Linear更强大，能学习更复杂的特征组合
            if i == 0:
                mlp = Sequential(
                    Linear(hidden_dim, hidden_dim),
                    ReLU(),
                    Linear(hidden_dim, hidden_dim)
                )
            else:
                mlp = Sequential(
                    Linear(hidden_dim, hidden_dim),
                    ReLU(),
                    Linear(hidden_dim, hidden_dim)
                )
            
            # GINConv: 图同构卷积层
            # train_eps: 是否学习ε参数（控制自环权重）
            self.convs.append(GINConv(mlp, train_eps=train_eps))
            self.batch_norms.append(BatchNorm1d(hidden_dim))
        
        # Dropout层
        self.dropout = Dropout(dropout_rate)
        
        # 全局池化层
        if pooling_type == 'mean':
            self.pool = global_mean_pool
        elif pooling_type == 'add':
            self.pool = global_add_pool
        elif pooling_type == 'max':
            self.pool = global_max_pool
        else:
            raise ValueError(f"不支持的池化类型: {pooling_type}")
        
        # MLP预测头
        mlp_layers = []
        mlp_input_dim = hidden_dim + (graph_feat_dim if use_graph_features_in_base else 0)
        
        for _ in range(num_mlp_layers - 1):
            mlp_layers.append(Linear(mlp_input_dim, hidden_dim // 2))
            mlp_layers.append(ReLU())
            mlp_layers.append(Dropout(dropout_rate))
            mlp_input_dim = hidden_dim // 2
        
        mlp_layers.append(Linear(mlp_input_dim, 1))
        self.mlp = Sequential(*mlp_layers)

        # 溶剂/条件校正头（可选）
        self.solvent_mlp = None
        if graph_feat_dim > 0 and use_solvent_mlp:
            self.solvent_mlp = Sequential(
                Linear(graph_feat_dim, hidden_dim // 2),
                ReLU(),
                Linear(hidden_dim // 2, 1)
            )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """权重初始化"""
        for m in self.modules():
            if isinstance(m, Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, edge_index, batch, graph_features=None, edge_attr=None):
        """
        前向传播（与GCN类似，但使用GIN卷积）
        """
        # 节点特征投影
        x = self.node_embedding(x)
        x = F.relu(x)
        
        # 多层GIN卷积
        for conv, bn in zip(self.convs, self.batch_norms):
            # GINConv执行：
            # 1. 求和聚合邻居特征（保留数量信息）
            # 2. 加上带权重的自身特征（(1+ε) * h_self）
            # 3. 通过MLP进行非线性变换
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
        
        # 全局池化
        x = self.pool(x, batch)

        gf = None
        if graph_features is not None:
            gf = graph_features.to(x.device, dtype=x.dtype)
            if gf.dim() == 1:
                gf = gf.unsqueeze(0)

        base_input = x
        if self.use_graph_features_in_base and (gf is not None):
            base_input = torch.cat([base_input, gf], dim=-1)

        pred = self.mlp(base_input)
        if (self.solvent_mlp is not None) and (gf is not None):
            pred = pred + self.solvent_mlp(gf)

        return pred.squeeze(-1)


def get_model(model_type: str = 'gcn', **kwargs) -> nn.Module:
    """
    工厂函数：根据类型创建模型
    
    Args:
        model_type: 模型类型 ('gcn' 或 'gin')
        **kwargs: 传递给模型构造函数的参数
    
    Returns:
        模型实例
    """
    if model_type.lower() == 'gcn':
        return GCNPredictor(**kwargs)
    elif model_type.lower() == 'gin':
        return GINPredictor(**kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}。请选择 'gcn' 或 'gin'")


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("测试: GNN模型")
    print("=" * 70)
    
    # 创建测试数据（模拟一个batch）
    from data_utils import smiles_to_graph
    
    # 测试分子
    test_smiles = ["CCO", "c1ccccc1", "CC(=O)O"]  # 乙醇、苯、乙酸
    graphs = [smiles_to_graph(s) for s in test_smiles]
    
    # 手动创建batch（模拟DataLoader的行为）
    from torch_geometric.data import Batch
    batch = Batch.from_data_list(graphs)
    
    print(f"\n测试数据:")
    print(f"  分子数: {batch.num_graphs}")
    print(f"  总原子数: {batch.x.shape[0]}")
    print(f"  节点特征维度: {batch.x.shape[1]}")
    
    # 测试GCN模型
    print("\n" + "=" * 70)
    print("测试: GCN模型")
    print("=" * 70)
    
    gcn_model = GCNPredictor(
        node_feature_dim=batch.x.shape[1],
        hidden_dim=64,
        num_gcn_layers=2,
        dropout_rate=0.3
    )
    
    print(f"模型结构:\n{gcn_model}")
    
    # 前向传播
    gcn_out = gcn_model(batch.x, batch.edge_index, batch.batch)
    print(f"\nGCN输出形状: {gcn_out.shape}")
    print(f"GCN预测值: {gcn_out.detach().numpy()}")
    
    # 测试GIN模型
    print("\n" + "=" * 70)
    print("测试: GIN模型")
    print("=" * 70)
    
    gin_model = GINPredictor(
        node_feature_dim=batch.x.shape[1],
        hidden_dim=64,
        num_gin_layers=2,
        dropout_rate=0.3
    )
    
    gin_out = gin_model(batch.x, batch.edge_index, batch.batch)
    print(f"\nGIN输出形状: {gin_out.shape}")
    print(f"GIN预测值: {gin_out.detach().numpy()}")
    
    # 计算模型参数量
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n" + "=" * 70)
    print("模型参数量统计")
    print("=" * 70)
    print(f"GCN模型参数量: {count_parameters(gcn_model):,}")
    print(f"GIN模型参数量: {count_parameters(gin_model):,}")
    
    print("\n[INFO] 模型模块测试完成!")
