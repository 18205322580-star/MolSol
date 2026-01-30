"""
【化学背景解释】
本模块负责将化学分子的SMILES字符串转换为图神经网络可处理的图结构数据。

在化学中，分子天然就是一个图结构：
- 节点(Node)：原子（包含元素类型、电荷、杂化状态等属性）
- 边(Edge)：化学键（包含键类型、是否共轭等信息）

为什么用图表示分子？
传统方法（如分子指纹Morgan Fingerprints）将分子编码为固定长度的向量，但会丢失
分子的拓扑结构信息。而图神经网络保留了原子的连接关系，能够学习"原子环境"对性质的影响。

例如：溶解度与分子中亲水基团（-OH, -NH2）和疏水基团（芳香环、长链烷基）的分布密切相关，
图结构能够捕捉这些基团的空间关系。
"""

import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from torch_geometric.data import Data, DataLoader
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Optional
import os
import urllib.request


# ==========================================================================
# 溶剂/条件特征（图级特征）
# ==========================================================================

_SOLVENT_PROPS_CACHE = None


def _load_solvent_properties(solvent_properties_path: str = os.path.join('data', 'solvent_properties.csv')) -> pd.DataFrame:
    """加载溶剂属性表并缓存。"""
    global _SOLVENT_PROPS_CACHE
    if _SOLVENT_PROPS_CACHE is not None:
        return _SOLVENT_PROPS_CACHE

    if os.path.exists(solvent_properties_path):
        df = pd.read_csv(solvent_properties_path)
        if 'solvent' in df.columns:
            df['solvent'] = df['solvent'].astype(str)
        _SOLVENT_PROPS_CACHE = df
    else:
        _SOLVENT_PROPS_CACHE = pd.DataFrame(columns=['solvent', 'dielectric', 'protic', 'hbd', 'hba', 'miscible_with_water'])
    return _SOLVENT_PROPS_CACHE


def get_solvent_feature_vector(solvent: Optional[str] = None,
                              dielectric: Optional[float] = None,
                              temp: float = 25.0,
                              solvent_smiles: Optional[str] = None,
                              solvent_properties_path: str = os.path.join('data', 'solvent_properties.csv')) -> torch.Tensor:
    """构建图级溶剂/条件特征向量。

    目前采用一个简单但更物理可解释的向量：
    [dielectric, protic, hbd, hba, miscible_with_water, temp, solv_mw, solv_tpsa, solv_logp, solv_heavy]

    - dielectric: 介电常数
    - protic/hbd/hba: 是否为质子性/氢键供体/氢键受体（0/1）
    - miscible_with_water: 与水是否完全互溶（0/1）
    - temp: 摄氏温度
    - solv_mw/tpsa/logp/heavy: 从溶剂SMILES计算的基础结构描述符（有则填，无则为0）
    """
    diel = None
    protic = 0.0
    hbd = 0.0
    hba = 0.0
    miscible = 0.0
    solv_mw = 0.0
    solv_tpsa = 0.0
    solv_logp = 0.0
    solv_heavy = 0.0

    if dielectric is not None and not pd.isna(dielectric):
        diel = float(dielectric)

    if solvent is not None:
        df = _load_solvent_properties(solvent_properties_path)
        if not df.empty and 'solvent' in df.columns:
            row = df[df['solvent'].str.lower() == str(solvent).lower()]
            if not row.empty:
                if diel is None and 'dielectric' in row.columns and not pd.isna(row['dielectric'].iloc[0]):
                    diel = float(row['dielectric'].iloc[0])
                if 'protic' in row.columns and not pd.isna(row['protic'].iloc[0]):
                    protic = float(row['protic'].iloc[0])
                if 'hbd' in row.columns and not pd.isna(row['hbd'].iloc[0]):
                    hbd = float(row['hbd'].iloc[0])
                if 'hba' in row.columns and not pd.isna(row['hba'].iloc[0]):
                    hba = float(row['hba'].iloc[0])
                if 'miscible_with_water' in row.columns and not pd.isna(row['miscible_with_water'].iloc[0]):
                    miscible = float(row['miscible_with_water'].iloc[0])
                if solvent_smiles is None and 'smiles' in row.columns and not pd.isna(row['smiles'].iloc[0]):
                    solvent_smiles = str(row['smiles'].iloc[0])

    # 兜底策略（很关键）：
    # - 若 solvent 未提供：默认按“水”处理（兼容旧的水相数据集）
    # - 若 solvent 提供但表中查不到：不要强行当作水；用“未知溶剂”的零向量更安全
    if diel is None:
        if solvent is None:
            diel = 78.5
            protic = 1.0
            hbd = 1.0
            hba = 1.0
            miscible = 1.0
        else:
            diel = 0.0
            protic = 0.0
            hbd = 0.0
            hba = 0.0
            miscible = 0.0

    # 溶剂结构描述符（如果有 SMILES）
    if solvent_smiles is not None and str(solvent_smiles).strip() != '':
        try:
            mol = Chem.MolFromSmiles(str(solvent_smiles))
            if mol is not None:
                solv_mw = float(Descriptors.MolWt(mol)) / 200.0
                solv_tpsa = float(Descriptors.TPSA(mol)) / 100.0
                # MolLogP 在 Descriptors 里也有
                solv_logp = float(Descriptors.MolLogP(mol)) / 10.0
                solv_heavy = float(mol.GetNumHeavyAtoms()) / 50.0
        except Exception:
            pass

    return torch.tensor([
        float(diel), float(protic), float(hbd), float(hba), float(miscible), float(temp),
        float(solv_mw), float(solv_tpsa), float(solv_logp), float(solv_heavy)
    ], dtype=torch.float)


def parse_censored_numeric(value) -> Optional[float]:
    """解析可能含有截断符号的数值，如 '<-6.0' 或 '>1.2'。

    按用户需求：将截断标签直接当作截断值（不做区间/删失建模）。
    """
    if value is None:
        return None
    if isinstance(value, (float, int, np.floating, np.integer)):
        if pd.isna(value):
            return None
        return float(value)

    s = str(value).strip()
    if s == '' or s.lower() in {'nan', 'none'}:
        return None

    if s[0] in {'<', '>'}:
        s = s[1:].strip()

    try:
        return float(s)
    except Exception:
        return None

# ============================================================================
# 第一部分：原子特征编码（节点特征）
# ============================================================================

# 定义常见的原子类型列表（有机化学中最常见的元素）
# 选择依据：ESOL数据集是有机小分子，主要包含C、H、O、N、S、P、卤素等
ATOM_LIST = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca',
             'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag',
             'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni',
             'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'W', 'Ru', 'Nb',
             'Re', 'Te', 'Rh', 'Tc', 'Ba', 'Bi', 'Hf', 'Cs', 'Ta', 'W', 'Ir',
             'Os', 'U', ' unknown']

# 原子的杂化状态类型（决定分子的几何构型）
HYBRIDIZATION_TYPES = [
    Chem.rdchem.HybridizationType.SP,      # 线性，如炔烃
    Chem.rdchem.HybridizationType.SP2,     # 平面三角，如烯烃、芳香环
    Chem.rdchem.HybridizationType.SP3,     # 四面体，如烷烃
    Chem.rdchem.HybridizationType.SP3D,    # 三角双锥
    Chem.rdchem.HybridizationType.SP3D2,   # 八面体
    Chem.rdchem.HybridizationType.UNSPECIFIED,  # 未指定
    Chem.rdchem.HybridizationType.S,       # s轨道
]

# 化学键类型（边特征）
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,    # 单键
    Chem.rdchem.BondType.DOUBLE,    # 双键
    Chem.rdchem.BondType.TRIPLE,    # 三键
    Chem.rdchem.BondType.AROMATIC,  # 芳香键
]


def one_hot_encode(value, allowed_set):
    """
    独热编码函数：将离散类别转换为二进制向量
    
    化学意义：例如将原子类型'C'编码为[1,0,0,...]，'O'编码为[0,1,0,...]
    这样做是因为神经网络无法直接处理字符串类别，需要数值化表示
    
    Args:
        value: 需要编码的值
        allowed_set: 允许的取值集合
    
    Returns:
        独热编码后的列表，如果value不在allowed_set中，则全为0
    """
    encoding = [0] * len(allowed_set)
    if value in allowed_set:
        encoding[allowed_set.index(value)] = 1
    return encoding


def get_atom_features(atom):
    """
    提取原子的特征向量（节点特征）
    
    【化学意义】每个原子的特征描述了它在分子中的"身份"和"化学环境"，
    这些特征会影响该原子对分子整体性质（如溶解度）的贡献。
    
    例如：
    - 氧原子通常形成氢键，增加水溶性
    - 芳香环上的碳与脂肪链上的碳对溶解度的贡献不同
    - 带正电的氮（如铵离子）与中性氮的溶解度特性差异很大
    
    Args:
        atom: RDKit的Atom对象
    
    Returns:
        特征向量（numpy数组），维度约70维
    """
    features = []
    
    # 1. 原子类型独热编码（约60维）
    # 化学意义：不同元素有不同的电负性、原子半径，直接影响分子间作用力
    atom_symbol = atom.GetSymbol()
    features.extend(one_hot_encode(atom_symbol, ATOM_LIST))
    
    # 2. 原子序数（归一化）
    # 化学意义：原子序数决定了电子排布，进而决定化学性质
    features.append(atom.GetAtomicNum() / 100.0)  # 除以100进行归一化
    
    # 3. 原子质量（归一化）
    # 化学意义：影响分子量和分子运动
    features.append(atom.GetMass() / 100.0)
    
    # 4. 杂化状态独热编码（7维）
    # 化学意义：杂化状态决定键角和分子几何形状
    # SP2杂化的原子通常在芳香环中，影响分子的疏水性
    features.extend(one_hot_encode(atom.GetHybridization(), HYBRIDIZATION_TYPES))
    
    # 5. 形式电荷（归一化）
    # 化学意义：电荷影响分子的极性和溶解度
    # 带电分子通常比中性分子更易溶于水
    features.append(atom.GetFormalCharge() / 10.0)
    
    # 6. 自由基电子数
    # 化学意义：自由基具有高反应活性
    features.append(atom.GetNumRadicalElectrons())
    
    # 7. 是否在芳香环中（0或1）
    # 化学意义：芳香性影响分子的疏水性和堆积方式
    # 芳香环通常是疏水的，会降低水溶性
    features.append(int(atom.GetIsAromatic()))
    
    # 8. 连接的氢原子数（归一化）
    # 化学意义：氢原子可以形成氢键，增加水溶性
    # -OH和-NH2基团中的H是重要的氢键供体
    features.append(atom.GetTotalNumHs() / 8.0)
    
    # 9. 价电子数（归一化）
    # 化学意义：价电子参与成键，决定化学键的饱和程度
    features.append(atom.GetTotalValence() / 8.0)
    
    # 10. 原子度数（连接的键数，归一化）
    # 化学意义：反映原子在分子骨架中的位置
    # 末端原子（如甲基）与中心原子的环境不同
    features.append(atom.GetDegree() / 6.0)
    
    # 11. 是否在环中（0或1）
    # 化学意义：环状结构影响分子的刚性和溶解度
    features.append(int(atom.IsInRing()))
    
    return np.array(features, dtype=np.float32)


def get_bond_features(bond):
    """
    提取化学键的特征向量（边特征）
    
    【化学意义】化学键不仅连接原子，还携带重要的化学信息：
    - 双键比单键更短、更强，影响分子的极性
    - 芳香键具有特殊的电子离域性质
    - 共轭体系影响分子的光化学性质和反应性
    
    Args:
        bond: RDKit的Bond对象
    
    Returns:
        边特征向量（numpy数组）
    """
    features = []
    
    # 1. 键类型独热编码（4维）
    # 化学意义：单键、双键、三键、芳香键的电子云密度不同
    features.extend(one_hot_encode(bond.GetBondType(), BOND_TYPES))
    
    # 2. 是否共轭（0或1）
    # 化学意义：共轭体系中的电子可以离域，影响分子的稳定性和反应性
    # 例如：共轭双烯与孤立双烯的化学性质差异很大
    features.append(int(bond.GetIsConjugated()))
    
    # 3. 是否在环中（0或1）
    # 化学意义：环中的键与链中的键在构象灵活性上不同
    features.append(int(bond.IsInRing()))
    
    # 4. 是否为立体化学键（0或1）
    # 化学意义：E/Z异构或顺反异构可能影响分子间相互作用
    features.append(int(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE))
    
    return np.array(features, dtype=np.float32)


# ============================================================================
# 第二部分：SMILES到图的转换
# ============================================================================

def smiles_to_graph(smiles: str, target_value: Optional[float] = None) -> Optional[Data]:
    """
    将SMILES字符串转换为PyTorch Geometric的图数据对象
    
    【化学背景】SMILES是一种用文本表示分子结构的线性标记法，例如：
    - 水的SMILES: "O"
    - 乙醇的SMILES: "CCO"
    - 苯的SMILES: "c1ccccc1"（小写c表示芳香碳）
    
    转换过程：
    SMILES → RDKit分子对象 → 提取原子和键信息 → 构建图结构
    
    【图结构说明】
    - x: 节点特征矩阵 [num_atoms, num_node_features]
    - edge_index: 边连接关系 [2, num_edges]，COO格式（稀疏矩阵存储）
    - edge_attr: 边特征矩阵 [num_edges, num_edge_features]
    - y: 目标值（溶解度logS）
    
    Args:
        smiles: 分子的SMILES字符串
        target_value: 目标溶解度值（logS），用于训练数据
    
    Returns:
        PyG的Data对象，如果SMILES无效则返回None
    """
    # 使用RDKit将SMILES解析为分子对象
    # Sanitize=True会进行化学合理性检查（如价键规则）
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    
    # 如果SMILES无效（如化学上不合理），返回None
    if mol is None:
        return None
    
    # 添加氢原子（显式表示）
    # 化学意义：氢原子虽然小，但对溶解度很重要（氢键供体）
    # 默认SMILES通常省略氢，需要显式添加
    mol = Chem.AddHs(mol)
    
    # 计算2D坐标（用于可视化，可选）
    AllChem.Compute2DCoords(mol)
    
    # ==================== 提取节点特征 ====================
    atom_features_list = []
    for atom in mol.GetAtoms():
        # 为每个原子提取特征向量
        atom_features_list.append(get_atom_features(atom))
    
    # 将节点特征列表转换为PyTorch张量
    # x的形状: [num_atoms, num_features]
    x = torch.tensor(np.array(atom_features_list), dtype=torch.float)
    
    # ==================== 提取边特征和连接关系 ====================
    edge_indices = []  # 存储边的连接关系
    edge_attrs = []    # 存储边的特征
    
    for bond in mol.GetBonds():
        # 获取边的两个端点的索引
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        # 提取边的特征
        bond_feature = get_bond_features(bond)
        
        # 无向图需要添加两个方向的边（i→j 和 j→i）
        # 原因：图卷积需要双向信息传递
        edge_indices.append([i, j])
        edge_indices.append([j, i])
        
        # 两个方向的边具有相同的特征
        edge_attrs.append(bond_feature)
        edge_attrs.append(bond_feature)
    
    # 转换为PyTorch张量
    # edge_index的形状: [2, num_edges]
    # COO格式：第一行是源节点索引，第二行是目标节点索引
    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    
    # edge_attr的形状: [num_edges, num_edge_features]
    edge_attr = torch.tensor(np.array(edge_attrs), dtype=torch.float)
    
    # ==================== 构建PyG Data对象 ====================
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    
    # 添加SMILES字符串（用于后续分析和调试）
    data.smiles = smiles
    
    # 添加目标值（如果是训练数据）
    if target_value is not None:
        # y的形状: [1]，溶解度值
        data.y = torch.tensor([target_value], dtype=torch.float)
    
    # 添加分子大小信息（用于batching时的padding参考）
    data.num_nodes = mol.GetNumAtoms()
    
    return data


# ============================================================================
# 第三部分：数据集加载与处理
# ============================================================================

def download_esol_dataset(save_path: str = "data/esol.csv") -> pd.DataFrame:
    """
    下载ESOL数据集（水溶解度数据集）
    
    【数据集介绍】
    ESOL (Estimated SOLubility) 是分子溶解度预测的经典基准数据集：
    - 样本数：1128个有机小分子
    - 目标值：水溶解度（logS，S的单位是mol/L）
    - 溶解度范围：约-12到2 log(mol/L)
    - 来源：Delaney, J. S. (2004). ESOL: Estimating aqueous solubility directly from molecular structure
    
    溶解度数值解释：
    - logS > 0：高溶解度（>1 mol/L，如甲醇、乙醇）
    - -2 < logS < 0：中等溶解度
    - logS < -4：低溶解度（难溶，如许多药物分子）
    
    Args:
        save_path: 数据保存路径
    
    Returns:
        pandas DataFrame包含SMILES和溶解度数据
    """
    # 如果数据已存在，直接读取
    if os.path.exists(save_path):
        print(f"[INFO] 加载本地数据集: {save_path}")
        return pd.read_csv(save_path)
    
    # 从网络下载ESOL数据集（DeepChem提供）
    # ESOL是公开数据集，可用于学术研究
    url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
    
    print(f"[INFO] 正在下载ESOL数据集...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"[INFO] 数据集已保存到: {save_path}")
    except Exception as e:
        print(f"[ERROR] 下载失败: {e}")
        print("[INFO] 尝试使用备用数据源...")
        # 备用：使用sklearn的fetch_openml（如果可用）
        raise
    
    return pd.read_csv(save_path)


def load_esol_dataset(test_size: float = 0.1, val_size: float = 0.1, 
                      random_state: int = 42, max_samples: Optional[int] = None) -> Tuple:
    """
    加载并划分ESOL数据集
    
    【划分策略】
    采用8:1:1的划分比例（训练:验证:测试）
    - 训练集（80%）：用于模型参数学习
    - 验证集（10%）：用于超参数调优和早停
    - 测试集（10%）：用于最终性能评估（模拟未见数据）
    
    划分方式：随机划分（random_split）
    注意：对于分子数据集，有时需要考虑骨架划分（scaffold split）以避免数据泄露，
    但ESOL数据集较小，随机划分是标准做法。
    
    Args:
        test_size: 测试集比例
        val_size: 验证集比例（从训练集中再划分）
        random_state: 随机种子（保证可重复性）
        max_samples: 最大样本数（用于快速测试，None表示使用全部）
    
    Returns:
        (train_graphs, val_graphs, test_graphs, train_df, val_df, test_df)
    """
    # 下载并加载数据
    df = download_esol_dataset()
    
    print(f"[INFO] 原始数据集大小: {len(df)}")
    
    # 限制样本数（用于快速测试）
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=random_state)
        print(f"[INFO] 使用子集进行测试: {len(df)}个样本")
    
    # ESOL数据集的列名说明：
    # - smiles: 分子的SMILES字符串
    # - ESOL predicted log solubility in mols per litre: 目标溶解度值（logS）
    smiles_list = df['smiles'].values
    
    # 注意：列名可能有空格，需要正确处理
    target_col = 'ESOL predicted log solubility in mols per litre'
    if target_col not in df.columns:
        # 尝试其他可能的列名
        possible_cols = [col for col in df.columns if 'solubility' in col.lower()]
        if possible_cols:
            target_col = possible_cols[0]
        else:
            raise ValueError(f"找不到溶解度列。可用列: {df.columns.tolist()}")
    
    target_list = df[target_col].values
    
    # ==================== 将SMILES转换为图 ====================
    print("[INFO] 正在将SMILES转换为图结构...")
    graphs = []
    valid_indices = []
    
    for idx, (smiles, target) in enumerate(zip(smiles_list, target_list)):
        # 显示进度
        if (idx + 1) % 100 == 0:
            print(f"  进度: {idx + 1}/{len(smiles_list)}")
        
        # 转换为图
        graph = smiles_to_graph(smiles, target)
        
        if graph is not None:
            # 附加图级溶剂/条件特征（ESOL默认使用水，25°C）
            graph.graph_features = get_solvent_feature_vector(solvent='water', temp=25.0)
            graphs.append(graph)
            valid_indices.append(idx)
    
    print(f"[INFO] 成功转换: {len(graphs)}/{len(smiles_list)} 个分子")
    
    # 过滤掉无效的分子
    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    
    # ==================== 数据集划分 ====================
    # 第一步：划分训练集和临时测试集（90% vs 10%）
    train_graphs, temp_graphs, train_idx, temp_idx = train_test_split(
        graphs, range(len(graphs)), 
        test_size=test_size, 
        random_state=random_state
    )
    
    # 第二步：从临时测试集中划分验证集和测试集（各5%，总共10%）
    # 实际上是从90%中再划分出10%作为验证集，剩下80%训练集
    val_ratio = val_size / (1 - test_size)  # 验证集在剩余数据中的比例
    train_graphs, val_graphs, train_idx2, val_idx = train_test_split(
        train_graphs, train_idx,
        test_size=val_ratio,
        random_state=random_state
    )
    
    # 获取对应的DataFrame子集
    train_df = df_valid.iloc[train_idx2].reset_index(drop=True)
    val_df = df_valid.iloc[val_idx].reset_index(drop=True)
    test_df = df_valid.iloc[temp_idx].reset_index(drop=True)
    
    print(f"[INFO] 数据集划分完成:")
    print(f"  - 训练集: {len(train_graphs)} 个样本 ({len(train_graphs)/len(graphs)*100:.1f}%)")
    print(f"  - 验证集: {len(val_graphs)} 个样本 ({len(val_graphs)/len(graphs)*100:.1f}%)")
    print(f"  - 测试集: {len(temp_graphs)} 个样本 ({len(temp_graphs)/len(graphs)*100:.1f}%)")
    
    return train_graphs, val_graphs, temp_graphs, train_df, val_df, test_df


def load_combined_dataset(combined_path: str = "data/combined_with_solvent_props.csv",
                          test_size: float = 0.1, val_size: float = 0.1,
                          random_state: int = 42, max_samples: Optional[int] = None) -> Tuple:
    """
    加载合并的溶解度数据集（ESOL + AqSolDB），并将溶剂/条件特征合并到图数据中。

    每个返回的PyG `Data`对象将包含：
    - 节点特征 `x` 和边 `edge_index/edge_attr`（由`smiles_to_graph`生成）
    - 目标值 `y`（logS）
    - 图级特征 `graph_features`（包含 `[dielectric, temp]`）

    Args:
        combined_path: 合并数据集的CSV路径（由scripts/merge_solvent_dielectric.py生成）
        test_size: 测试集比例
        val_size: 验证集比例（相对于剩余数据）
        random_state: 随机种子
        max_samples: 最大样本数（None表示使用全部）

    Returns:
        (train_graphs, val_graphs, test_graphs, train_df, val_df, test_df)
    """
    if not os.path.exists(combined_path):
        raise SystemExit(f'合并后的数据集未找到: {combined_path}')

    df = pd.read_csv(combined_path)
    print(f"[INFO] 加载合并数据集: {combined_path} (共 {len(df)} 行)")

    # 限制样本数用于快速测试
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=random_state).reset_index(drop=True)
        print(f"[INFO] 使用子集进行测试: {len(df)} 个样本")

    # 关键列名
    if 'smiles' not in df.columns:
        raise ValueError('合并数据集中缺少 `smiles` 列')
    if 'logS' not in df.columns:
        # 尝试寻找可能的溶解度列名
        possible = [c for c in df.columns if 'log' in c.lower() or 'sol' in c.lower()]
        if possible:
            target_col = possible[0]
            print(f"[WARN] 使用检测到的目标列: {target_col}")
        else:
            raise ValueError('找不到溶解度目标列（如 `logS`）')
    else:
        target_col = 'logS'

    # 处理缺失的溶剂特征
    if 'dielectric' not in df.columns:
        print('[WARN] 合并数据集中未发现 `dielectric` 列，将默认置为 0.0')
        df['dielectric'] = 0.0

    if 'temp' not in df.columns:
        print('[WARN] 合并数据集中未发现 `temp` 列，将默认置为 25.0°C')
        df['temp'] = 25.0

    smiles_list = df['smiles'].values
    target_list = df[target_col].values
    dielectric_list = df['dielectric'].fillna(0.0).values.astype(float)
    temp_list = df['temp'].fillna(25.0).values.astype(float)
    solvent_list = df['solvent'].values if 'solvent' in df.columns else [None] * len(df)
    solvent_smiles_list = df['solvent_smiles'].values if 'solvent_smiles' in df.columns else [None] * len(df)

    # 将每个样本转换为图，并附加图级特征
    print('[INFO] 将合并数据集转换为图结构并附加溶剂特征...')
    graphs = []
    valid_indices = []

    for idx, (smiles, target, diel, temp, solvent, solvent_smiles) in enumerate(
        zip(smiles_list, target_list, dielectric_list, temp_list, solvent_list, solvent_smiles_list)
    ):
        if (idx + 1) % 500 == 0:
            print(f"  进度: {idx + 1}/{len(smiles_list)}")

        parsed_target = parse_censored_numeric(target)
        graph = smiles_to_graph(smiles, float(parsed_target) if parsed_target is not None else None)
        if graph is None:
            continue

        # 添加图级特征（溶剂/条件向量）
        graph.graph_features = get_solvent_feature_vector(
            solvent=solvent,
            dielectric=float(diel),
            temp=float(temp),
            solvent_smiles=solvent_smiles
        )

        graphs.append(graph)
        valid_indices.append(idx)

    print(f"[INFO] 成功转换: {len(graphs)}/{len(smiles_list)} 个有效分子")

    # 过滤DataFrame并划分
    df_valid = df.iloc[valid_indices].reset_index(drop=True)

    # 划分训练/临时测试
    train_graphs, temp_graphs, train_idx, temp_idx = train_test_split(
        graphs, range(len(graphs)), test_size=test_size, random_state=random_state
    )

    val_ratio = val_size / (1 - test_size)
    train_graphs, val_graphs, train_idx2, val_idx = train_test_split(
        train_graphs, train_idx, test_size=val_ratio, random_state=random_state
    )

    train_df = df_valid.iloc[train_idx2].reset_index(drop=True)
    val_df = df_valid.iloc[val_idx].reset_index(drop=True)
    test_df = df_valid.iloc[temp_idx].reset_index(drop=True)

    print(f"[INFO] 合并数据集划分完成:")
    print(f"  - 训练集: {len(train_graphs)} 个样本 ({len(train_graphs)/len(graphs)*100:.1f}%)")
    print(f"  - 验证集: {len(val_graphs)} 个样本 ({len(val_graphs)/len(graphs)*100:.1f}%)")
    print(f"  - 测试集: {len(temp_graphs)} 个样本 ({len(temp_graphs)/len(graphs)*100:.1f}%)")

    return train_graphs, val_graphs, temp_graphs, train_df, val_df, test_df


def create_data_loaders(train_graphs, val_graphs, test_graphs, 
                        batch_size: int = 64, num_workers: int = 0) -> Tuple:
    """
    创建PyTorch Geometric的DataLoader
    
    【Batching原理】
    分子图的大小各不相同（不同分子有不同数量的原子），这带来了挑战：
    传统神经网络需要固定大小的输入，但分子图是变长的。
    
    PyG的解决方案：
    将多个小图拼接成一个大图（disjoint union），而不是padding。
    例如：分子A（10个原子）和分子B（15个原子）拼接后变成一个大图（25个原子），
    但两者之间没有边连接，保持各自的独立性。
    
    这种方法的优点：
    1. 不需要padding，节省内存
    2. 可以并行处理多个分子
    3. 保持每个分子的图结构完整性
    
    Args:
        train_graphs: 训练集图列表
        val_graphs: 验证集图列表
        test_graphs: 测试集图列表
        batch_size: 批量大小
        num_workers: 数据加载的并行进程数
    
    Returns:
        (train_loader, val_loader, test_loader)
    """
    # 创建DataLoader
    # shuffle=True: 训练时打乱数据顺序，有助于模型泛化
    # shuffle=False: 验证/测试时保持顺序，便于结果复现
    
    train_loader = DataLoader(
        train_graphs, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_graphs, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_graphs, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    print(f"[INFO] DataLoader创建完成:")
    print(f"  - Batch size: {batch_size}")
    print(f"  - 训练批次: {len(train_loader)}")
    print(f"  - 验证批次: {len(val_loader)}")
    print(f"  - 测试批次: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader


# ============================================================================
# 第四部分：邻接矩阵可视化（用于理解）
# ============================================================================

def get_adjacency_matrix(data: Data) -> np.ndarray:
    """
    从PyG的edge_index构建邻接矩阵
    
    【化学意义】邻接矩阵A描述了分子中原子之间的连接关系：
    - A[i][j] = 1 表示原子i和原子j之间有化学键
    - A[i][j] = 0 表示没有直接连接
    
    邻接矩阵是对称的（无向图），对角线为0（原子不自连）。
    
    在图卷积中，邻接矩阵用于定义"邻居"：
    每个原子的特征更新依赖于其邻居的特征（消息传递）。
    
    Args:
        data: PyG的Data对象
    
    Returns:
        邻接矩阵（numpy数组）
    """
    num_nodes = data.num_nodes
    adj = np.zeros((num_nodes, num_nodes), dtype=np.int32)
    
    # edge_index的形状是[2, num_edges]
    # 第一行是源节点，第二行是目标节点
    edge_index = data.edge_index.numpy()
    
    for i in range(edge_index.shape[1]):
        src = edge_index[0, i]
        dst = edge_index[1, i]
        adj[src, dst] = 1
    
    return adj


def print_molecule_graph_info(data: Data, max_atoms: int = 20):
    """
    打印分子图的信息（用于调试和理解）
    
    Args:
        data: PyG的Data对象
        max_atoms: 最大显示的原子数
    """
    print("=" * 60)
    print("分子图信息")
    print("=" * 60)
    print(f"SMILES: {data.smiles}")
    print(f"原子数 (节点数): {data.num_nodes}")
    print(f"化学键数 (边数/2): {data.edge_index.shape[1] // 2}")  # 除以2因为是无向图
    print(f"节点特征维度: {data.x.shape[1]}")
    print(f"边特征维度: {data.edge_attr.shape[1]}")
    
    if hasattr(data, 'y'):
        print(f"溶解度 (logS): {data.y.item():.3f}")
    
    # 显示邻接矩阵（只显示前max_atoms个原子）
    if data.num_nodes <= max_atoms:
        print(f"\n邻接矩阵 ({data.num_nodes}x{data.num_nodes}):")
        adj = get_adjacency_matrix(data)
        print(adj)
    else:
        print(f"\n邻接矩阵太大 ({data.num_nodes}x{data.num_nodes})，只显示前{max_atoms}个原子:")
        adj = get_adjacency_matrix(data)
        print(adj[:max_atoms, :max_atoms])
    
    print("=" * 60)


# ============================================================================
# 第五部分：主函数（测试用）
# ============================================================================

if __name__ == "__main__":
    """
    测试数据预处理模块
    """
    print("=" * 70)
    print("测试: SMILES到图的转换")
    print("=" * 70)
    
    # 测试一些常见分子的SMILES
    test_molecules = [
        ("O", "水"),
        ("CCO", "乙醇"),
        ("c1ccccc1", "苯"),
        ("CC(=O)Oc1ccccc1C(=O)O", "阿司匹林"),
        ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "咖啡因"),
    ]
    
    for smiles, name in test_molecules:
        print(f"\n测试分子: {name}")
        print(f"SMILES: {smiles}")
        
        # 转换为图
        data = smiles_to_graph(smiles)
        
        if data is not None:
            print_molecule_graph_info(data)
        else:
            print("[ERROR] SMILES解析失败")
    
    print("\n" + "=" * 70)
    print("测试: 完整数据集加载")
    print("=" * 70)
    
    # 加载完整数据集（使用少量样本进行快速测试）
    train_graphs, val_graphs, test_graphs, train_df, val_df, test_df = load_esol_dataset(
        max_samples=100  # 先用100个样本测试
    )
    
    # 创建DataLoader
    train_loader, val_loader, test_loader = create_data_loaders(
        train_graphs, val_graphs, test_graphs, batch_size=32
    )
    
    # 测试一个batch
    print("\n" + "=" * 70)
    print("测试: 一个Batch的数据格式")
    print("=" * 70)
    
    for batch in train_loader:
        print(f"Batch类型: {type(batch)}")
        print(f"Batch.x (节点特征): {batch.x.shape}")
        print(f"Batch.edge_index (边索引): {batch.edge_index.shape}")
        print(f"Batch.edge_attr (边特征): {batch.edge_attr.shape}")
        print(f"Batch.y (目标值): {batch.y.shape}")
        print(f"Batch.batch (批次分配): {batch.batch.shape}")
        print(f"本批次分子数: {batch.num_graphs}")
        break  # 只显示第一个batch
    
    print("\n[INFO] 数据预处理模块测试完成!")
