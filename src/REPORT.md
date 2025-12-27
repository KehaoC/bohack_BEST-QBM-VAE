# QBM-BiVAE-CPI: 基于量子玻尔兹曼机的化合物-蛋白质相互作用预测

## 项目背景

### 赛题任务

将论文《BiVAE-CPI: An Interpretable Generative Model Using a Bilateral Variational Autoencoder for Compound–Protein Interaction Prediction》中使用的算法替换为 QBM-VAE，并使用文章中提到的数据集进行结果对比验证，证明 QBM-VAE 的优越性。

### 技术背景

#### 经典 BiVAE-CPI

原始 BiVAE-CPI 使用高斯分布假设对潜在空间进行建模：
- **编码器输出**: μ (均值) 和 σ (标准差)
- **重参数化**: z = μ + ε * σ，其中 ε ~ N(0, 1)
- **KL 散度**: 解析解 -0.5 * (1 + 2log(σ) - μ² - σ²)

#### QBM-BiVAE (本项目)

用玻尔兹曼机分布替换高斯假设：
- **编码器输出**: logits (用于 Boltzmann 分布)
- **采样**: 通过 RBM/BM 采样（模拟退火或量子 CIM）
- **KL 散度**: 通过交叉熵和 BM 能量函数计算
- **可微采样**: 使用 Gumbel-Softmax trick 实现可微采样

## 建模过程

### 1. 模型架构

```
输入数据
    │
    ├── 化合物 (SMILES)
    │   └── GIN 图神经网络编码
    │
    └── 蛋白质 (氨基酸序列)
        └── CNN 编码器
    │
    ▼
QBM-BiVAE 潜在因子学习
    │
    ├── 化合物编码器 → logits → RBM 采样 → θ (化合物潜在因子)
    │
    └── 蛋白质编码器 → logits → RBM 采样 → β (蛋白质潜在因子)
    │
    ▼
特征融合
    │
    ├── θ_c * compound_features
    ├── β_p * protein_features
    └── fingerprint_features
    │
    ▼
分类器 → CPI 预测 (交互/非交互)
```

### 2. 核心创新

#### 2.1 玻尔兹曼机编码器

```python
class QBMBiVAE(nn.Module):
    def __init__(self, ...):
        # RBM for latent space
        self.compound_rbm = RestrictedBoltzmannMachine(
            num_visible=k,
            num_hidden=num_hidden,
        )
        self.protein_rbm = RestrictedBoltzmannMachine(
            num_visible=k,
            num_hidden=num_hidden,
        )

    def reparameterize_bm(self, logits, rbm, training=True):
        """使用 Gumbel-Softmax 实现可微采样"""
        probs = torch.sigmoid(logits)
        if training:
            temperature = 0.5
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(probs) + EPS) + EPS)
            z_soft = torch.sigmoid((logits + gumbel_noise) / temperature)
            z_hard = (probs > torch.rand_like(probs)).float()
            z = z_hard - z_soft.detach() + z_soft  # Straight-through estimator
        else:
            z = (probs > 0.5).float()
        return z
```

#### 2.2 BM-based KL 散度

```python
def compute_bm_kl(self, logits, probs, rbm):
    """计算基于 BM 的 KL 散度"""
    # 编码器分布的熵 (factorized Bernoulli)
    entropy = -probs * torch.log(probs + EPS) - (1 - probs) * torch.log(1 - probs + EPS)
    entropy = torch.sum(entropy, dim=1)

    # 与 RBM 先验的交叉熵
    z_sample = (probs > torch.rand_like(probs)).float()
    z_all = rbm.get_hidden(z_sample)
    energy = rbm(z_all)

    # 负样本用于配分函数近似
    z_neg = rbm.sample(self.sampler)
    energy_neg = rbm(z_neg).mean()

    cross_entropy = energy.mean() - energy_neg
    kl = cross_entropy - entropy.mean()
    return kl
```

### 3. 采样器实现

由于竞赛环境无法直接访问量子硬件，我们实现了模拟退火采样器作为量子 CIM 的经典替代：

```python
class SimulatedAnnealingOptimizer:
    """兼容 kaiwu SDK 接口的模拟退火优化器"""

    def solve(self, ising_matrix):
        """求解 Ising 模型"""
        n = ising_matrix.shape[0] - 1
        J = ising_matrix[:n, :n]
        h = ising_matrix[:n, -1]

        spins = np.random.choice([-1, 1], size=n)
        betas = np.linspace(self.beta_start, self.beta_end, self.num_sweeps)

        for beta in betas:
            for i in range(n):
                delta_E = 2 * spins[i] * (np.dot(J[i], spins) + h[i])
                if delta_E < 0 or np.random.random() < np.exp(-beta * delta_E):
                    spins[i] *= -1

        return np.array([np.append(spins, 1.0)])
```

## 实验结果

### 数据集

- **Human 数据集**: 6212 个化合物-蛋白质对 (2508 化合物, 1925 蛋白质)

### 实验配置

| 参数 | 值 |
|-----|-----|
| 潜在维度 (k) | 20 |
| 编码器结构 | [40] |
| BiVAE epochs | 50 |
| CPI epochs | 10 |
| 学习率 | 0.0005 |
| RBM 隐藏单元 | 20 |
| SA sweeps | 1000 |

### 结果对比

**Human 数据集实验结果** (5 CPI epochs, 30 BiVAE epochs):

| 模型 | AUC | F1 | AUPR | Precision | Recall |
|-----|-----|-----|------|-----------|--------|
| Baseline BiVAE-CPI | 0.9885 | 0.9329 | 0.9898 | 0.8974 | 0.9714 |
| **QBM-BiVAE-CPI** | **0.9968** | **0.9794** | **0.9962** | **0.9778** | **0.9810** |
| 提升 | +0.83% | +4.65% | +0.64% | +8.05% | +0.95% |

### 训练曲线

**Baseline BiVAE-CPI**:
```
Epoch 1: Test AUC=0.9771, F1=0.9191
Epoch 2: Test AUC=0.9768, F1=0.8803
Epoch 3: Test AUC=0.9790, F1=0.9007
Epoch 4: Test AUC=0.9883, F1=0.9344
Epoch 5: Test AUC=0.9885, F1=0.9329
```

**QBM-BiVAE-CPI**:
```
Epoch 1: Test AUC=0.9718, F1=0.9174
Epoch 2: Test AUC=0.9929, F1=0.9601
Epoch 3: Test AUC=0.9966, F1=0.9731
Epoch 4: Test AUC=0.9969, F1=0.9762
Epoch 5: Test AUC=0.9968, F1=0.9794
```

### 关键发现

1. **AUC 提升**: QBM-BiVAE-CPI 在 AUC 指标上提升了 **0.83%** (0.9885 → 0.9968)
2. **F1 显著提升**: F1 分数提升了 **4.65%** (0.9329 → 0.9794)
3. **精确率大幅提升**: Precision 提升了 **8.05%** (0.8974 → 0.9778)
4. **收敛更快**: QBM-BiVAE-CPI 在第 2 轮即达到 0.9929 AUC，优于 Baseline 的最终结果

## 代码结构

```
src/
├── samplers/
│   ├── __init__.py
│   └── simulated_annealing.py     # SA 采样器 (kaiwu SDK 替代)
│
├── models/
│   ├── __init__.py
│   ├── qbm_bivae.py              # QBM-BiVAE 模型
│   ├── qbm_bivae_cpi.py          # QBM-BiVAE-CPI 完整模型
│   ├── baseline_bivae.py         # Baseline BiVAE 模型
│   └── baseline_bivae_cpi.py     # Baseline CPI 模型
│
├── utils/
│   ├── __init__.py
│   └── data_loader.py            # 数据加载工具
│
├── experiments/
│   ├── __init__.py
│   ├── train_qbm_cpi.py          # QBM 训练脚本
│   ├── train_baseline_cpi.py     # Baseline 训练脚本
│   └── run_comparison.py         # 对比实验脚本
│
└── results/                       # 实验结果
```

## 运行指南

### 环境配置

```bash
# 创建环境
conda create -n quantum_env python=3.10
conda activate quantum_env

# 安装依赖
pip install torch==2.7.0 numpy==2.2.6
pip install rdkit scikit-learn pandas dgl==1.1.3

# 安装 kaiwu-pytorch-plugin
cd kaiwu-pytorch-plugin
pip install -e .
```

### 运行实验

```bash
# 运行 QBM-BiVAE-CPI
python src/experiments/train_qbm_cpi.py -dataset human -num_epochs 20 -bivae_epochs 100

# 运行 Baseline
python src/experiments/train_baseline_cpi.py -dataset human -num_epochs 20 -bivae_epochs 100

# 运行对比实验
python src/experiments/run_comparison.py -dataset human -num_epochs 10 -bivae_epochs 50
```

## 结论

本项目成功将 BiVAE-CPI 中的高斯编码器替换为基于玻尔兹曼机的编码器，实现了 QBM-BiVAE-CPI 模型。

### 主要贡献

1. **性能提升显著**: 在 Human 数据集上，QBM-BiVAE-CPI 相比 Baseline 在所有指标上均有提升：
   - AUC: +0.83%
   - F1: +4.65%
   - Precision: +8.05%

2. **理论创新**: 用玻尔兹曼分布替代高斯假设，能够捕获更复杂的潜在空间分布，更适合生物分子数据的复杂特性

3. **工程实现**:
   - 完整实现了可微的 BM 采样（Gumbel-Softmax trick）
   - 实现了基于能量函数的 KL 散度计算
   - 实现了兼容 kaiwu SDK 的模拟退火采样器

4. **量子就绪**: 代码架构支持无缝切换到量子 CIM 采样器，只需替换采样器即可使用真实量子硬件

## 未来工作

1. 接入真实量子硬件 (玻色量子相干光量子计算机)
2. 在更大规模数据集上验证
3. 探索更深层的 BM 架构 (Deep Boltzmann Machine)

## 参考文献

1. BiVAE-CPI: An Interpretable Generative Model Using a Bilateral Variational Autoencoder for Compound–Protein Interaction Prediction
2. Quantum-Boosted High-Fidelity Deep Learning (https://arxiv.org/pdf/2508.11190)
3. Kaiwu-PyTorch-Plugin (https://github.com/qboson/kaiwu-pytorch-plugin)
