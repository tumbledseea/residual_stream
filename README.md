# 复现 Analysing the Residual Stream of Language Models Under Knowledge Conflicts


# 论文复现：Analysing the Residual Stream of Language Models Under Knowledge Conflicts

本项目复现了论文《Analysing the Residual Stream of Language Models Under Knowledge Conflicts》（arXiv:2410.16090）的核心实验。

## 论文简介

该论文研究了大语言模型在面对知识冲突时（参数知识 vs 上下文知识）的内部机制，通过分析残差流（Residual Stream）来：

1. **检测知识冲突**：模型能否在中间层识别冲突信号
2. **预测知识选择**：能否预测模型将使用哪个知识源

## 方法概述

### 核心技术

1. **残差流分析**
   - 提取每层的hidden states, MLP activations, Self-Attention activations
   - 关注最后一个token位置的激活（用于生成第一个token）

2. **线性探测（Linear Probing）**
   - 使用逻辑回归: $P(y=1|x) = \sigma(x \mathbf{W})$
   - L1正则化: $\mathcal{L} = -\log P(y=y_i) + \lambda \|\mathbf{W}\|_1$（$\lambda=3×10^{-4}$）

3. **偏度分析（Skewness Analysis）**
   - Kurtosis（峰度）
   - Hoyer指数
   - Gini系数

### 实验设计

#### 实验1：知识冲突检测
- 创建两组数据：
  - $D_{e_C}$: question + conflict evidence
  - $D_{e_M}$: question + memory evidence
- 训练探测器分类激活来自哪组
- 论文发现：冲突信号在第13-14层最强

#### 实验2：知识源预测
- 将$D_{e_C}$分为：
  - $D_{a_C}^{e_C}$: 模型使用上下文知识
  - $D_{a_M}^{e_C}$: 模型使用参数知识
- 分析残差流偏度差异
- 训练探测器预测模型行为
- 论文发现：使用上下文知识时，残差流显示更高的偏度（从第17层开始）

## 项目结构

```
residual_stream/
├── config.py                           # 配置文件
├── data_loader.py                      # 数据加载模块
├── residual_stream_extractor.py       # 残差流提取
├── linear_probe.py                     # 线性探测器
├── experiment_conflict_detection.py   # 实验1: 冲突检测
├── experiment_knowledge_selection.py  # 实验2: 知识源预测
├── main.py                             # 主运行脚本
├── README.md                           # 本文件
└── requirements.txt                    # 依赖包
```

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- PyTorch
- Transformers
- scikit-learn
- scipy
- matplotlib
- tqdm

## 数据集准备

论文使用了三个数据集：
- **NQSwap**: 基于Natural Questions的知识冲突数据集
- **MACNoise**: 带有噪声的冲突数据集
- **ConflictQA**: 知识冲突问答数据集

数据格式（每个实例需要包含）：
```json
{
  "question": "问题",
  "evidence_memory": "支持记忆知识的证据",
  "evidence_conflict": "与记忆知识冲突的证据",
  "answer_memory": "基于记忆的答案",
  "answer_conflict": "基于冲突证据的答案"
}
```

将数据集放在 `./data/` 目录下，例如 `./data/nqswap.json`

## 使用方法

### 快速开始

运行所有实验（使用默认配置）：

```bash
python main.py
```

### 自定义实验

#### 1. 只运行知识冲突检测实验

```bash
python main.py --experiment conflict_detection \
               --model_name meta-llama/Meta-Llama-3-8B \
               --dataset_name nqswap \
               --num_seeds 20
```

#### 2. 只运行知识源预测实验

```bash
python main.py --experiment knowledge_selection \
               --model_name meta-llama/Meta-Llama-3-8B \
               --dataset_name nqswap \
               --num_seeds 20
```

#### 3. 测试运行（使用少量样本）

```bash
python main.py --max_samples 50 \
               --num_seeds 5 \
               --activation_types hidden_state
```

### 命令行参数

- `--experiment`: 运行哪个实验 (`conflict_detection`, `knowledge_selection`, `all`)
- `--model_name`: 模型名称（默认: `meta-llama/Meta-Llama-3-8B`）
- `--dataset_name`: 数据集名称 (`nqswap`, `macnoise`, `conflictqa`)
- `--data_dir`: 数据目录（默认: `./data`）
- `--results_dir`: 结果保存目录（默认: `./results`）
- `--max_samples`: 最大样本数（None表示使用全部）
- `--num_seeds`: 探测器训练的随机种子数（论文使用20）
- `--activation_types`: 要分析的激活类型（`hidden_state`, `mlp`, `attn`）
- `--device`: 设备（`cuda` 或 `cpu`）

## 结果

实验结果将保存在 `./results/` 目录下，包括：

1. **JSON文件**：包含数值结果
   - `conflict_detection_results_{dataset}.json`
   - `selection_probe_results_{dataset}.json`
   - `skewness_analysis_{dataset}.json`

2. **PNG图表**：可视化结果
   - `conflict_detection_*.png`（对应论文Figure 1）
   - `skewness_*.png`（对应论文Figure 2）
   - `selection_probe_*.png`（对应论文Figure 3）

3. **缓存文件**：中间结果缓存（`.pkl`文件）

## 主要发现（论文结果）

### 实验1：知识冲突检测
- **冲突信号在第13-14层达到峰值**
- Hidden state的探测准确率最高（~90%）
- AUROC和AUPRC在中间层表现最佳

### 实验2：知识源预测
- **使用上下文知识时，残差流从第17层开始显示显著更高的偏度**
- 知识选择决策发生在冲突检测之后（第16-17层）
- 偏度模式可以用于预测模型行为

## 代码模块说明

### 1. `data_loader.py`
- `KnowledgeConflictInstance`: 数据实例类
- `NQSwapDataset`: 数据集类
- `create_conflict_dataset()`: 创建$D_{e_C}$
- `create_memory_dataset()`: 创建$D_{e_M}$

### 2. `residual_stream_extractor.py`
- `ResidualStreamExtractor`: 残差流提取器
- `extract_activations()`: 提取单个样本的激活
- `extract_batch_activations()`: 批量提取
- `compute_skewness_metrics()`: 计算偏度指标

### 3. `linear_probe.py`
- `LinearProbe`: 线性探测模型
- `LinearProbeTrainer`: 训练器
- `train_probes_with_multiple_seeds()`: 多种子训练

### 4. `experiment_conflict_detection.py`
- `KnowledgeConflictDetectionExperiment`: 实验1类
- `run_experiment()`: 运行完整实验
- `plot_results()`: 绘制结果

### 5. `experiment_knowledge_selection.py`
- `KnowledgeSelectionExperiment`: 实验2类
- `generate_answers_and_extract()`: 生成答案并分组
- `analyze_skewness()`: 偏度分析
- `train_knowledge_selection_probes()`: 训练探测器

## 注意事项

1. **GPU内存**：Llama-3-8B需要约16GB GPU内存，建议使用A100或类似GPU
2. **运行时间**：完整实验可能需要数小时，建议先用`--max_samples`测试
3. **数据格式**：确保数据集格式正确，参考`data_loader.py`中的字段映射
4. **缓存**：首次运行会缓存激活，后续运行会更快

## 扩展方向

1. **更多模型**：测试Llama-2, Mistral等其他模型
2. **更多数据集**：添加自定义知识冲突数据
3. **干预实验**：基于发现进行表示工程（Representation Engineering）
4. **可视化增强**：添加更多分析图表
# residual_stream
