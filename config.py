"""
配置文件
论文: Analysing the Residual Stream of Language Models Under Knowledge Conflicts
"""

# 模型配置
MODEL_NAME = "/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf"
DEVICE = "cuda"
MAX_LENGTH = 512

# 数据集配置
DATASET_NAME = "/ai/zf/zjb/.cache/huggingface/hub/datasets--pminervini--NQ-Swap"  # 可选: nqswap, macnoise, conflictqa
DATA_DIR = "./data"
RESULTS_DIR = "./results"

# 探测器训练配置
PROBING_CONFIG = {
    "lambda_l1": 3e-4,  # L1正则化系数
    "num_seeds": 20,    # 训练20次取平均
    "train_test_split": 0.8,
    "batch_size": 32,
    "learning_rate": 1e-3,
    "num_epochs": 100,
    "early_stopping_patience": 10,
}

# 偏度度量指标
SKEWNESS_METRICS = ["kurtosis", "hoyer", "gini"]

# 分析配置
ANALYSIS_CONFIG = {
    "num_layers": 32,  
    "analyze_positions": ["last"],  
    "activation_types": ["hidden_state", "mlp", "self_attention"],
}
