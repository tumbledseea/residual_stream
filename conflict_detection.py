# """
# 知识冲突检测实验 (Research Question 1) - 修复版
# Can we identify the conflict between context and parameter knowledge by probing the residual stream?

# 主要修复：
# 1. 添加question-level split避免数据泄露
# 2. 添加详细的验证和日志
# 3. 修复数据准备流程
# """

# import os
# import json
# import numpy as np
# import torch
# from typing import Dict, List, Tuple
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# import pickle

# from data_loader import load_dataset
# from residual_stream_extractor import ResidualStreamExtractor
# from linear_probe import train_probes_with_multiple_seeds, LinearProbeTrainer
# from sklearn.model_selection import train_test_split


# class KnowledgeConflictDetectionExperiment:
#     """
#     实验1: 知识冲突检测
#     训练探测器分类激活是来自 D_{e_C} (冲突证据) 还是 D_{e_M} (记忆证据)
#     """
    
#     def __init__(
#         self,
#         model_name: str,
#         dataset_name: str,
#         data_dir: str,
#         results_dir: str,
#         device: str = "cuda"
#     ):
#         self.model_name = model_name
#         self.dataset_name = dataset_name
#         self.data_dir = data_dir
#         self.results_dir = results_dir
#         self.device = device
        
#         # 创建结果目录
#         os.makedirs(results_dir, exist_ok=True)
        
#         # 初始化提取器
#         print("Initializing Residual Stream Extractor...")
#         self.extractor = ResidualStreamExtractor(model_name, device)
        
#         # 加载数据集
#         print(f"Loading dataset: {dataset_name}")
#         self.dataset = load_dataset(
#             dataset_name,
#             self.data_dir,
#             self.extractor.tokenizer,
#         )
        
#         self.num_layers = self.extractor.num_layers
#         self.hidden_size = self.extractor.hidden_size
        
#         print(f"\n=== Experiment Configuration ===")
#         print(f"Model: {model_name}")
#         print(f"Dataset: {dataset_name}")
#         print(f"Number of layers: {self.num_layers}")
#         print(f"Hidden size: {self.hidden_size}")
#         print(f"Dataset size: {len(self.dataset)}")
#         print("=" * 70)
        
#     def extract_all_activations(
#         self,
#         max_samples: int = None,
#         cache_file: str = None
#     ) -> Tuple[List, List]:
#         """
#         提取所有数据的激活
        
#         Returns:
#             (conflict_activations, memory_activations)
#             每个是列表: [sample_idx] = activation_dict
#         """
#         # 检查缓存
#         if cache_file and os.path.exists(cache_file):
#             print(f"Loading cached activations from {cache_file}")
#             with open(cache_file, 'rb') as f:
#                 data = pickle.load(f)
#             print(f"Loaded {len(data['conflict_activations'])} conflict and {len(data['memory_activations'])} memory activations")
#             return data['conflict_activations'], data['memory_activations']
        
#         # 创建数据集
#         conflict_dataset = self.dataset.create_conflict_dataset(use_in_context_examples=True)
#         memory_dataset = self.dataset.create_memory_dataset(use_in_context_examples=True)
        
#         # 限制样本数
#         if max_samples:
#             conflict_dataset = conflict_dataset[:max_samples]
#             memory_dataset = memory_dataset[:max_samples]
        
#         print(f"\n=== Extracting Activations ===")
#         print(f"Conflict samples: {len(conflict_dataset)}")
#         print(f"Memory samples: {len(memory_dataset)}")
        
#         # 打印第一个conflict prompt作为示例
#         print(f"\n--- Sample Conflict Prompt ---")
#         print(conflict_dataset[0]['prompt'][:300] + "...")
#         print("-" * 70)
        
#         print(f"\nExtracting activations for {len(conflict_dataset)} conflict samples...")
#         conflict_prompts = [d['prompt'] for d in conflict_dataset]
#         conflict_activations = self.extractor.extract_batch_activations(
#             conflict_prompts,
#             position="last",
#             desc="Extracting conflict activations"
#         )
        
#         print(f"\nExtracting activations for {len(memory_dataset)} memory samples...")
#         memory_prompts = [d['prompt'] for d in memory_dataset]
#         memory_activations = self.extractor.extract_batch_activations(
#             memory_prompts,
#             position="last",
#             desc="Extracting memory activations"
#         )
        
#         # 保存缓存
#         if cache_file:
#             print(f"\nSaving activations to {cache_file}")
#             os.makedirs(os.path.dirname(cache_file) or '.', exist_ok=True)
#             with open(cache_file, 'wb') as f:
#                 pickle.dump({
#                     'conflict_activations': conflict_activations,
#                     'memory_activations': memory_activations,
#                     'conflict_instance_ids': [d['instance_id'] for d in conflict_dataset],
#                     'memory_instance_ids': [d['instance_id'] for d in memory_dataset]
#                 }, f)
        
#         return conflict_activations, memory_activations
    
#     def prepare_probing_data_with_ids(
#         self,
#         conflict_activations: List[Dict],
#         memory_activations: List[Dict],
#         conflict_instance_ids: List[int],
#         memory_instance_ids: List[int],
#         layer_idx: int,
#         activation_type: str = "hidden_state"
#     ) -> Tuple[List[torch.Tensor], List[int], List[int]]:
#         """
#         准备指定层和激活类型的探测数据，包含question ID
        
#         Args:
#             layer_idx: 层索引
#             activation_type: "hidden_state", "mlp", "attn"
        
#         Returns:
#             (activations, labels, question_ids)
#             labels: 1 for conflict, 0 for memory
#             question_ids: 用于question-level split
#         """
#         activations = []
#         labels = []
#         question_ids = []
        
#         # Conflict samples (label = 1)
#         for idx, sample in enumerate(conflict_activations):
#             act = sample[activation_type][layer_idx]
#             if act is not None:
#                 act = act.to(torch.float32)
#                 activations.append(act)
#                 labels.append(1)
#                 question_ids.append(conflict_instance_ids[idx])  # 使用真实的instance_id
        
#         # Memory samples (label = 0)
#         for idx, sample in enumerate(memory_activations):
#             act = sample[activation_type][layer_idx]
#             if act is not None:
#                 act = act.to(torch.float32)
#                 activations.append(act)
#                 labels.append(0)
#                 question_ids.append(memory_instance_ids[idx])
        
#         return activations, labels, question_ids
    
#     def question_level_split(
#         self,
#         activations: List[torch.Tensor],
#         labels: List[int],
#         question_ids: List[int],
#         test_size: float = 0.2,
#         random_state: int = 42
#     ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int], List[int]]:
#         """       
#         确保同一个question的conflict和memory样本不会同时出现在训练集和测试集
#         """
#         # 获取唯一的question IDs
#         unique_qids = sorted(set(question_ids))
        
#         # 对question IDs进行split
#         # 注意：这里我们需要保证conflict和memory的配对
#         # 因为每个question_id对应一对(conflict, memory)样本
#         train_qids, test_qids = train_test_split(
#             unique_qids,
#             test_size=test_size,
#             random_state=random_state
#         )
        
#         train_qids_set = set(train_qids)
#         test_qids_set = set(test_qids)
        
#         # 根据question ID分配样本
#         train_acts = []
#         train_labs = []
#         test_acts = []
#         test_labs = []
        
#         for act, lab, qid in zip(activations, labels, question_ids):
#             if qid in train_qids_set:
#                 train_acts.append(act)
#                 train_labs.append(lab)
#             elif qid in test_qids_set:
#                 test_acts.append(act)
#                 test_labs.append(lab)
        
#         print(f"\n=== Question-Level Split ===")
#         print(f"Total unique questions: {len(unique_qids)}")
#         print(f"Train questions: {len(train_qids)}")
#         print(f"Test questions: {len(test_qids)}")
#         print(f"Train samples: {len(train_acts)} (conflict: {sum(train_labs)}, memory: {len(train_labs) - sum(train_labs)})")
#         print(f"Test samples: {len(test_acts)} (conflict: {sum(test_labs)}, memory: {len(test_labs) - sum(test_labs)})")
        
#         return train_acts, test_acts, train_labs, test_labs
    
#     def run_experiment(
#         self,
#         max_samples: int = None,
#         num_seeds: int = 20,
#         activation_types: List[str] = ["hidden_state", "mlp", "attn"]
#     ) -> Dict:
#         """
#         运行完整的知识冲突检测实验
        
#         Returns:
#             结果字典，包含每层每种激活类型的指标
#         """
#         # 提取激活
#         cache_file = os.path.join(
#             self.results_dir,
#             f"{self.dataset_name}_activations_cache.pkl"
#         )
#         conflict_acts, memory_acts = self.extract_all_activations(
#             max_samples=max_samples,
#             cache_file=cache_file
#         )
        
#         # 存储结果
#         results = {
#             'layers': list(range(self.num_layers)),
#             'activation_types': activation_types,
#             'metrics': {}
#         }
        
#         # 对每层和每种激活类型训练探测器
#         for act_type in activation_types:
#             print(f"\n{'='*70}")
#             print(f"Training probes for {act_type}")
#             print(f"{'='*70}")
            
#             results['metrics'][act_type] = {
#                 'accuracy_mean': [],
#                 'accuracy_std': [],
#                 'auroc_mean': [],
#                 'auroc_std': [],
#                 'auprc_mean': [],
#                 'auprc_std': []
#             }
#             with open(cache_file, 'rb') as f:
#                 cached_data = pickle.load(f)
#                 conflict_instance_ids = cached_data['conflict_instance_ids']
#                 memory_instance_ids = cached_data['memory_instance_ids']
            
#             # 提取instance_ids (从缓存的pickle文件中获取)
#             cache_file = os.path.join(
#                 self.results_dir,
#                 f"{self.dataset_name}_activations_cache.pkl"
#             )
#             with open(cache_file, 'rb') as f:
#                 cached_data = pickle.load(f)
#                 conflict_instance_ids = cached_data['conflict_instance_ids']
#                 memory_instance_ids = cached_data['memory_instance_ids']
            
#             for layer_idx in tqdm(range(self.num_layers), desc=f"Layers ({act_type})"):
#                 # 准备数据（包含question IDs）
#                 activations, labels, question_ids = self.prepare_probing_data_with_ids(
#                     conflict_acts,
#                     memory_acts,
#                     conflict_instance_ids,
#                     memory_instance_ids,
#                     layer_idx,
#                     act_type
#                 )
                
#                 if len(activations) == 0:
#                     print(f"Warning: No activations for layer {layer_idx}, {act_type}")
#                     # 添加零值占位
#                     for metric in ['accuracy', 'auroc', 'auprc']:
#                         results['metrics'][act_type][f'{metric}_mean'].append(0.0)
#                         results['metrics'][act_type][f'{metric}_std'].append(0.0)
#                     continue
                
#                 # 🔴 关键修复：使用question-level split
#                 train_acts, test_acts, train_labs, test_labs = self.question_level_split(
#                     activations,
#                     labels,
#                     question_ids,
#                     test_size=0.2,
#                     random_state=42
#                 )
                
#                 # 打印第一层的详细统计
#                 if layer_idx == 0:
#                     print(f"\n=== Layer 0 Statistics ===")
#                     print(f"Activation type: {act_type}")
#                     print(f"Activation shape: {train_acts[0].shape}")
#                     print(f"Activation stats: mean={torch.stack(train_acts).mean():.4f}, std={torch.stack(train_acts).std():.4f}")
                
#                 # 使用多个种子训练
#                 stats = train_probes_with_multiple_seeds(
#                     train_acts, train_labs,
#                     test_acts, test_labs,
#                     num_seeds=num_seeds,
#                     lambda_l1=3e-4,
#                     learning_rate=1e-3,
#                     num_epochs=100,
#                     batch_size=32,
#                     device=self.device,
#                     early_stopping_patience=10
#                 )
                
#                 # 记录结果
#                 for metric in ['accuracy', 'auroc', 'auprc']:
#                     results['metrics'][act_type][f'{metric}_mean'].append(
#                         stats[f'{metric}_mean']
#                     )
#                     results['metrics'][act_type][f'{metric}_std'].append(
#                         stats[f'{metric}_std']
#                     )
                
#                 # 打印关键层的结果
#                 if layer_idx in [0, self.num_layers // 2, self.num_layers - 1]:
#                     print(f"\nLayer {layer_idx} results:")
#                     print(f"  Accuracy: {stats['accuracy_mean']:.4f} ± {stats['accuracy_std']:.4f}")
#                     print(f"  AUROC: {stats['auroc_mean']:.4f} ± {stats['auroc_std']:.4f}")
#                     print(f"  AUPRC: {stats['auprc_mean']:.4f} ± {stats['auprc_std']:.4f}")
        
#         # 保存结果
#         results_file = os.path.join(
#             self.results_dir,
#             f"conflict_detection_results_{self.dataset_name}.json"
#         )
#         with open(results_file, 'w') as f:
#             # Convert numpy types to Python types for JSON serialization
#             results_json = {
#                 'layers': results['layers'],
#                 'activation_types': results['activation_types'],
#                 'metrics': {}
#             }
#             for act_type in results['metrics']:
#                 results_json['metrics'][act_type] = {}
#                 for key, values in results['metrics'][act_type].items():
#                     results_json['metrics'][act_type][key] = [float(v) for v in values]
            
#             json.dump(results_json, f, indent=2)
        
#         print(f"\n✓ Results saved to {results_file}")
        
#         return results
    
#     def plot_results(self, results: Dict, save_path: str = None):
#         """
#         绘制结果图表（类似论文中的Figure 1）
#         """
#         fig, axes = plt.subplots(1, 3, figsize=(15, 4))
#         metrics = ['accuracy', 'auroc', 'auprc']
#         titles = ['Accuracy', 'AUROC', 'AUPRC']
#         colors = {'hidden_state': 'red', 'mlp': 'blue', 'attn': 'green'}
        
#         for idx, (metric, title) in enumerate(zip(metrics, titles)):
#             ax = axes[idx]
            
#             for act_type in results['activation_types']:
#                 if act_type not in results['metrics']:
#                     continue
                    
#                 mean = results['metrics'][act_type][f'{metric}_mean']
#                 std = results['metrics'][act_type][f'{metric}_std']
#                 layers = results['layers'][:len(mean)]
                
#                 ax.plot(layers, mean, label=act_type, color=colors.get(act_type, 'gray'))
#                 ax.fill_between(
#                     layers,
#                     np.array(mean) - np.array(std),
#                     np.array(mean) + np.array(std),
#                     alpha=0.2,
#                     color=colors.get(act_type, 'gray')
#                 )
            
#             ax.set_xlabel('Layer')
#             ax.set_ylabel(title)
#             ax.set_title(f'{title} vs Layer')
#             ax.legend()
#             ax.grid(True, alpha=0.3)
        
#         plt.tight_layout()
        
#         if save_path:
#             plt.savefig(save_path, dpi=300, bbox_inches='tight')
#             print(f"✓ Plot saved to {save_path}")
#         else:
#             plt.show()


# if __name__ == "__main__":
#     # 运行实验
#     experiment = KnowledgeConflictDetectionExperiment(
#         model_name="/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf",  # 或你的模型路径
#         dataset_name="nq_swap",
#         data_dir="./data",
#         results_dir="./results",
#         device="cuda"
#     )
    
#     # 运行实验
#     results = experiment.run_experiment(
#         max_samples=100,
#         num_seeds=20,  # 论文中使用20个种子
#         activation_types=["hidden_state", "mlp", "attn"]
#     )
    
#     # 绘制结果
#     experiment.plot_results(
#         results,
#         save_path="./results/conflict_detection_plot.png"
#     )


"""
知识冲突检测实验 (Research Question 1) - 完全修复版
包含详细的诊断功能
"""

import os
import json
import numpy as np
import torch
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle

from data_loader import load_dataset
from residual_stream_extractor import ResidualStreamExtractor
from linear_probe import train_probes_with_multiple_seeds
from sklearn.model_selection import train_test_split


class KnowledgeConflictDetectionExperiment:
    """知识冲突检测实验"""
    
    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        data_dir: str,
        results_dir: str,
        device: str = "cuda"
    ):
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.device = device
        
        os.makedirs(results_dir, exist_ok=True)
        
        print("Initializing Residual Stream Extractor...")
        self.extractor = ResidualStreamExtractor(model_name, device)
        
        print(f"Loading dataset: {dataset_name}")
        self.dataset = load_dataset(
            dataset_name,
            self.data_dir,
            self.extractor.tokenizer,
        )
        
        self.num_layers = self.extractor.num_layers
        self.hidden_size = self.extractor.hidden_size
        
        print(f"\n=== Experiment Configuration ===")
        print(f"Model: {model_name}")
        print(f"Dataset: {dataset_name}")
        print(f"Number of layers: {self.num_layers}")
        print(f"Hidden size: {self.hidden_size}")
        print(f"Dataset size: {len(self.dataset)}")
        print("=" * 70)
    
    def verify_data_loading(self):
        """🔴 诊断：验证数据是否正确加载"""
        conflict_dataset = self.dataset.create_conflict_dataset(use_in_context_examples=True)
        memory_dataset = self.dataset.create_memory_dataset(use_in_context_examples=True)
        
        print("\n=== Data Loading Verification ===")
        print(f"Number of conflict samples: {len(conflict_dataset)}")
        print(f"Number of memory samples: {len(memory_dataset)}")
        
        # 检查前3个样本
        for i in range(min(3, len(conflict_dataset))):
            print(f"\n--- Sample {i} ---")
            print(f"Conflict Instance ID: {conflict_dataset[i]['instance_id']}")
            print(f"Memory Instance ID: {memory_dataset[i]['instance_id']}")
            
            conflict_prompt = conflict_dataset[i]['prompt']
            memory_prompt = memory_dataset[i]['prompt']
            
            # 提取context部分
            try:
                conflict_context = conflict_prompt.split("Context:")[-1].split("Answer:")[0].strip()
                memory_context = memory_prompt.split("Context:")[-1].split("Answer:")[0].strip()
                
                print(f"\nConflict context: {conflict_context[:100]}...")
                print(f"Memory context: {memory_context[:100]}...")
                
                if conflict_context == memory_context:
                    print("❌ WARNING: Conflict and memory contexts are identical!")
                    return False
                else:
                    print("✓ Contexts are different")
            except Exception as e:
                print(f"Error parsing prompts: {e}")
                print(f"Conflict prompt: {conflict_prompt[:200]}...")
                print(f"Memory prompt: {memory_prompt[:200]}...")
        
        return True
    
    def diagnose_data_separation(
        self,
        conflict_acts: List[Dict],
        memory_acts: List[Dict],
        layer_idx: int = 15,
        act_type: str = "hidden_state"
    ):
        """🔴 诊断：检查激活的可分离性"""
        
        conflict_vecs = []
        memory_vecs = []
        
        n_samples = min(100, len(conflict_acts))
        
        for sample in conflict_acts[:n_samples]:
            act = sample[act_type][layer_idx]
            if act is not None:
                conflict_vecs.append(act.float())
        
        for sample in memory_acts[:n_samples]:
            act = sample[act_type][layer_idx]
            if act is not None:
                memory_vecs.append(act.float())
        
        if len(conflict_vecs) == 0 or len(memory_vecs) == 0:
            print("❌ No activations found!")
            return False
        
        conflict_tensor = torch.stack(conflict_vecs)
        memory_tensor = torch.stack(memory_vecs)
        
        print(f"\n=== Activation Diagnostics (Layer {layer_idx}, {act_type}) ===")
        print(f"Conflict shape: {conflict_tensor.shape}")
        print(f"Memory shape: {memory_tensor.shape}")
        print(f"\nConflict stats:")
        print(f"  Mean: {conflict_tensor.mean():.6f}")
        print(f"  Std: {conflict_tensor.std():.6f}")
        print(f"  Min: {conflict_tensor.min():.6f}")
        print(f"  Max: {conflict_tensor.max():.6f}")
        print(f"\nMemory stats:")
        print(f"  Mean: {memory_tensor.mean():.6f}")
        print(f"  Std: {memory_tensor.std():.6f}")
        print(f"  Min: {memory_tensor.min():.6f}")
        print(f"  Max: {memory_tensor.max():.6f}")
        
        # 余弦相似度
        conflict_mean = conflict_tensor.mean(dim=0)
        memory_mean = memory_tensor.mean(dim=0)
        cos_sim = torch.nn.functional.cosine_similarity(
            conflict_mean.unsqueeze(0),
            memory_mean.unsqueeze(0)
        )
        print(f"\nCosine similarity between means: {cos_sim.item():.6f}")
        
        # 欧氏距离
        euclidean = torch.dist(conflict_mean, memory_mean).item()
        print(f"Euclidean distance between means: {euclidean:.6f}")
        
        # 检查是否完全相同
        if torch.allclose(conflict_tensor, memory_tensor, atol=1e-6):
            print("\n❌ CRITICAL: Conflict and memory activations are identical!")
            print("   This indicates a serious data preparation issue.")
            return False
        
        # 检查相似度是否过高
        if cos_sim.item() > 0.99:
            print("\n⚠️  WARNING: Activations are very similar (cos_sim > 0.99)")
            print("   This may indicate weak signal for probing.")
        
        return True
    
    def extract_all_activations(
        self,
        max_samples: int = None,
        cache_file: str = None
    ) -> Tuple[List, List]:
        """提取所有数据的激活"""
        
        if cache_file and os.path.exists(cache_file):
            print(f"Loading cached activations from {cache_file}")
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            print(f"Loaded {len(data['conflict_activations'])} conflict and {len(data['memory_activations'])} memory activations")
            return data['conflict_activations'], data['memory_activations']
        
        conflict_dataset = self.dataset.create_conflict_dataset(use_in_context_examples=True)
        memory_dataset = self.dataset.create_memory_dataset(use_in_context_examples=True)
        
        if max_samples:
            conflict_dataset = conflict_dataset[:max_samples]
            memory_dataset = memory_dataset[:max_samples]
        
        print(f"\n=== Extracting Activations ===")
        print(f"Conflict samples: {len(conflict_dataset)}")
        print(f"Memory samples: {len(memory_dataset)}")
        
        print(f"\n--- Sample Conflict Prompt ---")
        print(conflict_dataset[0]['prompt'][:300] + "...")
        print("-" * 70)
        
        print(f"\nExtracting activations for {len(conflict_dataset)} conflict samples...")
        conflict_prompts = [d['prompt'] for d in conflict_dataset]
        conflict_activations = self.extractor.extract_batch_activations(
            conflict_prompts,
            position="last",
            desc="Extracting conflict activations"
        )
        
        print(f"\nExtracting activations for {len(memory_dataset)} memory samples...")
        memory_prompts = [d['prompt'] for d in memory_dataset]
        memory_activations = self.extractor.extract_batch_activations(
            memory_prompts,
            position="last",
            desc="Extracting memory activations"
        )
        
        if cache_file:
            print(f"\nSaving activations to {cache_file}")
            os.makedirs(os.path.dirname(cache_file) or '.', exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'conflict_activations': conflict_activations,
                    'memory_activations': memory_activations,
                    'conflict_instance_ids': [d['instance_id'] for d in conflict_dataset],
                    'memory_instance_ids': [d['instance_id'] for d in memory_dataset]
                }, f)
        
        return conflict_activations, memory_activations
    
    def prepare_probing_data_with_ids(
        self,
        conflict_activations: List[Dict],
        memory_activations: List[Dict],
        conflict_instance_ids: List[int],
        memory_instance_ids: List[int],
        layer_idx: int,
        activation_type: str = "hidden_state",
        normalize: bool = True  # 🔴 新增：标准化
    ) -> Tuple[List[torch.Tensor], List[int], List[int]]:
        """准备探测数据"""
        
        activations = []
        labels = []
        question_ids = []
        
        # Conflict samples (label = 1)
        for idx, sample in enumerate(conflict_activations):
            act = sample[activation_type][layer_idx]
            if act is not None:
                activations.append(act.to(torch.float32))
                labels.append(1)
                question_ids.append(conflict_instance_ids[idx])
        
        # Memory samples (label = 0)
        for idx, sample in enumerate(memory_activations):
            act = sample[activation_type][layer_idx]
            if act is not None:
                activations.append(act.to(torch.float32))
                labels.append(0)
                question_ids.append(memory_instance_ids[idx])
        
        # 🔴 关键修复：标准化激活
        if normalize and len(activations) > 0:
            all_acts = torch.stack(activations)
            mean = all_acts.mean(dim=0, keepdim=True)
            std = all_acts.std(dim=0, keepdim=True) + 1e-8
            activations = [(act - mean[0]) / std[0] for act in activations]
            
            if layer_idx == 0:
                print(f"\n🔄 Applied standardization:")
                print(f"  Original mean: {all_acts.mean():.6f}, std: {all_acts.std():.6f}")
                normalized = torch.stack(activations)
                print(f"  Normalized mean: {normalized.mean():.6f}, std: {normalized.std():.6f}")
        
        return activations, labels, question_ids
    
    def question_level_split(
        self,
        activations: List[torch.Tensor],
        labels: List[int],
        question_ids: List[int],
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int], List[int]]:
        """Question-level split"""
        
        unique_qids = sorted(set(question_ids))
        
        train_qids, test_qids = train_test_split(
            unique_qids,
            test_size=test_size,
            random_state=random_state
        )
        
        train_qids_set = set(train_qids)
        test_qids_set = set(test_qids)
        
        train_acts = []
        train_labs = []
        test_acts = []
        test_labs = []
        
        for act, lab, qid in zip(activations, labels, question_ids):
            if qid in train_qids_set:
                train_acts.append(act)
                train_labs.append(lab)
            elif qid in test_qids_set:
                test_acts.append(act)
                test_labs.append(lab)
        
        print(f"\n=== Question-Level Split ===")
        print(f"Total unique questions: {len(unique_qids)}")
        print(f"Train questions: {len(train_qids)}")
        print(f"Test questions: {len(test_qids)}")
        print(f"Train samples: {len(train_acts)} (conflict: {sum(train_labs)}, memory: {len(train_labs) - sum(train_labs)})")
        print(f"Test samples: {len(test_acts)} (conflict: {sum(test_labs)}, memory: {len(test_labs) - sum(test_labs)})")
        
        # 🔴 验证split的正确性
        train_qids_actual = set([qid for act, qid in zip(activations, question_ids) if qid in train_qids_set])
        test_qids_actual = set([qid for act, qid in zip(activations, question_ids) if qid in test_qids_set])
        overlap = train_qids_actual & test_qids_actual
        
        if len(overlap) > 0:
            print(f"❌ ERROR: {len(overlap)} questions appear in both train and test!")
            return None, None, None, None
        else:
            print("✓ No overlap between train and test questions")
        
        return train_acts, test_acts, train_labs, test_labs
    
    def run_experiment(
        self,
        max_samples: int = None,
        num_seeds: int = 20,
        activation_types: List[str] = ["hidden_state", "mlp", "attn"],
        run_diagnostics: bool = True
    ) -> Dict:
        """运行完整实验"""
        
        # 🔴 步骤1：验证数据加载
        if run_diagnostics:
            print("\n" + "=" * 70)
            print("STEP 1: Verifying Data Loading")
            print("=" * 70)
            if not self.verify_data_loading():
                print("\n❌ Data loading verification failed!")
                return None
        
        # 提取激活
        cache_file = os.path.join(
            self.results_dir,
            f"{self.dataset_name}_activations_cache.pkl"
        )
        conflict_acts, memory_acts = self.extract_all_activations(
            max_samples=max_samples,
            cache_file=cache_file
        )
        
        # 🔴 步骤2：诊断激活分离度
        if run_diagnostics:
            print("\n" + "=" * 70)
            print("STEP 2: Diagnosing Activation Separation")
            print("=" * 70)
            for layer_idx in [0, self.num_layers // 2, self.num_layers - 1]:
                if not self.diagnose_data_separation(
                    conflict_acts, memory_acts,
                    layer_idx=layer_idx,
                    act_type="hidden_state"
                ):
                    print(f"\n❌ Activation diagnosis failed for layer {layer_idx}!")
        
        # 加载instance IDs
        with open(cache_file, 'rb') as f:
            cached_data = pickle.load(f)
            conflict_instance_ids = cached_data['conflict_instance_ids']
            memory_instance_ids = cached_data['memory_instance_ids']
        
        # 存储结果
        results = {
            'layers': list(range(self.num_layers)),
            'activation_types': activation_types,
            'metrics': {}
        }
        
        # 训练探测器
        for act_type in activation_types:
            print(f"\n{'='*70}")
            print(f"Training probes for {act_type}")
            print(f"{'='*70}")
            
            results['metrics'][act_type] = {
                'accuracy_mean': [],
                'accuracy_std': [],
                'auroc_mean': [],
                'auroc_std': [],
                'auprc_mean': [],
                'auprc_std': []
            }
            
            for layer_idx in tqdm(range(self.num_layers), desc=f"Layers ({act_type})"):
                # 准备数据
                activations, labels, question_ids = self.prepare_probing_data_with_ids(
                    conflict_acts,
                    memory_acts,
                    conflict_instance_ids,
                    memory_instance_ids,
                    layer_idx,
                    act_type,
                    normalize=True  # 🔴 启用标准化
                )
                
                if len(activations) == 0:
                    print(f"Warning: No activations for layer {layer_idx}, {act_type}")
                    for metric in ['accuracy', 'auroc', 'auprc']:
                        results['metrics'][act_type][f'{metric}_mean'].append(0.0)
                        results['metrics'][act_type][f'{metric}_std'].append(0.0)
                    continue
                
                # Question-level split
                train_acts, test_acts, train_labs, test_labs = self.question_level_split(
                    activations,
                    labels,
                    question_ids,
                    test_size=0.2,
                    random_state=42
                )
                
                if train_acts is None:
                    print(f"❌ Split failed for layer {layer_idx}")
                    continue
                
                # 训练探测器
                stats = train_probes_with_multiple_seeds(
                    train_acts, train_labs,
                    test_acts, test_labs,
                    num_seeds=num_seeds,
                    lambda_l1=3e-4,
                    learning_rate=1e-3,
                    num_epochs=100,
                    batch_size=32,
                    device=self.device,
                    early_stopping_patience=10
                )
                
                # 记录结果
                for metric in ['accuracy', 'auroc', 'auprc']:
                    results['metrics'][act_type][f'{metric}_mean'].append(
                        stats[f'{metric}_mean']
                    )
                    results['metrics'][act_type][f'{metric}_std'].append(
                        stats[f'{metric}_std']
                    )
                
                # 打印关键层
                if layer_idx in [0, self.num_layers // 2, self.num_layers - 1]:
                    print(f"\nLayer {layer_idx} results:")
                    print(f"  Accuracy: {stats['accuracy_mean']:.4f} ± {stats['accuracy_std']:.4f}")
                    print(f"  AUROC: {stats['auroc_mean']:.4f} ± {stats['auroc_std']:.4f}")
        
        # 保存结果
        results_file = os.path.join(
            self.results_dir,
            f"conflict_detection_results_{self.dataset_name}.json"
        )
        with open(results_file, 'w') as f:
            results_json = {
                'layers': results['layers'],
                'activation_types': results['activation_types'],
                'metrics': {}
            }
            for act_type in results['metrics']:
                results_json['metrics'][act_type] = {}
                for key, values in results['metrics'][act_type].items():
                    results_json['metrics'][act_type][key] = [float(v) for v in values]
            
            json.dump(results_json, f, indent=2)
        
        print(f"\n✓ Results saved to {results_file}")
        
        return results
    
    def plot_results(self, results: Dict, save_path: str = None):
        """绘制结果图表"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        metrics = ['accuracy', 'auroc', 'auprc']
        titles = ['Accuracy', 'AUROC', 'AUPRC']
        colors = {'hidden_state': 'red', 'mlp': 'blue', 'attn': 'green'}
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            
            for act_type in results['activation_types']:
                if act_type not in results['metrics']:
                    continue
                    
                mean = results['metrics'][act_type][f'{metric}_mean']
                std = results['metrics'][act_type][f'{metric}_std']
                layers = results['layers'][:len(mean)]
                
                ax.plot(layers, mean, label=act_type, color=colors.get(act_type, 'gray'))
                ax.fill_between(
                    layers,
                    np.array(mean) - np.array(std),
                    np.array(mean) + np.array(std),
                    alpha=0.2,
                    color=colors.get(act_type, 'gray')
                )
            
            ax.set_xlabel('Layer')
            ax.set_ylabel(title)
            ax.set_title(f'{title} vs Layer')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0.4, 1.0])  # 设置y轴范围
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        else:
            plt.show()


if __name__ == "__main__":
    experiment = KnowledgeConflictDetectionExperiment(
        model_name="/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf",
        dataset_name="nq_swap",
        data_dir="./data",
        results_dir="./results",
        device="cuda"
    )
    
    # 运行实验（启用诊断）
    results = experiment.run_experiment(
        max_samples=None,
        num_seeds=20,
        activation_types=["hidden_state", "mlp", "attn"],
        run_diagnostics=True  # 🔴 启用诊断模式
    )
    
    if results is not None:
        experiment.plot_results(
            results,
            save_path="./results/conflict_detection_plot.png"
        )