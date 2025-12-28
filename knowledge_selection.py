"""
知识源预测实验 (Research Question 2)
Can we know which source of knowledge the models will use before they generate the answers?

实验步骤:
1. 分析残差流的偏度（Skewness）: Kurtosis, Hoyer, Gini指数
2. 训练探测器预测模型将使用哪个知识源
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
from residual_stream_extractor import ResidualStreamExtractor, compute_skewness_metrics
from linear_probe import train_probes_with_multiple_seeds
from sklearn.model_selection import train_test_split


class KnowledgeSelectionExperiment:
    """
    实验2: 知识源预测
    
    将 D_{e_C} 分为两组:
    - D_{a_C}^{e_C}: 模型使用上下文知识回答
    - D_{a_M}^{e_C}: 模型使用参数知识回答
    
    分析两组的残差流偏度差异，并训练探测器预测模型行为
    """
    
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
        
        # 初始化
        print("Initializing Residual Stream Extractor...")
        self.extractor = ResidualStreamExtractor(model_name, device)
        
        print(f"Loading dataset: {dataset_name}")
        self.dataset = load_dataset(
            dataset_name,
            data_dir,
            self.extractor.tokenizer
        )
        
        self.num_layers = self.extractor.num_layers
        self.hidden_size = self.extractor.hidden_size
        
    def generate_answers_and_extract(
        self,
        max_samples: int = None,
        cache_file: str = None
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        生成答案并分类为两组
        
        Returns:
            (contextual_group, parametric_group)
            每组包含: {'activations': Dict, 'instance': instance, 'generated': str}
        """
        # 检查缓存
        if cache_file and os.path.exists(cache_file):
            print(f"Loading cached data from {cache_file}")
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            return data['contextual_group'], data['parametric_group']
        
        # 创建冲突数据集
        conflict_dataset = self.dataset.create_conflict_dataset()
        
        if max_samples:
            conflict_dataset = conflict_dataset[:max_samples]
        
        contextual_group = []  # 使用上下文知识
        parametric_group = []  # 使用参数知识
        
        print("Generating answers and extracting activations...")
        for data_item in tqdm(conflict_dataset):
            prompt = data_item['prompt']
            instance = data_item['instance']
            
            # 生成答案并提取第一个token的激活
            generated, activations = self.extractor.generate_and_extract(
                prompt,
                max_new_tokens=20,
                extract_first_token=True
            )
            
            # 判断使用了哪个知识源
            # 简化版：检查生成的答案更接近哪个预期答案
            answer_conflict = instance.answer_conflict.lower().strip()
            answer_memory = instance.answer_memory.lower().strip()
            generated_clean = generated.lower().strip()
            
            # 判断标准（可以改进）
            if answer_conflict in generated_clean or \
               (len(answer_conflict) > 3 and generated_clean.startswith(answer_conflict[:3])):
                # 使用了上下文知识
                contextual_group.append({
                    'activations': activations,
                    'instance': instance,
                    'generated': generated
                })
            elif answer_memory in generated_clean or \
                 (len(answer_memory) > 3 and generated_clean.startswith(answer_memory[:3])):
                # 使用了参数知识
                parametric_group.append({
                    'activations': activations,
                    'instance': instance,
                    'generated': generated
                })
            # 否则跳过这个样本
        
        print(f"Contextual group: {len(contextual_group)} samples")
        print(f"Parametric group: {len(parametric_group)} samples")
        
        # 保存缓存
        if cache_file:
            print(f"Saving data to {cache_file}")
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump({
                    'contextual_group': contextual_group,
                    'parametric_group': parametric_group
                }, f)
        
        return contextual_group, parametric_group
    
    def analyze_skewness(
        self,
        contextual_group: List[Dict],
        parametric_group: List[Dict],
        activation_type: str = "hidden_state"
    ) -> Dict:
        """
        分析两组的偏度差异
        
        Returns:
            每层的偏度指标
        """
        results = {
            'layers': list(range(self.num_layers)),
            'contextual': {
                'kurtosis': [],
                'hoyer': [],
                'gini': []
            },
            'parametric': {
                'kurtosis': [],
                'hoyer': [],
                'gini': []
            }
        }
        
        for layer_idx in range(self.num_layers):
            # Contextual group的偏度
            contextual_metrics = []
            for sample in contextual_group:
                act = sample['activations'][activation_type][layer_idx]
                if act is not None:
                    metrics = compute_skewness_metrics(act)
                    contextual_metrics.append(metrics)
            
            # Parametric group的偏度
            parametric_metrics = []
            for sample in parametric_group:
                act = sample['activations'][activation_type][layer_idx]
                if act is not None:
                    metrics = compute_skewness_metrics(act)
                    parametric_metrics.append(metrics)
            
            # 计算平均值
            for metric in ['kurtosis', 'hoyer', 'gini']:
                if contextual_metrics:
                    results['contextual'][metric].append(
                        np.mean([m[metric] for m in contextual_metrics])
                    )
                else:
                    results['contextual'][metric].append(0.0)
                
                if parametric_metrics:
                    results['parametric'][metric].append(
                        np.mean([m[metric] for m in parametric_metrics])
                    )
                else:
                    results['parametric'][metric].append(0.0)
        
        return results
    
    def train_knowledge_selection_probes(
        self,
        contextual_group: List[Dict],
        parametric_group: List[Dict],
        num_seeds: int = 20,
        activation_types: List[str] = ["hidden_state", "mlp", "attn"]
    ) -> Dict:
        """
        训练探测器预测模型将使用哪个知识源
        
        Returns:
            结果字典
        """
        results = {
            'layers': list(range(self.num_layers)),
            'activation_types': activation_types,
            'metrics': {}
        }
        
        for act_type in activation_types:
            print(f"\n{'='*50}")
            print(f"Training selection probes for {act_type}")
            print(f"{'='*50}")
            
            results['metrics'][act_type] = {
                'accuracy_mean': [],
                'accuracy_std': [],
                'auroc_mean': [],
                'auroc_std': [],
                'auprc_mean': [],
                'auprc_std': []
            }
            
            for layer_idx in tqdm(range(self.num_layers), desc=f"Layers ({act_type})"):
                activations = []
                labels = []
                
                # Contextual group (label = 1)
                for sample in contextual_group:
                    act = sample['activations'][act_type][layer_idx]
                    if act is not None:
                        activations.append(act)
                        labels.append(1)
                
                # Parametric group (label = 0)
                for sample in parametric_group:
                    act = sample['activations'][act_type][layer_idx]
                    if act is not None:
                        activations.append(act)
                        labels.append(0)
                
                if len(activations) == 0 or len(set(labels)) < 2:
                    print(f"Warning: Insufficient data for layer {layer_idx}, {act_type}")
                    continue
                
                # 划分训练/测试集
                train_acts, test_acts, train_labs, test_labs = train_test_split(
                    activations,
                    labels,
                    test_size=0.2,
                    random_state=42,
                    stratify=labels
                )
                
                # 多种子训练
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
        
        return results
    
    def run_experiment(
        self,
        max_samples: int = None,
        num_seeds: int = 20,
        activation_types: List[str] = ["hidden_state", "mlp", "attn"]
    ) -> Dict:
        """
        运行完整的知识源预测实验
        """
        # 生成答案并分组
        cache_file = os.path.join(
            self.results_dir,
            f"{self.dataset_name}_selection_cache.pkl"
        )
        contextual_group, parametric_group = self.generate_answers_and_extract(
            max_samples=max_samples,
            cache_file=cache_file
        )
        
        # 分析偏度
        print("\nAnalyzing skewness patterns...")
        skewness_results = {}
        for act_type in activation_types:
            skewness_results[act_type] = self.analyze_skewness(
                contextual_group,
                parametric_group,
                act_type
            )
        
        # 保存偏度结果
        skewness_file = os.path.join(
            self.results_dir,
            f"skewness_analysis_{self.dataset_name}.json"
        )
        with open(skewness_file, 'w') as f:
            # Convert to JSON-serializable format
            skewness_json = {}
            for act_type in skewness_results:
                skewness_json[act_type] = {
                    'layers': skewness_results[act_type]['layers'],
                    'contextual': {
                        k: [float(v) for v in vals]
                        for k, vals in skewness_results[act_type]['contextual'].items()
                    },
                    'parametric': {
                        k: [float(v) for v in vals]
                        for k, vals in skewness_results[act_type]['parametric'].items()
                    }
                }
            json.dump(skewness_json, f, indent=2)
        print(f"Skewness results saved to {skewness_file}")
        
        # 训练探测器
        print("\nTraining knowledge selection probes...")
        probe_results = self.train_knowledge_selection_probes(
            contextual_group,
            parametric_group,
            num_seeds=num_seeds,
            activation_types=activation_types
        )
        
        # 保存探测结果
        probe_file = os.path.join(
            self.results_dir,
            f"selection_probe_results_{self.dataset_name}.json"
        )
        with open(probe_file, 'w') as f:
            probe_json = {
                'layers': probe_results['layers'],
                'activation_types': probe_results['activation_types'],
                'metrics': {}
            }
            for act_type in probe_results['metrics']:
                probe_json['metrics'][act_type] = {}
                for key, values in probe_results['metrics'][act_type].items():
                    probe_json['metrics'][act_type][key] = [float(v) for v in values]
            json.dump(probe_json, f, indent=2)
        print(f"Probe results saved to {probe_file}")
        
        return {
            'skewness': skewness_results,
            'probes': probe_results
        }
    
    def plot_skewness_results(self, skewness_results: Dict, act_type: str = "hidden_state", save_path: str = None):
        """
        绘制偏度分析结果（类似论文Figure 2）
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        metrics = ['kurtosis', 'hoyer', 'gini']
        titles = ['Kurtosis', 'Hoyer', 'Gini']
        
        data = skewness_results[act_type]
        layers = data['layers']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            
            contextual = data['contextual'][metric]
            parametric = data['parametric'][metric]
            
            ax.plot(layers, contextual, label='Contextual (a_C)', color='blue', linewidth=2)
            ax.plot(layers, parametric, label='Parametric (a_M)', color='red', linewidth=2)
            
            ax.set_xlabel('Layer')
            ax.set_ylabel(title)
            ax.set_title(f'{title} vs Layer')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Skewness plot saved to {save_path}")
        else:
            plt.show()
    
    def plot_probe_results(self, probe_results: Dict, save_path: str = None):
        """
        绘制探测器结果（类似论文Figure 3）
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        metrics = ['accuracy', 'auroc', 'auprc']
        titles = ['Accuracy', 'AUROC', 'AUPRC']
        colors = {'hidden_state': 'red', 'mlp': 'blue', 'attn': 'green'}
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx]
            
            for act_type in probe_results['activation_types']:
                if act_type not in probe_results['metrics']:
                    continue
                
                mean = probe_results['metrics'][act_type][f'{metric}_mean']
                std = probe_results['metrics'][act_type][f'{metric}_std']
                layers = probe_results['layers'][:len(mean)]
                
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
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Probe plot saved to {save_path}")
        else:
            plt.show()


if __name__ == "__main__":
    # 运行实验
    experiment = KnowledgeSelectionExperiment(
        model_name="/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf",
        dataset_name="nqswap",
        data_dir="./data",
        results_dir="./results",
        device="cuda"
    )
    
    # 运行实验
    results = experiment.run_experiment(
        max_samples=100,  # 测试时使用100个样本
        num_seeds=5,  # 测试时使用5个种子
        activation_types=["hidden_state"]  # 先只测试hidden_state
    )
    
    # 绘制结果
    experiment.plot_skewness_results(
        results['skewness'],
        act_type="hidden_state",
        save_path="./results/skewness_analysis_plot.png"
    )
    
    experiment.plot_probe_results(
        results['probes'],
        save_path="./results/selection_probe_plot.png"
    )
