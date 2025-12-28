"""
主实验运行脚本
运行所有实验并生成结果
"""

import argparse
import os
import sys

from conflict_detection import KnowledgeConflictDetectionExperiment
from knowledge_selection import KnowledgeSelectionExperiment


def run_conflict_detection_experiment(args):
    """
    运行实验1: 知识冲突检测
    """
    print("\n" + "="*70)
    print("EXPERIMENT 1: Knowledge Conflict Detection")
    print("="*70)
    
    experiment = KnowledgeConflictDetectionExperiment(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        device=args.device
    )
    
    results = experiment.run_experiment(
        max_samples=args.max_samples,
        num_seeds=args.num_seeds,
        activation_types=args.activation_types
    )
    
    # 绘制结果
    plot_path = os.path.join(
        args.results_dir,
        f"conflict_detection_{args.dataset_name}_{args.model_name.split('/')[-1]}.png"
    )
    experiment.plot_results(results, save_path=plot_path)
    
    print(f"\n✓ Experiment 1 completed!")
    print(f"  Results saved to: {args.results_dir}")
    

def run_knowledge_selection_experiment(args):
    """
    运行实验2: 知识源预测
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2: Knowledge Source Selection Prediction")
    print("="*70)
    
    experiment = KnowledgeSelectionExperiment(
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        device=args.device
    )
    
    results = experiment.run_experiment(
        max_samples=args.max_samples,
        num_seeds=args.num_seeds,
        activation_types=args.activation_types
    )
    
    # 绘制偏度结果
    for act_type in args.activation_types:
        skewness_plot_path = os.path.join(
            args.results_dir,
            f"skewness_{act_type}_{args.dataset_name}_{args.model_name.split('/')[-1]}.png"
        )
        experiment.plot_skewness_results(
            results['skewness'],
            act_type=act_type,
            save_path=skewness_plot_path
        )
    
    # 绘制探测器结果
    probe_plot_path = os.path.join(
        args.results_dir,
        f"selection_probe_{args.dataset_name}_{args.model_name.split('/')[-1]}.png"
    )
    experiment.plot_probe_results(results['probes'], save_path=probe_plot_path)
    
    print(f"\n✓ Experiment 2 completed!")
    print(f"  Results saved to: {args.results_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Run experiments for 'Analysing the Residual Stream of Language Models Under Knowledge Conflicts'"
    )
    
    # 实验选择
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["conflict_detection", "knowledge_selection", "all"],
        default="all",
        help="Which experiment to run"
    )
    
    # 模型和数据集
    parser.add_argument(
        "--model_name",
        type=str,
        default="meta-llama/Meta-Llama-3-8B",
        help="Model name or path"
    )
    
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="nqswap",
        choices=["nqswap", "macnoise", "conflictqa"],
        help="Dataset name"
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data",
        help="Data directory"
    )
    
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./results",
        help="Results directory"
    )
    
    # 实验参数
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to use (None for all)"
    )
    
    parser.add_argument(
        "--num_seeds",
        type=int,
        default=20,
        help="Number of random seeds for probing (paper uses 20)"
    )
    
    parser.add_argument(
        "--activation_types",
        type=str,
        nargs="+",
        default=["hidden_state", "mlp", "attn"],
        choices=["hidden_state", "mlp", "attn"],
        help="Types of activations to analyze"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)"
    )
    
    args = parser.parse_args()
    
    # 创建结果目录
    os.makedirs(args.results_dir, exist_ok=True)
    
    # 打印配置
    print("\n" + "="*70)
    print("CONFIGURATION")
    print("="*70)
    print(f"Model: {args.model_name}")
    print(f"Dataset: {args.dataset_name}")
    print(f"Data directory: {args.data_dir}")
    print(f"Results directory: {args.results_dir}")
    print(f"Max samples: {args.max_samples if args.max_samples else 'All'}")
    print(f"Number of seeds: {args.num_seeds}")
    print(f"Activation types: {', '.join(args.activation_types)}")
    print(f"Device: {args.device}")
    print("="*70)
    
    # 运行实验
    try:
        if args.experiment in ["conflict_detection", "all"]:
            run_conflict_detection_experiment(args)
        
        if args.experiment in ["knowledge_selection", "all"]:
            run_knowledge_selection_experiment(args)
        
        print("\n" + "="*70)
        print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("="*70)
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
