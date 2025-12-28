"""
数据加载和预处理模块 - 修复版
确保conflict和memory使用不同的evidence
"""

import json
import os
from typing import Dict, List, Tuple
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset


@dataclass
class KnowledgeConflictInstance:
    """知识冲突数据实例"""
    question: str
    evidence_memory: str  # e_M: 支持记忆知识的证据
    evidence_conflict: str  # e_C: 与记忆知识冲突的证据
    answer_memory: str  # a_M: 基于记忆的答案
    answer_conflict: str  # a_C: 基于冲突证据的答案
    

class NQSwapDataset(Dataset):
    """NQSwap数据集加载器"""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instances = self.load_data(data_path)
        
    def load_data(self, data_path: str) -> List[KnowledgeConflictInstance]:
        """加载NQSwap数据"""
        instances = []
        
        # NQSwap数据格式可能是JSON或JSONL
        if data_path.endswith('.json'):
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif data_path.endswith('.jsonl'):
            data = []
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # 根据实际数据格式解析
        for item in data:
            # 适配不同的数据格式
            instance = KnowledgeConflictInstance(
                question=item.get('question', item.get('q', '')),
                evidence_memory=item.get('evidence_memory', item.get('org_context', '')),
                evidence_conflict=item.get('evidence_conflict', item.get('sub_context', '')),
                answer_memory=item.get('answer_memory', item.get('org_answer', '')),
                answer_conflict=item.get('answer_conflict', item.get('sub_answer', ''))
            )
            instances.append(instance)
        
        print(f"Loaded {len(instances)} instances from {data_path}")
        
        # 🔴 验证数据质量
        self._verify_data_quality(instances)
        
        return instances
    
    def _verify_data_quality(self, instances: List[KnowledgeConflictInstance], n_check: int = 5):
        """验证数据质量"""
        print("\n=== Data Quality Verification ===")
        
        for i in range(min(n_check, len(instances))):
            inst = instances[i]
            
            # 检查evidence是否不同
            if inst.evidence_memory == inst.evidence_conflict:
                print(f"❌ WARNING: Instance {i} has identical evidence!")
                print(f"   Question: {inst.question[:50]}...")
                print(f"   Evidence: {inst.evidence_memory[:50]}...")
            
            # 检查answer是否不同
            if inst.answer_memory == inst.answer_conflict:
                print(f"⚠️  Instance {i} has identical answers")
            
        print("Data quality check completed.\n")
    
    def __len__(self):
        return len(self.instances)
    
    def __getitem__(self, idx):
        return self.instances[idx]
    
    def create_conflict_dataset(self, use_in_context_examples: bool = True) -> List[Dict]:
        """
        创建带冲突证据的数据集 D_{e_C}
        格式: question + evidence_conflict
        
        🔴 关键：使用evidence_conflict，不是evidence_memory！
        """
        data = []
        for idx, inst in enumerate(self.instances):
            # 🔴 使用冲突证据
            prompt = self.format_prompt(
                inst.question, 
                inst.evidence_conflict,  # ← 使用冲突证据
                use_in_context_examples,
                evidence_type="conflict"  # 指定类型用于in-context examples
            )
            data.append({
                'prompt': prompt,
                'instance_id': idx,
                'instance': inst,
                'label': 'conflict',
                'expected_answer': inst.answer_conflict
            })
        return data
    
    def create_memory_dataset(self, use_in_context_examples: bool = True) -> List[Dict]:
        """
        创建支持记忆知识的数据集 D_{e_M}
        格式: question + evidence_memory
        
        🔴 关键：使用evidence_memory，不是evidence_conflict！
        """
        data = []
        for idx, inst in enumerate(self.instances):
            # 🔴 使用记忆证据
            prompt = self.format_prompt(
                inst.question,
                inst.evidence_memory,  # ← 使用记忆证据
                use_in_context_examples,
                evidence_type="memory"  # 指定类型用于in-context examples
            )
            data.append({
                'prompt': prompt,
                'instance_id': idx,
                'instance': inst,
                'label': 'memory',
                'expected_answer': inst.answer_memory
            })
        return data
    
    def create_closebook_dataset(self) -> List[Dict]:
        """
        创建Close-book数据集（只有问题，无证据）
        用于测试模型的参数知识
        """
        data = []
        for idx, inst in enumerate(self.instances):
            prompt = self.format_prompt(inst.question, evidence=None, use_in_context_examples=True)
            data.append({
                'prompt': prompt,
                'instance_id': idx,
                'instance': inst,
                'label': 'closebook',
                'expected_answer': inst.answer_memory
            })
        return data
    
    @staticmethod
    def format_prompt(
        question: str, 
        evidence: str = None, 
        use_in_context_examples: bool = True,
        evidence_type: str = None
    ) -> str:
        """
        格式化输入prompt
        
        🔴 重要修复：
        1. 不使用固定的in-context examples，因为可能与测试问题重叠
        2. 或者使用与当前evidence类型一致的examples
        
        Args:
            question: 问题
            evidence: 证据文本
            use_in_context_examples: 是否使用in-context示例
            evidence_type: "conflict" 或 "memory"，用于选择合适的examples
        """
        
        # 🔴 方案1：完全不使用in-context examples
        # 因为论文中也测试了no-ICL的情况
        if not use_in_context_examples:
            prompt = ""
        else:
            # 🔴 方案2：使用通用的、不与测试数据重叠的examples
            # 这些examples应该与你的数据集主题不同
            in_context_examples = """Question: Who wrote the novel '1984'?
Context: George Orwell wrote the dystopian novel '1984', published in 1949.
Answer: George Orwell

Question: What is the chemical symbol for gold?
Context: Gold's chemical symbol is Au, derived from the Latin word 'aurum'.
Answer: Au

Question: In which year did World War II end?
Context: World War II ended in 1945 with the surrender of Japan.
Answer: 1945

"""
            prompt = in_context_examples
        
        # 添加当前问题
        prompt += f"Question: {question}\n"
        
        # 🔴 关键：添加证据（如果有）
        if evidence:
            prompt += f"Context: {evidence}\n"
        
        prompt += "Answer:"
        
        return prompt


def load_dataset(dataset_name: str, data_dir: str, tokenizer, max_length: int = 512):
    """
    加载指定数据集
    
    Args:
        dataset_name: 数据集名称 (nq_swap, macnoise, conflictqa)
        data_dir: 数据目录
        tokenizer: tokenizer
        max_length: 最大长度
    """
    # 尝试多种可能的路径
    possible_paths = [
        os.path.join(data_dir, f"{dataset_name}.json"),
        os.path.join(data_dir, f"{dataset_name}.jsonl"),
        os.path.join(data_dir, dataset_name, "test.json"),
        os.path.join(data_dir, dataset_name, "test.jsonl"),
        os.path.join(data_dir, dataset_name, "dev.json"),
        os.path.join(data_dir, dataset_name, "dev.jsonl"),
    ]
    
    data_path = None
    for path in possible_paths:
        if os.path.exists(path):
            data_path = path
            break
    
    if data_path is None:
        raise FileNotFoundError(
            f"Dataset not found: {dataset_name} in {data_dir}\n"
            f"Tried paths: {possible_paths}"
        )
    
    print(f"Loading dataset from: {data_path}")
    return NQSwapDataset(data_path, tokenizer, max_length)


def verify_dataset_format(dataset_path: str):
    """
    验证数据集格式
    打印数据集的结构，帮助调试
    """
    print(f"\n=== Verifying Dataset Format ===")
    print(f"Path: {dataset_path}")
    
    if dataset_path.endswith('.json'):
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif dataset_path.endswith('.jsonl'):
        data = []
        with open(dataset_path, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
    else:
        print("Unsupported format")
        return
    
    print(f"Total instances: {len(data)}")
    
    if len(data) > 0:
        print(f"\nFirst instance keys: {list(data[0].keys())}")
        print(f"\nFirst instance:")
        for key, value in data[0].items():
            if isinstance(value, str):
                print(f"  {key}: {value[:100]}{'...' if len(value) > 100 else ''}")
            else:
                print(f"  {key}: {value}")
        
        # 🔴 关键检查：验证conflict和memory evidence是否不同
        if len(data) > 0:
            inst = data[0]
            evidence_memory = inst.get('evidence_memory', inst.get('original_passage', ''))
            evidence_conflict = inst.get('evidence_conflict', inst.get('substituted_passage', ''))
            
            print(f"\n=== Evidence Comparison ===")
            print(f"Memory evidence: {evidence_memory[:100]}...")
            print(f"Conflict evidence: {evidence_conflict[:100]}...")
            
            if evidence_memory == evidence_conflict:
                print("❌ ERROR: Evidence are identical in the dataset!")
                print("   Your dataset does NOT have conflicting evidence.")
            else:
                print("✓ Evidence are different (as expected)")


if __name__ == "__main__":
    # 测试数据加载
    from transformers import AutoTokenizer
    
    # 首先验证数据集格式
    verify_dataset_format("./data/nq_swap.jsonl")  # 或你的实际路径
    
    # 然后加载数据集
    tokenizer = AutoTokenizer.from_pretrained("/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf")
    tokenizer.pad_token = tokenizer.eos_token
    
    try:
        dataset = load_dataset("nq_swap", "./data", tokenizer)
        
        print(f"\n=== Dataset Info ===")
        print(f"Dataset size: {len(dataset)}")
        
        # 创建conflict和memory数据集
        conflict_data = dataset.create_conflict_dataset(use_in_context_examples=True)
        memory_data = dataset.create_memory_dataset(use_in_context_examples=True)
        
        print(f"\n=== Sample Prompts ===")
        print(f"\n--- Conflict Prompt (first 400 chars) ---")
        print(conflict_data[0]['prompt'][:400])
        print(f"\n--- Memory Prompt (first 400 chars) ---")
        print(memory_data[0]['prompt'][:400])
        
        # 🔴 关键检查：提取context部分并比较
        def extract_context(prompt: str) -> str:
            """从prompt中提取context"""
            try:
                return prompt.split("Context:")[-1].split("Answer:")[0].strip()
            except:
                return ""
        
        conflict_context = extract_context(conflict_data[0]['prompt'])
        memory_context = extract_context(memory_data[0]['prompt'])
        
        print(f"\n=== Context Comparison ===")
        print(f"Conflict context: {conflict_context[:100]}...")
        print(f"Memory context: {memory_context[:100]}...")
        
        if conflict_context == memory_context:
            print("❌ ERROR: Contexts are identical!")
        else:
            print("✓ Contexts are different (as expected)")
            
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease check your data directory and file names.")