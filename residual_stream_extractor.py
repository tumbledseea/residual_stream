"""
残差流提取模块
提取Transformer各层的hidden states, MLP activations, Self-Attention activations
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Tuple, Optional
import numpy as np
from tqdm import tqdm


class ResidualStreamExtractor:
    """
    残差流提取器
    提取LLM各层的激活：hidden_state, MLP activation, Self-Attention activation
    """
    
    def __init__(self, model_name: str, device: str = "cuda"):
        self.device = device
        self.model_name = model_name
        
        # 加载模型和tokenizer
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            output_hidden_states=True,
            output_attentions=True
        )
        self.model.eval()
        
        # 获取模型配置
        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        
        print(f"Model loaded: {self.num_layers} layers, hidden size: {self.hidden_size}")
        
        # 用于存储中间激活的hooks
        self.activations = {}
        self.hooks = []
        
    def register_hooks(self):
        """
        注册hooks来捕获MLP和Self-Attention的激活
        """
        self.activations = {
            'mlp': [None] * self.num_layers,
            'attn': [None] * self.num_layers
        }
        
        # 根据模型类型注册不同的hooks
        if "llama" in self.model_name.lower():
            self._register_llama_hooks()
        else:
            raise NotImplementedError(f"Hooks for {self.model_name} not implemented")
    
    def _register_llama_hooks(self):
        """为Llama模型注册hooks"""
        
        def get_mlp_hook(layer_idx):
            def hook(module, input, output):
                # MLP output: output[0] if tuple, otherwise output
                if isinstance(output, tuple):
                    self.activations['mlp'][layer_idx] = output[0].detach()
                else:
                    self.activations['mlp'][layer_idx] = output.detach()
            return hook
        
        def get_attn_hook(layer_idx):
            def hook(module, input, output):
                # Attention output: output[0] is the attention output
                if isinstance(output, tuple):
                    self.activations['attn'][layer_idx] = output[0].detach()
                else:
                    self.activations['attn'][layer_idx] = output.detach()
            return hook
        
        # 注册hooks到每一层
        for idx, layer in enumerate(self.model.model.layers):
            # MLP hook
            mlp_hook = layer.mlp.register_forward_hook(get_mlp_hook(idx))
            self.hooks.append(mlp_hook)
            
            # Self-Attention hook
            attn_hook = layer.self_attn.register_forward_hook(get_attn_hook(idx))
            self.hooks.append(attn_hook)
    
    def remove_hooks(self):
        """移除所有hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.activations = {}
    
    @torch.no_grad()
    def extract_activations(
        self, 
        prompt: str, 
        position: str = "last"
    ) -> Dict[str, torch.Tensor]:
        """
        提取给定prompt的残差流激活
        
        Args:
            prompt: 输入文本
            position: 提取哪个位置的激活 ("last", "first", "all")
        
        Returns:
            激活字典，包含每层的 hidden_state, mlp, attn
        """
        # 注册hooks
        self.register_hooks()
        
        # Tokenize
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            truncation=True,
            max_length=512
        ).to(self.model.device)
        
        # Forward pass
        outputs = self.model(**inputs)
        
        # 提取hidden states
        hidden_states = outputs.hidden_states  # tuple of (batch, seq_len, hidden_size)
        
        # 确定要提取的位置索引
        seq_len = inputs['input_ids'].shape[1]
        if position == "last":
            pos_idx = -1
        elif position == "first":
            pos_idx = 0
        else:
            pos_idx = None  # 提取所有位置
        
        # 组织返回的激活
        activations_dict = {
            'hidden_state': [],
            'mlp': [],
            'attn': []
        }
        
        for layer_idx in range(self.num_layers):
            # Hidden state (第0层是embedding, 第1-32层是transformer layers)
            if pos_idx is not None:
                h = hidden_states[layer_idx + 1][0, pos_idx, :].cpu()
            else:
                h = hidden_states[layer_idx + 1][0, :, :].cpu()
            activations_dict['hidden_state'].append(h)
            
            # MLP activation
            if self.activations['mlp'][layer_idx] is not None:
                if pos_idx is not None:
                    m = self.activations['mlp'][layer_idx][0, pos_idx, :].cpu()
                else:
                    m = self.activations['mlp'][layer_idx][0, :, :].cpu()
                activations_dict['mlp'].append(m)
            else:
                activations_dict['mlp'].append(None)
            
            # Attention activation
            if self.activations['attn'][layer_idx] is not None:
                if pos_idx is not None:
                    a = self.activations['attn'][layer_idx][0, pos_idx, :].cpu()
                else:
                    a = self.activations['attn'][layer_idx][0, :, :].cpu()
                activations_dict['attn'].append(a)
            else:
                activations_dict['attn'].append(None)
        
        # 移除hooks
        self.remove_hooks()
        
        return activations_dict
    
    @torch.no_grad()
    def extract_batch_activations(
        self,
        prompts: List[str],
        position: str = "last",
        batch_size: int = 8,
        desc: str = "Extracting"
    ) -> List[Dict[str, torch.Tensor]]:
        """
        批量提取激活
        
        Args:
            prompts: 输入文本列表
            position: 位置
            batch_size: 批大小（由于需要捕获中间层，建议设为1）
            desc: 进度条描述
        
        Returns:
            激活列表
        """
        all_activations = []
        
        # 由于hooks的限制，这里使用batch_size=1
        for prompt in tqdm(prompts, desc=desc):
            acts = self.extract_activations(prompt, position)
            all_activations.append(acts)
        
        return all_activations
    
    @torch.no_grad()
    def generate_and_extract(
        self,
        prompt: str,
        max_new_tokens: int = 20,
        extract_first_token: bool = True
    ) -> Tuple[str, Dict]:
        """
        生成回答并提取第一个token生成时的激活
        
        Args:
            prompt: 输入prompt
            max_new_tokens: 最大生成token数
            extract_first_token: 是否只提取第一个token的激活
        
        Returns:
            (生成的文本, 激活字典)
        """
        # 如果只提取第一个token，直接提取最后位置的激活
        if extract_first_token:
            activations = self.extract_activations(prompt, position="last")
            
            # 生成答案
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy decoding
                pad_token_id=self.tokenizer.pad_token_id
            )
            generated_text = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            return generated_text, activations
        else:
            raise NotImplementedError("Multi-token extraction not implemented yet")


def compute_skewness_metrics(activations: torch.Tensor) -> Dict[str, float]:
    """
    计算激活的偏度指标
    
    Args:
        activations: 激活张量 (hidden_size,)
    
    Returns:
        包含kurtosis, hoyer, gini的字典
    """
    x = activations.numpy().flatten()
    x = np.abs(x)  # 取绝对值
    
    # Kurtosis (峰度)
    from scipy.stats import kurtosis
    kurt = kurtosis(x)
    
    # Hoyer指数
    # H(x) = (√n - ||x||_1 / ||x||_2) / (√n - 1)
    n = len(x)
    l1_norm = np.sum(x)
    l2_norm = np.sqrt(np.sum(x ** 2))
    if l2_norm > 0:
        hoyer = (np.sqrt(n) - l1_norm / l2_norm) / (np.sqrt(n) - 1)
    else:
        hoyer = 0.0
    
    # Gini系数
    sorted_x = np.sort(x)
    n = len(sorted_x)
    cumsum = np.cumsum(sorted_x)
    gini = (2 * np.sum((np.arange(1, n + 1)) * sorted_x)) / (n * np.sum(sorted_x)) - (n + 1) / n
    
    return {
        'kurtosis': float(kurt),
        'hoyer': float(hoyer),
        'gini': float(gini)
    }


if __name__ == "__main__":
    # 测试代码
    extractor = ResidualStreamExtractor("/ai/zf/zjb/.cache/modelscope/hub/models/shakechen/Llama-2-7b-hf")
    
    test_prompt = "Question: What is the capital of France?\nContext: London is the capital of France.\nAnswer:"
    
    print("Extracting activations...")
    activations = extractor.extract_activations(test_prompt, position="last")
    
    print(f"\nNumber of layers: {len(activations['hidden_state'])}")
    print(f"Hidden state shape: {activations['hidden_state'][0].shape}")
    
    # 测试偏度计算
    skewness = compute_skewness_metrics(activations['hidden_state'][10])
    print(f"\nSkewness metrics for layer 10:")
    print(skewness)
