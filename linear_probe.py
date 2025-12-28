"""
线性探测分类器模块
实现论文中的Logistic Regression探测器，带L1正则化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
import os
import pickle


class LinearProbe(nn.Module):
    """
    线性探测器: y = sigmoid(x @ W)
    """
    
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1, bias=False)
        # 初始化权重
        nn.init.xavier_uniform_(self.linear.weight)
    
    def forward(self, x):
        """
        Args:
            x: (batch_size, input_dim)
        Returns:
            logits: (batch_size, 1)
        """
        return self.linear(x)


class ActivationDataset(Dataset):
    """激活数据集"""
    
    def __init__(self, activations: List[torch.Tensor], labels: List[int]):
        """
        Args:
            activations: 激活列表，每个是 (hidden_size,)
            labels: 标签列表 (0 or 1)
        """
        self.activations = activations
        self.labels = labels
        
    def __len__(self):
        return len(self.activations)
    
    def __getitem__(self, idx):
        return self.activations[idx], self.labels[idx]


class LinearProbeTrainer:
    """
    线性探测器训练器
    使用L1正则化的逻辑回归
    Loss = -log P(y=y_i) + lambda * ||W||_1
    """
    
    def __init__(
        self,
        input_dim: int,
        lambda_l1: float = 3e-4,
        learning_rate: float = 1e-3,
        num_epochs: int = 100,
        batch_size: int = 32,
        device: str = "cuda",
        early_stopping_patience: int = 10
    ):
        self.input_dim = input_dim
        self.lambda_l1 = lambda_l1
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.device = device
        self.early_stopping_patience = early_stopping_patience
        
        self.model = None
        self.best_model_state = None
        
    def train(
        self,
        train_activations: List[torch.Tensor],
        train_labels: List[int],
        val_activations: List[torch.Tensor] = None,
        val_labels: List[int] = None,
        verbose: bool = True
    ) -> Dict[str, List[float]]:
        """
        训练探测器
        
        Returns:
            训练历史字典
        """
        # 创建模型
        self.model = LinearProbe(self.input_dim).to(self.device)
        
        # 创建数据集
        train_dataset = ActivationDataset(train_activations, train_labels)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        
        # 优化器 (不在optimizer中加L1，而是手动添加)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        
        # 训练历史
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        # 训练循环
        for epoch in range(self.num_epochs):
            self.model.train()
            train_losses = []
            train_preds = []
            train_true = []
            
            for batch_acts, batch_labels in train_loader:
                batch_acts = batch_acts.to(self.device)
                batch_labels = batch_labels.float().to(self.device)
                
                # Forward
                logits = self.model(batch_acts).squeeze()
                
                # BCE loss
                bce_loss = criterion(logits, batch_labels)
                
                # L1 regularization
                l1_reg = torch.sum(torch.abs(self.model.linear.weight))
                
                # Total loss
                loss = bce_loss + self.lambda_l1 * l1_reg
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # 记录
                train_losses.append(loss.item())
                preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
                train_preds.extend(preds)
                train_true.extend(batch_labels.cpu().numpy())
            
            # 计算训练指标
            train_loss = np.mean(train_losses)
            train_acc = accuracy_score(train_true, train_preds)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # 验证
            if val_activations is not None:
                val_metrics = self.evaluate(val_activations, val_labels)
                val_loss = val_metrics['loss']
                val_acc = val_metrics['accuracy']
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.best_model_state = self.model.state_dict().copy()
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= self.early_stopping_patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch+1}")
                    break
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{self.num_epochs} - "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                          f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{self.num_epochs} - "
                          f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return history
    
    @torch.no_grad()
    def evaluate(
        self,
        activations: List[torch.Tensor],
        labels: List[int]
    ) -> Dict[str, float]:
        """
        评估探测器
        
        Returns:
            包含accuracy, auroc, auprc, loss的字典
        """
        self.model.eval()
        
        dataset = ActivationDataset(activations, labels)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        all_preds = []
        all_probs = []
        all_labels = []
        losses = []
        
        criterion = nn.BCEWithLogitsLoss()
        
        for batch_acts, batch_labels in loader:
            batch_acts = batch_acts.to(self.device)
            batch_labels = batch_labels.float().to(self.device)
            
            logits = self.model(batch_acts).squeeze()
            probs = torch.sigmoid(logits)
            
            # Loss
            bce_loss = criterion(logits, batch_labels)
            l1_reg = torch.sum(torch.abs(self.model.linear.weight))
            loss = bce_loss + self.lambda_l1 * l1_reg
            losses.append(loss.item())
            
            # 预测
            preds = (probs > 0.5).cpu().numpy()
            all_preds.extend(preds)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
        
        # 计算指标
        accuracy = accuracy_score(all_labels, all_preds)
        
        # 如果只有一个类别，AUROC和AUPRC无法计算
        try:
            auroc = roc_auc_score(all_labels, all_probs)
            auprc = average_precision_score(all_labels, all_probs)
        except ValueError:
            auroc = 0.0
            auprc = 0.0
        
        return {
            'accuracy': accuracy,
            'auroc': auroc,
            'auprc': auprc,
            'loss': np.mean(losses)
        }
    
    def save(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'lambda_l1': self.lambda_l1,
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path)
        self.model = LinearProbe(checkpoint['input_dim']).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.lambda_l1 = checkpoint['lambda_l1']


def train_probes_with_multiple_seeds(
    train_activations: List[torch.Tensor],
    train_labels: List[int],
    test_activations: List[torch.Tensor],
    test_labels: List[int],
    num_seeds: int = 20,
    **trainer_kwargs
) -> Dict[str, Dict[str, float]]:
    """
    使用多个随机种子训练探测器并计算平均值和标准差
    
    Returns:
        包含mean和std的指标字典
    """
    results = {
        'accuracy': [],
        'auroc': [],
        'auprc': []
    }
    
    for seed in tqdm(range(num_seeds), desc="Training with multiple seeds"):
        # 设置随机种子
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # 划分训练/验证集
        train_acts, val_acts, train_labs, val_labs = train_test_split(
            train_activations,
            train_labels,
            test_size=0.2,
            random_state=seed,
            stratify=train_labels
        )
        
        # 训练探测器
        input_dim = train_activations[0].shape[0]
        trainer = LinearProbeTrainer(input_dim=input_dim, **trainer_kwargs)
        trainer.train(
            train_acts, train_labs,
            val_acts, val_labs,
            verbose=False
        )
        
        # 在测试集上评估
        test_metrics = trainer.evaluate(test_activations, test_labels)
        
        results['accuracy'].append(test_metrics['accuracy'])
        results['auroc'].append(test_metrics['auroc'])
        results['auprc'].append(test_metrics['auprc'])
    
    # 计算统计量
    stats = {}
    for metric in ['accuracy', 'auroc', 'auprc']:
        stats[f'{metric}_mean'] = np.mean(results[metric])
        stats[f'{metric}_std'] = np.std(results[metric])
    
    return stats


if __name__ == "__main__":
    # 测试代码
    print("Testing Linear Probe...")
    
    # 创建虚拟数据
    n_samples = 1000
    input_dim = 4096
    
    # 生成随机激活
    activations_pos = [torch.randn(input_dim) + 0.5 for _ in range(n_samples // 2)]
    activations_neg = [torch.randn(input_dim) - 0.5 for _ in range(n_samples // 2)]
    activations = activations_pos + activations_neg
    labels = [1] * (n_samples // 2) + [0] * (n_samples // 2)
    
    # 划分训练/测试集
    train_acts, test_acts, train_labs, test_labs = train_test_split(
        activations, labels, test_size=0.2, stratify=labels
    )
    
    # 训练探测器
    trainer = LinearProbeTrainer(
        input_dim=input_dim,
        lambda_l1=3e-4,
        num_epochs=50,
        batch_size=32
    )
    
    print("Training...")
    history = trainer.train(train_acts, train_labs, test_acts, test_labs)
    
    print("\nEvaluating...")
    metrics = trainer.evaluate(test_acts, test_labs)
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Test AUROC: {metrics['auroc']:.4f}")
    print(f"Test AUPRC: {metrics['auprc']:.4f}")
