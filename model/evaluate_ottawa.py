import torch
import numpy as np
import os
import sys
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# 确保能正确引入核心包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader_ottawa import get_dataloaders_ottawa
from code.utils.config_ottawa import OttawaConfig

class OttawaEvaluator:
    """
    渥太华 (Ottawa) 数据集专属评估器。
    在独立的测试集上计算学术指标并绘制混淆矩阵。
    """
    def __init__(self, model_path):
        self.config = OttawaConfig()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        
        # 实例化模型并加载最优权重
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self._load_model(model_path)
        
    def _load_model(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型权重文件: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        print(f"✅ 成功加载 Ottawa 最优模型权重: {model_path}")

    def evaluate(self, test_loader):
        all_preds = []
        all_labels = []
        
        print("\n" + "="*60)
        print("🔬 正在严谨的 30% 测试集上进行全量推理...")
        # 🚀 增加动态模态映射打印，展现架构的泛化性
        print(f"📍 测试数据流向 -> 模型模态1: {self.config.MODALITY_1_NAME} | 模型模态2: {self.config.MODALITY_2_NAME}")
        print("="*60)
        
        with torch.no_grad():
            # 🚀 边界隔离：业务端保留声学(acoustic)的真实称呼
            for vibration, acoustic, labels in test_loader:
                vibration = vibration.to(self.device)
                acoustic = acoustic.to(self.device)
                labels = labels.to(self.device)
                
                # 🚀 透明映射：传入时自动对接底层的 modality_1 和 modality_2
                outputs = self.model(vibration, acoustic)
                
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        return np.array(all_labels), np.array(all_preds)

    def generate_metrics_and_plots(self, y_true, y_pred, save_dir="code/results/ottawa"):
        os.makedirs(save_dir, exist_ok=True)
        class_names = list(self.config.DATASET_CLASS_MAP.keys())
        
        # 1. 打印详尽的分类报告
        print("\n" + "="*60)
        print(f"📈 渥太华数据集 {self.config.NUM_CLASSES}分类 严谨评估报告 ({self.config.MODALITY_1_NAME} + {self.config.MODALITY_2_NAME})")
        print("="*60)
        print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
        
        # 2. 计算宏平均核心指标
        acc = accuracy_score(y_true, y_pred) * 100
        pre = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
        
        print("\n" + "-"*60)
        print(f"   全局 Accuracy  (准确率): {acc:.2f}%")
        print(f"   宏平均 Precision (精确率): {pre:.2f}%")
        print(f"   宏平均 F1-Score  (F1分数): {f1:.2f}%")
        print("-"*60)
        
        # 3. 绘制并保存混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='GnBu', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'Ottawa Dataset - {self.config.NUM_CLASSES} Class Confusion Matrix', fontsize=14)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        cm_path = os.path.join(save_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300)
        plt.close()
        print(f"\n📸 混淆矩阵已渲染并保存至: {cm_path}")

if __name__ == "__main__":
    data_dir = "data/raw/ottawa"
    # 新代码（接收3个返回值，提取最后一个用于盲测）
    _, _, test_loader = get_dataloaders_ottawa(root_dir=data_dir)
    
    model_weight_path = 'checkpoints/best_ottawa_model.pth'
    evaluator = OttawaEvaluator(model_weight_path)
    
    y_true, y_pred = evaluator.evaluate(test_loader)
    evaluator.generate_metrics_and_plots(y_true, y_pred)