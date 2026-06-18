import torch
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE

# 确保能正确引入核心包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader_ottawa import get_dataloaders_ottawa
from code.utils.config_ottawa import OttawaConfig

class OttawaFeatureVisualizer:
    """
    渥太华 (Ottawa) 数据集专属 t-SNE 可视化器。
    1. 提取对齐前的独立模态特征 (Modality 1 & Modality 2) 并降维对比。
    2. 提取分类器前一层的高维融合特征 (After alignment) 并降维聚类。
    """
    def __init__(self, model_path):
        self.config = OttawaConfig()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        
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
        print(f"✅ 成功加载 Ottawa 模型进行特征提取: {model_path}")

    # ==========================================
    # 🌟 提取对齐前的特征 (Modality 1 vs Modality 2)
    # ==========================================
    def extract_features_before_alignment(self, dataloader):
        features_mod1 = []
        features_mod2 = []
        labels_list = []
        
        # 拦截 CNN 提取器输出，并沿着序列维度进行平均池化
        def hook_mod1(module, input, output):
            pooled = output.mean(dim=-1).detach().cpu().numpy()
            features_mod1.append(pooled)
            
        def hook_mod2(module, input, output):
            pooled = output.mean(dim=-1).detach().cpu().numpy()
            features_mod2.append(pooled)
            
        # 🚀 核心重构：拦截底层抽象的 cnn_mod1 和 cnn_mod2
        h1 = self.model.feature_extractor.cnn_mod1.register_forward_hook(hook_mod1)
        h2 = self.model.feature_extractor.cnn_mod2.register_forward_hook(hook_mod2)
        
        print(f"🔍 正在 Ottawa 测试集上提取【对齐前】的独立模态特征...")
        try:
            with torch.no_grad():
                # 🚀 边界隔离：外层保留真实物理名称
                for vibration, acoustic, labels in dataloader:
                    vibration = vibration.to(self.device)
                    acoustic = acoustic.to(self.device)
                    # 🚀 透明映射，自动传入 modality_1 和 modality_2
                    _ = self.model(vibration, acoustic)
                    labels_list.append(labels.numpy())
        finally:
            h1.remove()
            h2.remove()
        
        all_mod1 = np.concatenate(features_mod1, axis=0)
        all_mod2 = np.concatenate(features_mod2, axis=0)
        all_labels = np.concatenate(labels_list, axis=0)
        return all_mod1, all_mod2, all_labels

    def plot_tsne_before_alignment(self, mod1_features, mod2_features, labels, save_dir="code/results/ottawa"):
        os.makedirs(save_dir, exist_ok=True)
        # 将两种模态的特征拼接到一起进行 t-SNE
        all_features = np.vstack((mod1_features, mod2_features))
        
        print("🚀 正在运行【对齐前】特征的 t-SNE 降维算法...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        tsne_results = tsne.fit_transform(all_features)
        
        # 分离降维后的特征
        half = len(mod1_features)
        tsne_mod1 = tsne_results[:half]
        tsne_mod2 = tsne_results[half:]
        
        plt.figure(figsize=(10, 8))
        cmap = plt.get_cmap('Set2') # Ottawa 使用 Set2 更好地区分 5 类别
        
        # 绘制模态1特征 (圆形)
        scatter_mod1 = plt.scatter(tsne_mod1[:, 0], tsne_mod1[:, 1], 
                                  c=labels, cmap=cmap, marker='o', alpha=0.8, s=40, edgecolors='none')
        # 绘制模态2特征 (三角形)
        scatter_mod2 = plt.scatter(tsne_mod2[:, 0], tsne_mod2[:, 1], 
                                  c=labels, cmap=cmap, marker='^', alpha=0.8, s=40, edgecolors='none')
        
        class_names = list(self.config.DATASET_CLASS_MAP.keys())
        
        # --- 创建类别图例 ---
        handles_classes = [Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=cmap(scatter_mod1.norm(i)), markersize=10) for i in range(len(class_names))]
        legend1 = plt.legend(handles_classes, class_names, title="Ottawa States", 
                             bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
        plt.gca().add_artist(legend1) 
        
        # --- 创建传感器模态图例 (🚀 动态调用物理名称) ---
        handles_sensors = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label=self.config.MODALITY_1_NAME),
            Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=10, label=self.config.MODALITY_2_NAME)
        ]
        plt.legend(handles=handles_sensors, title="Sensors", bbox_to_anchor=(1.05, 0.5), loc='upper left', frameon=True)
        
        plt.title('Ottawa t-SNE Manifold (Before Alignment)', fontsize=14)
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.grid(False) 
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, "tsne_visualization_before_alignment.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📸【对齐前】t-SNE 图已保存至: {save_path}")

    # ==========================================
    # 🌟 提取对齐后的融合特征 (原逻辑保留，但修改内部张量调用)
    # ==========================================
    def extract_features_after_alignment(self, dataloader):
        features_list = []
        labels_list = []
        
        def hook_fn(module, input, output):
            features_list.append(output.detach().cpu().numpy())
            
        hook_handle = self.model.classifier.mlp[2].register_forward_hook(hook_fn)
        
        print("🔍 正在 Ottawa 测试集上提取【对齐后】的高维融合特征...")
        try:
            with torch.no_grad():
                for vibration, acoustic, labels in dataloader:
                    vibration = vibration.to(self.device)
                    acoustic = acoustic.to(self.device)
                    _ = self.model(vibration, acoustic)
                    labels_list.append(labels.numpy())
        finally:
            hook_handle.remove() 
        
        all_features = np.concatenate(features_list, axis=0)
        all_labels = np.concatenate(labels_list, axis=0)
        return all_features, all_labels

    def plot_tsne_after_alignment(self, features, labels, save_dir="code/results/ottawa"):
        os.makedirs(save_dir, exist_ok=True)
        print("🚀 正在运行【对齐后】特征的 t-SNE 降维算法...")
        
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        tsne_results = tsne.fit_transform(features)
        
        plt.figure(figsize=(10, 8))
        
        scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                              c=labels, cmap='Set2', alpha=0.8, s=40, edgecolors='none')
        
        class_names = list(self.config.DATASET_CLASS_MAP.keys())
        
        handles = [Line2D([0], [0], marker='o', color='w', 
                          markerfacecolor=scatter.cmap(scatter.norm(i)), markersize=10) for i in range(len(class_names))]
        plt.legend(handles, class_names, title="Ottawa States", 
                   bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True)
        
        plt.title('Ottawa t-SNE Manifold (After Alignment)', fontsize=14)
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.grid(False) 
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, "tsne_visualization_after_alignment.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📸【对齐后】t-SNE 聚类流形图已保存至: {save_path}")

if __name__ == "__main__":
    data_dir = "data/raw/ottawa" 
    
    # 获取 Ottawa 测试集 
    # 新代码（接收3个返回值，提取最后一个用于盲测）
    _, _, test_loader = get_dataloaders_ottawa(root_dir=data_dir)
    
    model_weight_path = 'checkpoints/best_ottawa_model.pth'
    visualizer = OttawaFeatureVisualizer(model_weight_path)
    
    # 绘制【对齐前】的 t-SNE
    mod1_feats, mod2_feats, lbls_before = visualizer.extract_features_before_alignment(test_loader)
    visualizer.plot_tsne_before_alignment(mod1_feats, mod2_feats, lbls_before)
    
    print("-" * 50)
    
    # 绘制【对齐后】的 t-SNE
    fused_feats, lbls_after = visualizer.extract_features_after_alignment(test_loader)
    visualizer.plot_tsne_after_alignment(fused_feats, lbls_after)