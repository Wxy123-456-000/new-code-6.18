import torch
import numpy as np
import os
import sys

# 确保能正确引入核心包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from code.utils.config_ottawa import OttawaConfig
from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader_ottawa import get_dataloaders_ottawa

class OttawaModelAnalyzer:
    """
    渥太华数据集专属模型各层特征响应审计 (Feature Importance)
    🚀 已修复：Hook 维度索引逻辑，修复了特征维度被错误消减的 Bug
    """
    def __init__(self, model_path):
        self.config = OttawaConfig()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self.load_model(model_path)
    
    def load_model(self, model_path):
        print(f"🔍 正在加载 Ottawa 模型权重进行特征审计: {model_path}")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型权重文件: {model_path}")
            
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        print("✅ 模型加载成功！")
    
    def analyze_feature_importance(self, dataloader):
        vibration, acoustic, _ = next(iter(dataloader))
        vibration = vibration.to(self.device)
        acoustic = acoustic.to(self.device)
        
        feature_maps = {}
        
        # 🚀 修复：增加维度转换逻辑，确保负数索引能够正确定位特征维
        def create_hook(name, feature_dim_index):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    output = output[0]
                
                map_data = output.detach().cpu().numpy()
                
                # 将负数索引转换为实际的整数索引 (例如 -1 -> ndim-1)
                real_feature_dim = feature_dim_index if feature_dim_index >= 0 else map_data.ndim + feature_dim_index
                
                # 动态计算需要消除的维度 (除了 Batch=0 和 特征维度 之外的所有维度)
                axes_to_reduce = tuple(i for i in range(map_data.ndim) if i != 0 and i != real_feature_dim)
                
                # 计算标准差：沿 Batch 和时空维度消除，最终保留特征维度的分布
                std_values = np.std(map_data, axis=axes_to_reduce)
                
                # 保存该层的整体活跃度均值
                feature_maps[name] = np.mean(std_values)
                
            return hook_fn
        
        handles = []
        
        # 1. 拦截底层 CNN
        handles.append(self.model.feature_extractor.cnn_mod1.register_forward_hook(
            create_hook(f'1_{self.config.MODALITY_1_NAME}_CNN_Features', feature_dim_index=1)))
        
        handles.append(self.model.feature_extractor.cnn_mod2.register_forward_hook(
            create_hook(f'1_{self.config.MODALITY_2_NAME}_CNN_Features', feature_dim_index=1)))
            
        # 2. 拦截 Attention & Mamba
        handles.append(self.model.cross_attention.register_forward_hook(
            create_hook('2_CrossModal_Attention_Fused', feature_dim_index=-1)))
            
        handles.append(self.model.bimamba.register_forward_hook(
            create_hook('3_BiMamba_Temporal_Features', feature_dim_index=-1)))
        
        with torch.no_grad():
            _ = self.model(vibration, acoustic)
        
        for handle in handles:
            handle.remove()
                
        return feature_maps
    
if __name__ == "__main__":
    print("="*60)
    print("🛠️ 启动 Ottawa 模型特征重要性分析 (Feature Audit)")
    print("="*60)
    
    data_dir = "data/raw/ottawa"
    _, _, test_loader = get_dataloaders_ottawa(root_dir=data_dir)
    
    model_path = "checkpoints/best_ottawa_model.pth"
    
    try:
        analyzer = OttawaModelAnalyzer(model_path)
        importance = analyzer.analyze_feature_importance(test_loader)
        
        print(f"\n📊 === 各网络层特征响应活跃度 (Mean Std) ===")
        for name in sorted(importance.keys()):
            print(f" 📍 [{name}]: {importance[name]:.4f}")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"\n[!] 警告: {e}")
        print("👉 请先执行 `python code/model/train_ottawa.py` 完成模型训练并生成权重文件。")