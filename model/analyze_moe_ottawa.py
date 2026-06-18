import torch
import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# 确保能正确引入核心包
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader_ottawa import get_dataloaders_ottawa
from code.utils.config_ottawa import OttawaConfig

class OttawaMoEAnalyzer:
    """
    渥太华 (Ottawa) 数据集专属 MoE 专家门控概率分析器
    🚀 已重构为柔性抽象模态，支持动态遮蔽 (mask_mod1, mask_mod2)
    🚀 已修复 1：维度对齐与序列平均池化逻辑。
    🚀 已修复 2：移除了多余的 forward 推理，彻底解决了钩子重复触发导致的样本错位 Bug。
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
        print(f"✅ 成功加载 Ottawa 模型进行 MoE 分析: {model_path}")

    def extract_moe_stats(self, dataloader, mask_mode='none'):
        """
        拦截 MoE 的输出概率，计算熵并判断正误。
        mask_mode: 'none' (双模态), 'mask_mod2' (遮蔽辅助模态), 'mask_mod1' (遮蔽主模态)
        """
        all_gate_probs = []
        all_entropies = []
        all_status = [] 
        
        def hook_fn(module, input, output):
            probs = output[1].detach().cpu()
            
            # 利用 input[0] 还原 Batch 维度以进行正确池化
            if len(probs.shape) == 2:
                B = input[0].shape[0]
                probs = probs.view(B, -1, probs.shape[-1])
                
            # 在序列维度 (dim=1) 上平均，得到 (B, E)
            if len(probs.shape) == 3: 
                probs = probs.mean(dim=1)
                
            all_gate_probs.append(probs.numpy())
            
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            all_entropies.extend(entropy.numpy())
            
        hook_handle = self.model.moe.register_forward_hook(hook_fn)
        
        with torch.no_grad():
            # 🚀 边界隔离：外层保留声学等真实物理名称
            for vibration, acoustic, labels in dataloader:
                # 🚀 遮蔽策略重构：转为操作抽象模态
                if mask_mode == 'mask_mod2':
                    acoustic = torch.zeros_like(acoustic) # 屏蔽模态2 (声学)
                elif mask_mode == 'mask_mod1':
                    vibration = torch.zeros_like(vibration) # 屏蔽模态1 (振动)
                    
                vibration = vibration.to(self.device)
                acoustic = acoustic.to(self.device)
                labels = labels.to(self.device)
                
                # 🚀 致命 Bug 修复：仅运行一次推理，同时捕获结果，避免 Hook 记录翻倍数据导致错位
                logits, _ = self.model(vibration, acoustic)
                
                preds = torch.argmax(logits, dim=1)
                correct_mask = (preds == labels).cpu().numpy()
                for is_correct in correct_mask:
                    all_status.append("Correct" if is_correct else "Error")
                    
        hook_handle.remove()
        
        gate_probs_mat = np.concatenate(all_gate_probs, axis=0) 
        return gate_probs_mat, np.array(all_entropies), np.array(all_status)

    def plot_expert_distribution(self, probs_dict, save_dir="code/results/ottawa"):
        """绘制 Ottawa 专家激活分布的堆叠柱状图"""
        os.makedirs(save_dir, exist_ok=True)
        plt.figure(figsize=(8, 6))
        
        modes = list(probs_dict.keys())
        avg_probs = {mode: np.mean(probs_dict[mode], axis=0) for mode in modes}
        
        num_experts = len(avg_probs[modes[0]])
        colors = ['#FF6B6B', '#4ECDC4', '#556270', '#C7F464'] 
        
        bottoms = np.zeros(len(modes))
        for exp_idx in range(num_experts):
            values = [avg_probs[mode][exp_idx] * 100 for mode in modes] 
            plt.bar(modes, values, bottom=bottoms, color=colors[exp_idx % len(colors)], 
                    label=f'Expert {exp_idx+1}', edgecolor='white', width=0.5)
            bottoms += np.array(values)
            
        plt.ylabel('Percentage (%)', fontsize=12)
        plt.title('Ottawa Dataset - Expert Distribution', fontsize=14)
        plt.legend(bbox_to_anchor=(0.5, 1.15), loc='upper center', ncol=num_experts, frameon=False)
        plt.ylim(0, 100)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, "expert_distribution.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"📸 专家分布堆叠图已保存至: {save_path}")

    def plot_gating_entropy(self, entropy_dict, status_dict, save_dir="code/results/ottawa"):
        """绘制 Ottawa 门控熵的小提琴图"""
        os.makedirs(save_dir, exist_ok=True)
        
        data = []
        for mode in entropy_dict.keys():
            for ent, stat in zip(entropy_dict[mode], status_dict[mode]):
                data.append({"Signal Input": mode, "Gating Entropy": ent, "Status": stat})
        df = pd.DataFrame(data)
        
        plt.figure(figsize=(9, 6))
        sns.violinplot(x='Signal Input', y='Gating Entropy', hue='Status', data=df,
                       split=False, inner="quart", palette={"Correct": "#FF9999", "Error": "#99CCCC"},
                       linewidth=1.2)
                       
        plt.ylabel('Gating Entropy', fontsize=12)
        plt.xlabel('Input Modality', fontsize=12)
        plt.title('Ottawa Dataset - Gate Entropy (Correct vs Error)', fontsize=14)
        plt.legend(title=None, loc='upper right')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        save_path = os.path.join(save_dir, "gating_entropy.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"📸 门控熵小提琴图已保存至: {save_path}")

if __name__ == "__main__":
    data_dir = "data/raw/ottawa"
    # 新代码（接收3个返回值，提取最后一个用于盲测）
    _, _, test_loader = get_dataloaders_ottawa(root_dir=data_dir)
    
    # Ottawa 的训练脚本里确实把文件存为了 best_ottawa_model.pth，所以这里路径是对的
    model_weight_path = 'checkpoints/best_ottawa_model.pth'
    
    analyzer = OttawaMoEAnalyzer(model_weight_path)
    
    probs_dict = {}
    entropy_dict = {}
    status_dict = {}
    
    # 🚀 动态渲染名称：利用配置读取正确的物理标签
    mod1_name = analyzer.config.MODALITY_1_NAME
    mod2_name = analyzer.config.MODALITY_2_NAME
    
    # 映射抽象的遮蔽模式
    test_modes = {
        f'{mod1_name} Only': 'mask_mod2',
        f'{mod2_name} Only': 'mask_mod1',
        f'{mod1_name} & {mod2_name} Fused': 'none'
    }
    
    print("\n" + "="*50)
    for display_name, mode in test_modes.items():
        print(f"🔍 正在提取 [{display_name}] 模式下的 MoE 统计信息...")
        p, e, s = analyzer.extract_moe_stats(test_loader, mask_mode=mode)
        probs_dict[display_name] = p
        entropy_dict[display_name] = e
        status_dict[display_name] = s
        
    print("="*50)
    
    analyzer.plot_expert_distribution(probs_dict)
    analyzer.plot_gating_entropy(entropy_dict, status_dict)