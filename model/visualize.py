import os
import logging
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from matplotlib import font_manager

# 关闭 Matplotlib 字体查找刷屏日志
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# 自动检测字体，避免 Times New Roman 不存在时反复报警
available_fonts = {f.name for f in font_manager.fontManager.ttflist}

if "Times New Roman" in available_fonts:
    plt.rcParams["font.family"] = "Times New Roman"
else:
    plt.rcParams["font.family"] = "DejaVu Serif"

plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 12
plt.rcParams["figure.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

COLORS = ['#E63946', '#F4A261', '#E9C46A', '#2A9D8F', '#264653',
          '#8AB17D', '#B5838D', '#6D6875', '#457B9D']
FAULT_LABELS = ['Healthy', 'Inner_0.2', 'Inner_0.6', 'Outer_0.2', 'Outer_0.4',
                'Outer_0.6', 'Ball_0.2', 'Ball_0.4', 'Ball_0.6']

class Visualizer:
    def __init__(self, save_dir="results/figures"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def plot_tsne(self, model, dataloader, device, filename="tsne_features.pdf", active_modalities="both"):
        model.eval()
        all_features = []
        all_labels = []

        print("🔄 正在提取特征用于 t-SNE 计算...")

        seq_layer = getattr(getattr(model, "classifier", None), "classifier", None)
        
        if seq_layer is None or len(seq_layer) < 2:
            raise RuntimeError("未找到 model.classifier.classifier，无法注册 hook")

        features_hook = []

        def hook_fn(module, input, output):
            if output is not None and isinstance(output, torch.Tensor):
                features_hook.append(output.detach().cpu().numpy())

        handle = seq_layer[1].register_forward_hook(hook_fn)

        try:
            with torch.no_grad():
                for batch in dataloader:
                    if len(batch) != 3:
                        raise ValueError("每个 batch 必须返回 (modality_1, modality_2, labels)")
                    modality_1, modality_2, labels = batch

                    if active_modalities == "modality_1_only":
                        modality_2 = None
                    elif active_modalities == "modality_2_only":
                        modality_1 = None

                    if modality_1 is not None:
                        modality_1 = modality_1.to(device)
                    if modality_2 is not None:
                        modality_2 = modality_2.to(device)

                    _ = model(modality_1, modality_2)
                    all_labels.extend(labels.cpu().numpy())
        finally:
            handle.remove()

        if len(features_hook) == 0:
            print("⚠️ 未捕获到任何特征，t-SNE 绘制失败")
            return

        all_features = np.concatenate(features_hook, axis=0)
        all_labels = np.array(all_labels)

        print("🧠 执行 t-SNE 流形降维...")
        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
        tsne_results = tsne.fit_transform(all_features)

        plt.figure(figsize=(10, 8))
        for i, label in enumerate(FAULT_LABELS):
            indices = np.where(all_labels == i)[0]
            if len(indices) > 0:
                plt.scatter(tsne_results[indices, 0], tsne_results[indices, 1],
                            c=COLORS[i], label=label, alpha=0.7, s=40, edgecolors='w', linewidth=0.5)
        plt.title('t-SNE Visualization of Fused Modality Features', fontweight='bold')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"✅ t-SNE 图表已保存至: {save_path}")

    def plot_moe_routing(self, gate_probs_path, labels, filename="moe_routing.pdf"):
        if not os.path.exists(gate_probs_path):
            print(f"❌ 找不到门控权重文件: {gate_probs_path}")
            return
        gate_probs = np.load(gate_probs_path)
        if len(gate_probs) != len(labels):
            print(f"⚠️ gate_probs 与 labels 长度不匹配 ({len(gate_probs)} vs {len(labels)})，绘图可能出错")
            min_len = min(len(gate_probs), len(labels))
            gate_probs = gate_probs[:min_len]
            labels = labels[:min_len]

        num_experts = gate_probs.shape[1]
        mean_routing = np.zeros((len(FAULT_LABELS), num_experts))
        for i in range(len(FAULT_LABELS)):
            indices = np.where(labels == i)[0]
            if len(indices) > 0:
                mean_routing[i] = np.mean(gate_probs[indices], axis=0)

        fig, ax = plt.subplots(figsize=(12, 6))
        bar_width = 0.8 / len(FAULT_LABELS)
        x = np.arange(num_experts)

        for i in range(len(FAULT_LABELS)):
            if np.sum(mean_routing[i]) > 0:
                ax.bar(x + i*bar_width, mean_routing[i], bar_width,
                       label=FAULT_LABELS[i], color=COLORS[i], alpha=0.8)
        ax.set_xlabel('Expert Network ID', fontweight='bold')
        ax.set_ylabel('Average Routing Probability', fontweight='bold')
        ax.set_title('Dynamic Routing Distribution across Fault Types (MoE)', fontweight='bold')
        ax.set_xticks(x + (len(FAULT_LABELS)*bar_width)/2)
        ax.set_xticklabels([f'Expert {j+1}' for j in range(num_experts)])
        ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"✅ MoE 路由分布图已保存至: {save_path}")

    def plot_ablation_bars(self, csv_path, filename="ablation_study.pdf"):
        if not os.path.exists(csv_path):
            print(f"❌ 找不到消融结果文件: {csv_path}")
            return
        df = pd.read_csv(csv_path)
        if 'Accuracy (%)' not in df.columns or 'Ablation Group' not in df.columns:
            print(f"⚠️ CSV 缺少必要列，绘制失败: {csv_path}")
            return

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Accuracy (%)', y='Ablation Group', data=df,
                    palette="crest", edgecolor='black')
        for index, value in enumerate(df['Accuracy (%)']):
            plt.text(value + 0.5, index, f"{value:.2f}%", color='black', va='center')
        plt.xlim(min(df['Accuracy (%)']) - 10, 100)
        plt.title('Ablation Study of Proposed Architecture', fontweight='bold')
        plt.xlabel('Accuracy (%)', fontweight='bold')
        plt.ylabel('Model Configurations', fontweight='bold')
        plt.grid(axis='x', linestyle='--', alpha=0.5)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"✅ 消融实验对比图已保存至: {save_path}")

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
    
    from code.utils.config import Config
    from code.utils.dataloader import get_dataloaders
    from code.model.core_model import DualModalFaultDiagnosis
    
    print("=" * 60)
    print("🎨 启动特征可视化 (Feature Visualization)")
    print("=" * 60)
    
    config = Config()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    
    data_dir = getattr(config, "DATA_DIR", "data/raw/paderborn")
    try:
        _, _, test_loader = get_dataloaders(config=config, root_dir=data_dir)
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        sys.exit(1)
        
    model = DualModalFaultDiagnosis(config=config).to(device)
    model_path = os.path.join(getattr(config, "CHECKPOINT_DIR", "checkpoints"), "best_pu_paper_protocol.pth")
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict)
        print(f"✅ 成功加载模型权重: {model_path}")
    else:
        print(f"⚠️ 找不到模型权重文件: {model_path}，将使用未训练的初始化权重！")
        
    visualizer = Visualizer(save_dir=getattr(config, "RESULTS_DIR", "code/results/figures"))
    
    visualizer.plot_tsne(
        model=model, 
        dataloader=test_loader, 
        device=device, 
        filename="tsne_features.pdf", 
        active_modalities=getattr(config, "ACTIVE_MODALITIES", "both")
    )