# 文件路径：code/model/visualize_bjtu.py

import os
import sys
import logging
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from matplotlib import font_manager


# ============================================================
# Matplotlib 字体与日志设置
# ============================================================
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

available_fonts = {f.name for f in font_manager.fontManager.ttflist}

if "Times New Roman" in available_fonts:
    plt.rcParams["font.family"] = "Times New Roman"
else:
    plt.rcParams["font.family"] = "DejaVu Serif"

plt.rcParams["axes.labelsize"] = 14
plt.rcParams["axes.titlesize"] = 16
plt.rcParams["xtick.labelsize"] = 12
plt.rcParams["ytick.labelsize"] = 12
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["figure.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_dirs = [
        current_dir,
        os.path.abspath(os.path.join(current_dir, "..")),
        os.path.abspath(os.path.join(current_dir, "../..")),
        os.getcwd(),
    ]

    for path in candidate_dirs:
        if os.path.isdir(os.path.join(path, "code")):
            if path not in sys.path:
                sys.path.insert(0, path)
            return

    fallback = os.path.abspath(os.path.join(current_dir, "../../"))
    if fallback not in sys.path:
        sys.path.insert(0, fallback)


_add_project_root_to_sys_path()

from code.utils.config_bjtu import BJTUConfig
from code.utils.dataloader_bjtu import get_dataloaders_bjtu
from code.model.core_model import DualModalFaultDiagnosis


# ============================================================
# 全局工具函数
# ============================================================
def _get_class_names(config: BJTUConfig) -> List[str]:
    class_map = getattr(config, "DATASET_CLASS_MAP", None)

    if not isinstance(class_map, dict) or not class_map:
        num_classes = int(getattr(config, "NUM_CLASSES", 0))
        return [f"Class_{i}" for i in range(num_classes)]

    sorted_items = sorted(class_map.items(), key=lambda item: item[1])
    return [code for code, _ in sorted_items]


def _make_colors(num_classes: int) -> List:
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(num_classes)]


def _safe_tsne(
    features: np.ndarray,
    n_components: int = 2,
    perplexity: int = 30,
    random_state: int = 42,
    max_iter: int = 1000,
) -> np.ndarray:
    """
    兼容不同 sklearn 版本：
    - 新版本使用 max_iter；
    - 旧版本使用 n_iter。
    """
    n_samples = features.shape[0]
    if n_samples <= 2:
        raise RuntimeError(f"t-SNE 至少需要 3 个样本，当前只有 {n_samples} 个样本。")

    safe_perplexity = min(perplexity, max(1, (n_samples - 1) // 3))

    try:
        tsne = TSNE(
            n_components=n_components,
            perplexity=safe_perplexity,
            max_iter=max_iter,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
        )
    except TypeError:
        tsne = TSNE(
            n_components=n_components,
            perplexity=safe_perplexity,
            n_iter=max_iter,
            random_state=random_state,
            init="pca",
        )

    return tsne.fit_transform(features)


def plot_confusion_matrix_bjtu(
    y_true,
    y_pred,
    save_dir: str = "code/results/bjtu",
    filename: str = "confusion_matrix.png",
) -> None:
    """
    绘制并保存 BJTU 电机子任务混淆矩阵。

    这个函数保留独立接口，方便 evaluate_bjtu.py 直接调用。
    """
    os.makedirs(save_dir, exist_ok=True)

    config = BJTUConfig()
    class_names = _get_class_names(config)
    labels = list(range(int(getattr(config, "NUM_CLASSES", len(class_names)))))

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )

    experiment_mode = getattr(config, "EXPERIMENT_MODE", "single_condition")
    plt.title(f"BJTU Confusion Matrix ({experiment_mode}, {len(class_names)}-Class)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 BJTU 混淆矩阵已保存: {save_path}")


# ============================================================
# BJTU 可视化器
# ============================================================
class BJTUVisualizer:
    """
    BJTU-RAO 电机子任务可视化器。

    功能：
    1. t-SNE 融合特征可视化；
    2. MoE 专家路由概率可视化；
    3. 消融实验柱状图；
    4. 混淆矩阵绘制。

    与 PU visualize.py 对齐，同时避免硬编码 model.classifier.mlp[2]。
    """

    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[BJTUConfig] = None,
        save_dir: Optional[str] = None,
        strict_load: bool = False,
    ):
        self.config = config if config is not None else BJTUConfig()

        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"ACTIVE_MODALITIES 必须是 {sorted(self.VALID_MODALITIES)}，"
                f"但收到: {self.active_modalities}"
            )

        device_name = getattr(self.config, "DEVICE", "cuda")
        self.device = torch.device(device_name if torch.cuda.is_available() else "cpu")

        self.save_dir = save_dir or getattr(
            self.config,
            "RESULTS_DIR_BJTU",
            "code/results/bjtu",
        )
        os.makedirs(self.save_dir, exist_ok=True)

        self.class_names = _get_class_names(self.config)
        self.num_classes = len(self.class_names)
        self.colors = _make_colors(self.num_classes)

        self.model = None
        if model_path is not None:
            self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
            self._load_model(model_path, strict_load=strict_load)

    # ------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------
    def _load_model(self, model_path: str, strict_load: bool = False) -> None:
        if self.model is None:
            raise RuntimeError("self.model 尚未初始化。")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型权重文件: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            print(f"📦 检测到 checkpoint 字典: {model_path}")
            if "epoch" in checkpoint:
                print(f"   checkpoint epoch: {checkpoint['epoch']}")
            if "val_loss" in checkpoint:
                print(f"   checkpoint val_loss: {checkpoint['val_loss']:.6f}")
            if "val_acc" in checkpoint:
                print(f"   checkpoint val_acc: {checkpoint['val_acc']:.2f}%")
        else:
            state_dict = checkpoint
            print(f"📦 检测到裸 state_dict: {model_path}")

        missing_keys, unexpected_keys = self.model.load_state_dict(
            state_dict,
            strict=strict_load,
        )

        if missing_keys:
            print("⚠️ missing keys:")
            for key in missing_keys:
                print(f"   - {key}")

        if unexpected_keys:
            print("⚠️ unexpected keys:")
            for key in unexpected_keys:
                print(f"   - {key}")

        self.model.eval()
        print(f"✅ BJTU 模型加载成功: {model_path}")

    # ------------------------------------------------------------
    # Batch preparation
    # ------------------------------------------------------------
    def _prepare_batch(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
        labels: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        labels = labels.to(self.device, non_blocking=True)

        if self.active_modalities == "both":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None

        elif self.active_modalities == "modality_1_only":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = None

        elif self.active_modalities == "modality_2_only":
            modality_1 = None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None

        else:
            raise ValueError(f"未知 active_modalities={self.active_modalities}")

        return modality_1, modality_2, labels

    def _forward_model(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.model is None:
            raise RuntimeError("模型尚未初始化，无法 forward。")

        outputs = self.model(modality_1, modality_2)

        if isinstance(outputs, tuple):
            logits = outputs[0]
            gate_probs = outputs[1] if len(outputs) > 1 else None
        else:
            logits = outputs
            gate_probs = None

        return logits, gate_probs

    # ------------------------------------------------------------
    # Feature hook
    # ------------------------------------------------------------
    def _find_feature_layer(self) -> nn.Module:
        """
        自动寻找用于 t-SNE 的特征层。

        优先级：
        1. model.classifier.classifier[1] —— 对齐 PU visualize.py；
        2. model.classifier.mlp 的倒数第二层；
        3. classifier 内倒数第二个 Linear；
        4. classifier 内最后一个 Linear；
        5. 抛出错误。
        """
        if self.model is None:
            raise RuntimeError("模型尚未初始化，无法寻找特征层。")

        classifier = getattr(self.model, "classifier", None)
        if classifier is None:
            raise RuntimeError("未找到 self.model.classifier，无法注册特征 hook。")

        seq_layer = getattr(classifier, "classifier", None)
        if isinstance(seq_layer, nn.Sequential) and len(seq_layer) >= 2:
            print("✅ t-SNE hook 层: model.classifier.classifier[1]")
            return seq_layer[1]

        mlp_layer = getattr(classifier, "mlp", None)
        if isinstance(mlp_layer, nn.Sequential) and len(mlp_layer) >= 2:
            hook_index = max(0, len(mlp_layer) - 2)
            print(f"✅ t-SNE hook 层: model.classifier.mlp[{hook_index}]")
            return mlp_layer[hook_index]

        linear_layers = []
        for name, module in classifier.named_modules():
            if isinstance(module, nn.Linear):
                linear_layers.append((name, module))

        if len(linear_layers) >= 2:
            name, module = linear_layers[-2]
            print(f"✅ t-SNE hook 层: model.classifier.{name}，Linear 倒数第二层")
            return module

        if len(linear_layers) == 1:
            name, module = linear_layers[-1]
            print(f"⚠️ 仅找到一个 Linear，使用: model.classifier.{name}")
            return module

        raise RuntimeError(
            "未能自动定位 t-SNE 特征层。请检查 core_model.py 中 classifier 的结构。"
        )

    def extract_features(
        self,
        dataloader,
        max_samples: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从模型中提取融合特征，用于 t-SNE。
        """
        if self.model is None:
            raise RuntimeError("请先提供 model_path 初始化模型。")

        self.model.eval()

        feature_layer = self._find_feature_layer()
        features_hook = []
        labels_list = []

        def hook_fn(module, inputs, output):
            if output is None:
                return

            if not torch.is_tensor(output):
                return

            feat = output.detach()

            if feat.dim() > 2:
                feat = feat.reshape(feat.size(0), -1)

            features_hook.append(feat.cpu().numpy())

        handle = feature_layer.register_forward_hook(hook_fn)

        print("🔍 正在 BJTU 测试集上提取融合特征...")

        seen = 0

        try:
            with torch.no_grad():
                for batch in dataloader:
                    if len(batch) != 3:
                        raise ValueError(
                            "dataloader 每个 batch 必须返回 "
                            "(modality_1, modality_2, labels)"
                        )

                    modality_1, modality_2, labels = batch
                    batch_size = labels.size(0)

                    modality_1, modality_2, labels_device = self._prepare_batch(
                        modality_1,
                        modality_2,
                        labels,
                    )

                    _ = self._forward_model(modality_1, modality_2)

                    labels_list.append(labels.cpu().numpy())

                    seen += batch_size
                    if max_samples is not None and seen >= max_samples:
                        break

        finally:
            handle.remove()

        if len(features_hook) == 0:
            raise RuntimeError("未捕获到任何特征，t-SNE 无法绘制。")

        features = np.concatenate(features_hook, axis=0)
        labels = np.concatenate(labels_list, axis=0)

        if max_samples is not None:
            features = features[:max_samples]
            labels = labels[:max_samples]

        if features.shape[0] != labels.shape[0]:
            min_len = min(features.shape[0], labels.shape[0])
            print(
                f"⚠️ 特征数量与标签数量不一致: "
                f"features={features.shape[0]}, labels={labels.shape[0]}，"
                f"将截断为 {min_len}。"
            )
            features = features[:min_len]
            labels = labels[:min_len]

        print(f"✅ 特征提取完成: features={features.shape}, labels={labels.shape}")

        return features, labels

    # ------------------------------------------------------------
    # Plot t-SNE
    # ------------------------------------------------------------
    def plot_tsne(
        self,
        dataloader=None,
        features: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        filename: str = "tsne_features_bjtu.pdf",
        perplexity: int = 30,
        max_iter: int = 1000,
        max_samples: Optional[int] = None,
    ) -> None:
        """
        绘制 t-SNE 图。

        用法：
        1. 传 dataloader：自动提取特征；
        2. 传 features + labels：直接绘图。
        """
        if features is None or labels is None:
            if dataloader is None:
                raise ValueError("必须提供 dataloader，或者同时提供 features 和 labels。")
            features, labels = self.extract_features(
                dataloader=dataloader,
                max_samples=max_samples,
            )

        if features.ndim != 2:
            features = features.reshape(features.shape[0], -1)

        labels = labels.astype(np.int64)

        print("🧠 执行 BJTU t-SNE 流形降维...")
        tsne_results = _safe_tsne(
            features=features,
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            max_iter=max_iter,
        )

        plt.figure(figsize=(10, 8))

        for i, class_name in enumerate(self.class_names):
            indices = np.where(labels == i)[0]
            if len(indices) == 0:
                continue

            plt.scatter(
                tsne_results[indices, 0],
                tsne_results[indices, 1],
                label=class_name,
                alpha=0.75,
                s=36,
                color=self.colors[i],
                edgecolors="w",
                linewidth=0.4,
            )

        experiment_mode = getattr(self.config, "EXPERIMENT_MODE", "single_condition")
        plt.title(
            f"t-SNE Visualization of BJTU Fused Features ({experiment_mode})",
            fontweight="bold",
        )
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.legend(
            loc="best",
            bbox_to_anchor=(1.05, 1),
            borderaxespad=0.0,
            frameon=True,
        )
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ BJTU t-SNE 图已保存: {save_path}")

    # ------------------------------------------------------------
    # Plot MoE routing
    # ------------------------------------------------------------
    def plot_moe_routing(
        self,
        gate_probs_path: str,
        labels_path: str,
        filename: str = "moe_routing_bjtu.pdf",
    ) -> None:
        """
        绘制不同类别的平均 MoE 路由概率。

        需要 evaluate_bjtu.py 先保存：
        - moe_gate_probs.npy
        - labels.npy
        """
        if not os.path.exists(gate_probs_path):
            print(f"❌ 找不到门控权重文件: {gate_probs_path}")
            return

        if not os.path.exists(labels_path):
            print(f"❌ 找不到标签文件: {labels_path}")
            return

        gate_probs = np.load(gate_probs_path)
        labels = np.load(labels_path).astype(np.int64)

        if gate_probs.ndim != 2:
            print(f"❌ gate_probs 应为二维数组 (N, num_experts)，当前 shape={gate_probs.shape}")
            return

        if gate_probs.shape[0] != labels.shape[0]:
            min_len = min(gate_probs.shape[0], labels.shape[0])
            print(
                f"⚠️ gate_probs 与 labels 长度不匹配 "
                f"({gate_probs.shape[0]} vs {labels.shape[0]})，截断为 {min_len}。"
            )
            gate_probs = gate_probs[:min_len]
            labels = labels[:min_len]

        num_experts = gate_probs.shape[1]
        mean_routing = np.zeros((self.num_classes, num_experts), dtype=np.float32)

        for class_idx in range(self.num_classes):
            indices = np.where(labels == class_idx)[0]
            if len(indices) > 0:
                mean_routing[class_idx] = np.mean(gate_probs[indices], axis=0)

        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(num_experts)
        bar_width = 0.8 / max(1, self.num_classes)

        for class_idx, class_name in enumerate(self.class_names):
            if np.sum(mean_routing[class_idx]) <= 0:
                continue

            ax.bar(
                x + class_idx * bar_width,
                mean_routing[class_idx],
                bar_width,
                label=class_name,
                alpha=0.85,
                color=self.colors[class_idx],
                edgecolor="black",
                linewidth=0.3,
            )

        ax.set_xlabel("Expert Network ID", fontweight="bold")
        ax.set_ylabel("Average Routing Probability", fontweight="bold")
        ax.set_title("BJTU Dynamic Routing Distribution across Motor States", fontweight="bold")
        ax.set_xticks(x + (self.num_classes * bar_width) / 2)
        ax.set_xticklabels([f"Expert {j + 1}" for j in range(num_experts)])
        ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1), frameon=True)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()

        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ BJTU MoE 路由分布图已保存: {save_path}")

    # ------------------------------------------------------------
    # Plot ablation bars
    # ------------------------------------------------------------
    def plot_ablation_bars(
        self,
        csv_path: str,
        filename: str = "ablation_study_bjtu.pdf",
    ) -> None:
        """
        绘制 BJTU 消融实验柱状图。

        兼容两种列名：
        1. Ablation Group + Accuracy (%)
        2. group + accuracy
        """
        if not os.path.exists(csv_path):
            print(f"❌ 找不到消融结果文件: {csv_path}")
            return

        df = pd.read_csv(csv_path)

        if "Ablation Group" in df.columns:
            group_col = "Ablation Group"
        elif "group" in df.columns:
            group_col = "group"
        else:
            print(f"⚠️ CSV 缺少分组列: {csv_path}")
            return

        if "Accuracy (%)" in df.columns:
            acc_col = "Accuracy (%)"
        elif "accuracy" in df.columns:
            acc_col = "accuracy"
        else:
            print(f"⚠️ CSV 缺少准确率列: {csv_path}")
            return

        df = df.copy()
        df[acc_col] = df[acc_col].astype(float)

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=acc_col,
            y=group_col,
            data=df,
            palette="crest",
            edgecolor="black",
        )

        for index, value in enumerate(df[acc_col]):
            plt.text(
                value + 0.5,
                index,
                f"{value:.2f}%",
                color="black",
                va="center",
            )

        x_min = max(0, float(df[acc_col].min()) - 10)
        plt.xlim(x_min, 100)
        plt.title("BJTU Ablation Study of Proposed Architecture", fontweight="bold")
        plt.xlabel("Accuracy (%)", fontweight="bold")
        plt.ylabel("Model Configurations", fontweight="bold")
        plt.grid(axis="x", linestyle="--", alpha=0.5)
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ BJTU 消融实验图已保存: {save_path}")

    # ------------------------------------------------------------
    # Plot confusion matrix from prediction CSV
    # ------------------------------------------------------------
    def plot_confusion_matrix_from_predictions(
        self,
        predictions_csv: str,
        filename: str = "confusion_matrix_from_predictions.pdf",
    ) -> None:
        """
        从 evaluate_bjtu.py 保存的 predictions.csv 重新绘制混淆矩阵。
        """
        if not os.path.exists(predictions_csv):
            print(f"❌ 找不到预测明细文件: {predictions_csv}")
            return

        df = pd.read_csv(predictions_csv)

        if "true_label" not in df.columns or "pred_label" not in df.columns:
            print(f"⚠️ predictions.csv 缺少 true_label 或 pred_label 列: {predictions_csv}")
            return

        y_true = df["true_label"].values.astype(np.int64)
        y_pred = df["pred_label"].values.astype(np.int64)

        labels = list(range(self.num_classes))
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar=True,
        )

        experiment_mode = getattr(self.config, "EXPERIMENT_MODE", "single_condition")
        plt.title(f"BJTU Confusion Matrix ({experiment_mode}, {self.num_classes}-Class)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ BJTU 混淆矩阵已保存: {save_path}")


# ============================================================
# Main
# ============================================================
def main() -> None:
    try:
        config = BJTUConfig()

        data_dir = getattr(config, "DATA_DIR_BJTU", "data/raw/bjtu")
        checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
        results_dir = getattr(config, "RESULTS_DIR_BJTU", "code/results/bjtu")
        model_weight_path = os.path.join(checkpoint_dir, "best_bjtu_motor.pth")

        os.makedirs(results_dir, exist_ok=True)

        print("=" * 90)
        print("🎨 启动 BJTU 可视化")
        print("-" * 90)
        print(f"Data dir:          {data_dir}")
        print(f"Model path:        {model_weight_path}")
        print(f"Results dir:       {results_dir}")
        print(f"Experiment mode:   {getattr(config, 'EXPERIMENT_MODE', 'single_condition')}")
        print(f"Source conditions: {getattr(config, 'SOURCE_CONDITIONS', [])}")
        print(f"Target conditions: {getattr(config, 'TARGET_CONDITIONS', [])}")
        print(f"Active modalities: {getattr(config, 'ACTIVE_MODALITIES', 'both')}")
        print("=" * 90)

        _, _, test_loader = get_dataloaders_bjtu(
            root_dir=data_dir,
            batch_size=getattr(config, "BATCH_SIZE", None),
            seed=42,
        )

        visualizer = BJTUVisualizer(
            model_path=model_weight_path,
            config=config,
            save_dir=results_dir,
            strict_load=False,
        )

        # 1. t-SNE 融合特征图
        visualizer.plot_tsne(
            dataloader=test_loader,
            filename="tsne_features_bjtu.pdf",
            perplexity=30,
            max_iter=1000,
            max_samples=getattr(config, "TSNE_MAX_SAMPLES", None),
        )

        # 2. MoE 路由图：如果 evaluate_bjtu.py 已经保存 gate_probs，则自动绘制
        gate_probs_path = os.path.join(results_dir, "moe_gate_probs.npy")
        labels_path = os.path.join(results_dir, "labels.npy")

        if os.path.exists(gate_probs_path) and os.path.exists(labels_path):
            visualizer.plot_moe_routing(
                gate_probs_path=gate_probs_path,
                labels_path=labels_path,
                filename="moe_routing_bjtu.pdf",
            )
        else:
            print(
                "ℹ️ 未检测到 moe_gate_probs.npy 或 labels.npy，"
                "跳过 MoE 路由图。可先运行 evaluate_bjtu.py。"
            )

        # 3. 如果存在 predictions.csv，则额外绘制一份 PDF 混淆矩阵
        predictions_csv = os.path.join(results_dir, "predictions.csv")
        if os.path.exists(predictions_csv):
            visualizer.plot_confusion_matrix_from_predictions(
                predictions_csv=predictions_csv,
                filename="confusion_matrix_bjtu.pdf",
            )
        else:
            print("ℹ️ 未检测到 predictions.csv，跳过从预测文件绘制混淆矩阵。")

        # 4. 如果存在消融 CSV，则自动绘制
        ablation_csv = os.path.join(results_dir, "ablation_results.csv")
        if os.path.exists(ablation_csv):
            visualizer.plot_ablation_bars(
                csv_path=ablation_csv,
                filename="ablation_study_bjtu.pdf",
            )
        else:
            print("ℹ️ 未检测到 ablation_results.csv，跳过消融图。")

        print("\n✅ BJTU 可视化流程完成。")

    except FileNotFoundError as e:
        print(f"[!] 文件错误: {e}")

    except RuntimeError as e:
        print(f"[!] 运行错误: {e}")

    except ValueError as e:
        print(f"[!] 值错误: {e}")

    except Exception as e:
        print(f"[!] 未知错误: {e}")


if __name__ == "__main__":
    main()