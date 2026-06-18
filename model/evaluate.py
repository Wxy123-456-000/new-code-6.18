import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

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

from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader import get_dataloaders
from code.utils.config import Config


class Evaluator:
    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, model_path: str, config: Optional[Config] = None):
        self.config = config if config else Config()
        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(f"ACTIVE_MODALITIES 必须是 {sorted(self.VALID_MODALITIES)}，收到 {self.active_modalities}")

        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 模型权重文件不存在: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print("⚠️ missing keys:", missing_keys)
        if unexpected_keys:
            print("⚠️ unexpected keys:", unexpected_keys)
        self.model.eval()
        print(f"✅ 模型加载成功: {model_path}")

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

    def evaluate(self, test_loader) -> Tuple[np.ndarray, np.ndarray]:
        all_preds = []
        all_labels = []

        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                if len(batch) != 3:
                    raise ValueError("test_loader 每个 batch 必须返回 (modality_1, modality_2, labels)")
                modality_1, modality_2, labels = batch
                modality_1, modality_2, labels = self._prepare_batch(modality_1, modality_2, labels)

                outputs = self.model(modality_1, modality_2)
                logits = outputs[0] if isinstance(outputs, tuple) else outputs
                preds = torch.argmax(logits, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        y_true = np.array(all_labels, dtype=np.int64)
        y_pred = np.array(all_preds, dtype=np.int64)
        if y_true.size == 0:
            raise RuntimeError("测试集为空，无法评估")
        return y_true, y_pred

    def _get_class_names(self):
        class_map = getattr(self.config, "DATASET_CLASS_MAP", None)
        if not isinstance(class_map, dict) or not class_map:
            num_classes = int(getattr(self.config, "NUM_CLASSES", 0))
            return [f"Class_{i}" for i in range(num_classes)]
        sorted_items = sorted(class_map.items(), key=lambda item: item[1])
        return [code for code, _ in sorted_items]

    def generate_metrics_and_plots(self, y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "code/results") -> Dict[str, float]:
        os.makedirs(save_dir, exist_ok=True)
        num_classes = int(getattr(self.config, "NUM_CLASSES", len(np.unique(y_true))))
        labels = list(range(num_classes))
        class_names = self._get_class_names()
        if len(class_names) != num_classes:
            class_names = [f"Class_{i}" for i in range(num_classes)]

        # Metrics
        acc = accuracy_score(y_true, y_pred) * 100.0
        precision_w = precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0) * 100.0
        recall_w = recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0) * 100.0
        f1_w = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0) * 100.0
        precision_m = precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0) * 100.0
        recall_m = recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0) * 100.0
        f1_m = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0) * 100.0

        metrics = {
            "accuracy": acc,
            "precision_weighted": precision_w,
            "recall_weighted": recall_w,
            "f1_weighted": f1_w,
            "precision_macro": precision_m,
            "recall_macro": recall_m,
            "f1_macro": f1_m,
        }

        # Save metrics CSV
        metrics_path = os.path.join(save_dir, "evaluation_metrics.csv")
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("metric,value\n")
            for key, value in metrics.items():
                f.write(f"{key},{value:.6f}\n")
        print(f"📄 指标结果已保存: {metrics_path}")

        # Save predictions
        predictions_path = os.path.join(save_dir, "predictions.csv")
        with open(predictions_path, "w", encoding="utf-8") as f:
            f.write("index,true_label,pred_label,true_name,pred_name,correct\n")
            for idx, (t, p) in enumerate(zip(y_true, y_pred)):
                t, p = int(t), int(p)
                true_name = class_names[t] if 0 <= t < len(class_names) else f"Unknown_{t}"
                pred_name = class_names[p] if 0 <= p < len(class_names) else f"Unknown_{p}"
                correct = int(t == p)
                f.write(f"{idx},{t},{p},{true_name},{pred_name},{correct}\n")
        print(f"📄 预测明细已保存: {predictions_path}")

        # Classification report
        report_path = os.path.join(save_dir, "classification_report.txt")
        report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=4, zero_division=0)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"📄 分类报告已保存: {report_path}")

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="OrRd", xticklabels=class_names, yticklabels=class_names, cbar=True)
        plt.title(f"Confusion Matrix ({num_classes}-Class)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        cm_path = os.path.join(save_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300)
        plt.close()
        print(f"📸 混淆矩阵已保存: {cm_path}")

        return metrics


def main():
    try:
        config = Config()
        data_dir = getattr(config, "DATA_DIR", "data/raw/paderborn")
        checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
        model_weight_path = os.path.join(checkpoint_dir, "best_pu_paper_protocol.pth")
        save_dir = getattr(config, "RESULTS_DIR", "code/results")
        os.makedirs(save_dir, exist_ok=True)

        _, _, test_loader = get_dataloaders(config=config, root_dir=data_dir)
        evaluator = Evaluator(model_weight_path, config=config)
        y_true, y_pred = evaluator.evaluate(test_loader)
        evaluator.generate_metrics_and_plots(y_true, y_pred, save_dir=save_dir)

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