# 文件路径：code/model/evaluate_bjtu.py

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
from code.utils.config_bjtu import BJTUConfig
from code.utils.dataloader_bjtu import get_dataloaders_bjtu


class BJTUEvaluator:
    """
    BJTU-RAO 电机子任务评估器。

    设计目标：
    1. 对齐 PU evaluate.py 的评估输出；
    2. 支持 checkpoint 字典或裸 state_dict；
    3. 支持 both / modality_1_only / modality_2_only；
    4. 保存 evaluation_metrics.csv；
    5. 保存 predictions.csv；
    6. 保存 classification_report.txt；
    7. 保存 confusion_matrix.png；
    8. 可选保存 MoE gate_probs，供后续可视化使用。
    """

    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(
        self,
        model_path: str,
        config: Optional[BJTUConfig] = None,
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

        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)

        self._load_model(model_path=model_path, strict_load=strict_load)

    def _load_model(self, model_path: str, strict_load: bool = False) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 模型权重文件不存在: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            epoch = checkpoint.get("epoch", None)
            val_loss = checkpoint.get("val_loss", None)
            val_acc = checkpoint.get("val_acc", None)

            print(f"📦 检测到 checkpoint 字典: {model_path}")
            if epoch is not None:
                print(f"   checkpoint epoch: {epoch}")
            if val_loss is not None:
                print(f"   checkpoint val_loss: {val_loss:.6f}")
            if val_acc is not None:
                print(f"   checkpoint val_acc: {val_acc:.2f}%")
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

    def _prepare_batch(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
        labels: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        labels = labels.to(self.device, non_blocking=True)

        if self.active_modalities == "both":
            modality_1 = (
                modality_1.to(self.device, non_blocking=True)
                if modality_1 is not None
                else None
            )
            modality_2 = (
                modality_2.to(self.device, non_blocking=True)
                if modality_2 is not None
                else None
            )

        elif self.active_modalities == "modality_1_only":
            modality_1 = (
                modality_1.to(self.device, non_blocking=True)
                if modality_1 is not None
                else None
            )
            modality_2 = None

        elif self.active_modalities == "modality_2_only":
            modality_1 = None
            modality_2 = (
                modality_2.to(self.device, non_blocking=True)
                if modality_2 is not None
                else None
            )

        else:
            raise ValueError(f"未知 active_modalities={self.active_modalities}")

        return modality_1, modality_2, labels

    def _forward_model(
        self,
        modality_1: Optional[torch.Tensor],
        modality_2: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        outputs = self.model(modality_1, modality_2)

        if isinstance(outputs, tuple):
            logits = outputs[0]
            gate_probs = outputs[1] if len(outputs) > 1 else None
        else:
            logits = outputs
            gate_probs = None

        return logits, gate_probs

    def evaluate(
        self,
        test_loader,
        save_gate_probs: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        all_preds = []
        all_labels = []
        all_gate_probs = []

        self.model.eval()

        print("🚀 开始在 BJTU 测试集上进行评估...")

        with torch.no_grad():
            for batch in test_loader:
                if len(batch) != 3:
                    raise ValueError(
                        "test_loader 每个 batch 必须返回 "
                        "(modality_1, modality_2, labels)"
                    )

                modality_1, modality_2, labels = batch
                modality_1, modality_2, labels = self._prepare_batch(
                    modality_1,
                    modality_2,
                    labels,
                )

                logits, gate_probs = self._forward_model(modality_1, modality_2)
                preds = torch.argmax(logits, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                if save_gate_probs and gate_probs is not None:
                    all_gate_probs.append(gate_probs.detach().cpu().numpy())

        y_true = np.array(all_labels, dtype=np.int64)
        y_pred = np.array(all_preds, dtype=np.int64)

        if y_true.size == 0:
            raise RuntimeError("测试集为空，无法评估。")

        gate_probs_np = None
        if save_gate_probs and len(all_gate_probs) > 0:
            gate_probs_np = np.concatenate(all_gate_probs, axis=0)

            if gate_probs_np.shape[0] != y_true.shape[0]:
                print(
                    "⚠️ gate_probs 数量与样本数量不一致，"
                    f"gate_probs={gate_probs_np.shape[0]}, labels={y_true.shape[0]}，"
                    "将不保存 gate_probs。"
                )
                gate_probs_np = None

        return y_true, y_pred, gate_probs_np

    def _get_class_names(self):
        class_map = getattr(self.config, "DATASET_CLASS_MAP", None)

        if not isinstance(class_map, dict) or not class_map:
            num_classes = int(getattr(self.config, "NUM_CLASSES", 0))
            return [f"Class_{i}" for i in range(num_classes)]

        sorted_items = sorted(class_map.items(), key=lambda item: item[1])
        return [code for code, _ in sorted_items]

    def generate_metrics_and_plots(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        gate_probs: Optional[np.ndarray] = None,
        save_dir: str = "code/results/bjtu",
    ) -> Dict[str, float]:
        os.makedirs(save_dir, exist_ok=True)

        num_classes = int(getattr(self.config, "NUM_CLASSES", len(np.unique(y_true))))
        labels = list(range(num_classes))

        class_names = self._get_class_names()
        if len(class_names) != num_classes:
            class_names = [f"Class_{i}" for i in range(num_classes)]

        # ============================================================
        # Metrics
        # ============================================================
        acc = accuracy_score(y_true, y_pred) * 100.0

        precision_w = precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        ) * 100.0

        recall_w = recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        ) * 100.0

        f1_w = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        ) * 100.0

        precision_m = precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100.0

        recall_m = recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100.0

        f1_m = f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ) * 100.0

        metrics = {
            "accuracy": acc,
            "precision_weighted": precision_w,
            "recall_weighted": recall_w,
            "f1_weighted": f1_w,
            "precision_macro": precision_m,
            "recall_macro": recall_m,
            "f1_macro": f1_m,
        }

        # ============================================================
        # Save metrics CSV
        # ============================================================
        metrics_path = os.path.join(save_dir, "evaluation_metrics.csv")
        with open(metrics_path, "w", encoding="utf-8") as f:
            f.write("metric,value\n")
            for key, value in metrics.items():
                f.write(f"{key},{value:.6f}\n")

        print(f"📄 指标结果已保存: {metrics_path}")

        # ============================================================
        # Save predictions CSV
        # ============================================================
        predictions_path = os.path.join(save_dir, "predictions.csv")
        with open(predictions_path, "w", encoding="utf-8") as f:
            f.write("index,true_label,pred_label,true_name,pred_name,correct\n")

            for idx, (t, p) in enumerate(zip(y_true, y_pred)):
                t = int(t)
                p = int(p)

                true_name = (
                    class_names[t]
                    if 0 <= t < len(class_names)
                    else f"Unknown_{t}"
                )
                pred_name = (
                    class_names[p]
                    if 0 <= p < len(class_names)
                    else f"Unknown_{p}"
                )
                correct = int(t == p)

                f.write(
                    f"{idx},{t},{p},{true_name},{pred_name},{correct}\n"
                )

        print(f"📄 预测明细已保存: {predictions_path}")

        # ============================================================
        # Save classification report
        # ============================================================
        report = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )

        report_path = os.path.join(save_dir, "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        print(f"📄 分类报告已保存: {report_path}")

        # ============================================================
        # Save confusion matrix
        # ============================================================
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

        experiment_mode = getattr(self.config, "EXPERIMENT_MODE", "single_condition")
        plt.title(f"BJTU Confusion Matrix ({experiment_mode}, {num_classes}-Class)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        cm_path = os.path.join(save_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300)
        plt.close()

        print(f"📸 混淆矩阵已保存: {cm_path}")

        # ============================================================
        # Save gate probabilities for MoE visualization
        # ============================================================
        if gate_probs is not None:
            gate_probs_path = os.path.join(save_dir, "moe_gate_probs.npy")
            np.save(gate_probs_path, gate_probs)
            print(f"📦 MoE gate_probs 已保存: {gate_probs_path}")

            labels_path = os.path.join(save_dir, "labels.npy")
            np.save(labels_path, y_true)
            print(f"📦 标签数组已保存: {labels_path}")

        # ============================================================
        # Print summary
        # ============================================================
        print("\n" + "=" * 80)
        print("📈 BJTU 测试集评估结果")
        print("=" * 80)
        print(report)
        print("-" * 80)
        print(f"Accuracy:          {acc:.2f}%")
        print(f"Macro F1:          {f1_m:.2f}%")
        print(f"Weighted F1:       {f1_w:.2f}%")
        print("=" * 80 + "\n")

        return metrics


def main() -> None:
    try:
        config = BJTUConfig()

        data_dir = getattr(config, "DATA_DIR_BJTU", "data/raw/bjtu")
        checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
        results_dir = getattr(config, "RESULTS_DIR_BJTU", "code/results/bjtu")

        model_weight_path = os.path.join(checkpoint_dir, "best_bjtu_motor.pth")

        os.makedirs(results_dir, exist_ok=True)

        print("=" * 90)
        print("🔍 BJTU-RAO 电机子任务评估")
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

        evaluator = BJTUEvaluator(
            model_path=model_weight_path,
            config=config,
            strict_load=False,
        )

        y_true, y_pred, gate_probs = evaluator.evaluate(
            test_loader=test_loader,
            save_gate_probs=True,
        )

        evaluator.generate_metrics_and_plots(
            y_true=y_true,
            y_pred=y_pred,
            gate_probs=gate_probs,
            save_dir=results_dir,
        )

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