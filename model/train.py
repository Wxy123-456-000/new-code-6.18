# 文件路径：code/model/train.py

import os
import sys
import time
import random
from typing import Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    """稳健地把项目根目录加入 sys.path。"""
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
from code.model.loss import JointLoss
from code.utils.config import Config
from code.utils.dataloader import get_dataloaders


# ============================================================
# Utilities
# ============================================================
def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证实验尽可能可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    """确保目录存在。"""
    if path:
        os.makedirs(path, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """统计模型参数量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def unpack_model_output(model_output):
    """兼容两类 forward 输出：1. logits  2. (logits, gate_probs)"""
    if isinstance(model_output, tuple):
        logits = model_output[0]
        gate_probs = model_output[1] if len(model_output) > 1 else None
        return logits, gate_probs
    return model_output, None


def unpack_loss_output(loss_output):
    """兼容两类 loss 输出：1. total_loss  2. (total_loss, loss_ce, loss_bal)"""
    if isinstance(loss_output, tuple):
        total_loss = loss_output[0]
        loss_ce = loss_output[1] if len(loss_output) > 1 else None
        loss_bal = loss_output[2] if len(loss_output) > 2 else None
        return total_loss, loss_ce, loss_bal
    return loss_output, None, None


def compute_macro_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Dict[str, float]:
    """手写 macro precision / macro recall / macro f1 / accuracy。返回百分比。"""
    eps = 1e-12
    precisions, recalls, f1_scores = [], [], []
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    accuracy = np.mean(y_true == y_pred)
    return {
        "accuracy": float(accuracy * 100.0),
        "precision": float(np.mean(precisions) * 100.0),
        "recall": float(np.mean(recalls) * 100.0),
        "f1": float(np.mean(f1_scores) * 100.0),
    }


def get_config_dict(config: Config) -> Dict[str, Any]:
    """提取 Config 中的大写配置项，用于保存 checkpoint。"""
    config_dict = {}
    for key in dir(config):
        if not key.isupper():
            continue
        try:
            value = getattr(config, key)
            if callable(value):
                continue
            config_dict[key] = value
        except Exception:
            continue
    return config_dict


def get_fusion_type(config: Config) -> str:
    """获取当前融合策略名称。"""
    if hasattr(config, "FUSION_TYPE"):
        return str(getattr(config, "FUSION_TYPE"))
    if bool(getattr(config, "USE_GATED_FUSION", True)):
        return "gated"
    return "attention_or_average"


def print_protocol_summary(config: Config, data_dir: str) -> None:
    """打印当前实验协议摘要。"""
    print("\n" + "=" * 90)
    print("*** Current Protocol: PU File-level Fixed Split ***")
    print("=" * 90)

    print(f"Data dir:                 {data_dir}")
    print(f"Data protocol:            {getattr(config, 'DATA_PROTOCOL', 'N/A')}")
    print(f"Conditions:               {getattr(config, 'DOMAIN_CONDITIONS', 'N/A')}")
    print(f"Sample rate:              {getattr(config, 'SAMPLE_RATE', 'N/A')}")
    print(f"Sequence length:          {getattr(config, 'SEQUENCE_LENGTH', 'N/A')}")
    print(f"Window stride:            {getattr(config, 'WINDOW_STRIDE', 'N/A')}")
    print(f"File split:               train={getattr(config, 'FILE_SPLIT_TRAIN_COUNT', 'N/A')}, "
          f"val={getattr(config, 'FILE_SPLIT_VAL_COUNT', 'N/A')}, "
          f"test={getattr(config, 'FILE_SPLIT_TEST_COUNT', 'N/A')}")
    print(f"Window sampling ratio:    {getattr(config, 'WINDOW_SAMPLING_RATIO', 'N/A')}")
    print(f"Split mode:               {getattr(config, 'SPLIT_MODE', 'N/A')}")
    print(f"Normalization:            {getattr(config, 'NORMALIZATION', 'N/A')}")

    print("-" * 90)
    print("Modality config:")
    print(f"  Modality 1 name:         {getattr(config, 'MODALITY_1_NAME', 'Modality_1')}")
    print(f"  Modality 2 name:         {getattr(config, 'MODALITY_2_NAME', 'Modality_2')}")
    print(f"  Modality 1 channels:     {getattr(config, 'IN_CHANNELS_MODALITY_1', 'N/A')}")
    print(f"  Modality 2 channels:     {getattr(config, 'IN_CHANNELS_MODALITY_2', 'N/A')}")

    print("-" * 90)
    print("Model config:")
    print(f"  Active modalities:       {getattr(config, 'ACTIVE_MODALITIES', 'N/A')}")
    print(f"  Use BiMamba:             {getattr(config, 'USE_BIMAMBA', 'N/A')}")
    print(f"  Use MoE:                 {getattr(config, 'USE_MOE', 'N/A')}")
    print(f"  Hidden dim:              {getattr(config, 'HIDDEN_DIM', 'N/A')}")
    print(f"  Attention heads:         {getattr(config, 'ATTENTION_HEADS', 'N/A')}")
    print(f"  Fusion type:             {get_fusion_type(config)}")
    print(f"  MoE experts:             {getattr(config, 'MOE_NUM_EXPERTS', 'N/A')}")
    print(f"  MoE top-k:               {getattr(config, 'MOE_TOP_K', 'N/A')}")
    print(f"  Classifier pooling:      {getattr(config, 'CLASSIFIER_POOLING', 'N/A')}")

    print("-" * 90)
    print("Training config:")
    print(f"  Num classes:             {getattr(config, 'NUM_CLASSES', 'N/A')}")
    print(f"  Batch size:              {getattr(config, 'BATCH_SIZE', 'N/A')}")
    print(f"  Learning rate:           {getattr(config, 'LEARNING_RATE', 'N/A')}")
    print(f"  Weight decay:            {getattr(config, 'WEIGHT_DECAY', 'N/A')}")
    print(f"  Total epochs:            {getattr(config, 'TOTAL_EPOCHS', 'N/A')}")
    print(f"  Patience:                {getattr(config, 'PATIENCE', 'N/A')}")
    print(f"  Label smoothing:         {getattr(config, 'LABEL_SMOOTHING', 'N/A')}")
    print(f"  MoE balance alpha:       {getattr(config, 'MOE_BALANCE_ALPHA', 'N/A')}")
    print(f"  Use SupCon:              {getattr(config, 'USE_SUPCON', 'N/A')}")
    print(f"  Device:                  {getattr(config, 'DEVICE', 'N/A')}")

    print("-" * 90)
    print("Class map:")
    for code, idx in getattr(config, "DATASET_CLASS_MAP", {}).items():
        print(f"  {idx:02d} -> {code}")
    print("=" * 90 + "\n")


class BaselineTrainer:
    """
    文件级固定划分协议训练器。

    特点：
    - 使用固定样本 DataLoader（train shuffle=True, val/test shuffle=False）
    - 训练阶段使用 CE loss + MoE balance loss
    - 验证 / 测试阶段只使用 CE loss
    - 使用 val CE loss 保存最佳模型
    - 兼容 both / modality_1_only / modality_2_only
    - 不再使用：SupCon、轴承均衡采样、跨域背景增强
    """

    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, config: Optional[Config] = None):
        self.config = config if config is not None else Config()

        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"ACTIVE_MODALITIES 必须是 {sorted(self.VALID_MODALITIES)} 之一，"
                f"但收到: {self.active_modalities}"
            )

        self.device = torch.device(
            self.config.DEVICE if torch.cuda.is_available() else "cpu"
        )

        self.model = DualModalFaultDiagnosis(self.config).to(self.device)

        self.use_bimamba = bool(getattr(self.config, "USE_BIMAMBA", True))
        self.use_moe = bool(getattr(self.config, "USE_MOE", True))
        self.fusion_type = get_fusion_type(self.config)

        self.criterion = JointLoss(
            num_experts=int(getattr(self.config, "MOE_NUM_EXPERTS", 3)),
            alpha=float(getattr(self.config, "MOE_BALANCE_ALPHA", 0.01)),
            label_smoothing=float(getattr(self.config, "LABEL_SMOOTHING", 0.0)),
            enable_balance_loss=self.use_moe,
        ).to(self.device)

        self.best_val_loss = float("inf")
        self.best_val_acc_at_loss = 0.0
        self.best_val_metrics_at_loss = {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
        }

        self.patience = int(getattr(self.config, "PATIENCE", 20))
        if self.patience <= 0:
            raise ValueError(f"PATIENCE 必须大于 0，但收到: {self.patience}")

    def _prepare_batch(self, modality_1, modality_2, labels):
        """将 batch 移动到 device，并根据 ACTIVE_MODALITIES 屏蔽不使用的模态。"""
        labels = labels.to(self.device, non_blocking=True)

        if self.active_modalities == "both":
            modality_1 = modality_1.to(self.device, non_blocking=True)
            modality_2 = modality_2.to(self.device, non_blocking=True)
        elif self.active_modalities == "modality_1_only":
            modality_1 = modality_1.to(self.device, non_blocking=True)
            modality_2 = None
        elif self.active_modalities == "modality_2_only":
            modality_1 = None
            modality_2 = modality_2.to(self.device, non_blocking=True)
        else:
            raise ValueError(f"未知 active_modalities={self.active_modalities}")

        return modality_1, modality_2, labels

    def _compute_train_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        gate_probs: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """训练阶段 loss：CE + 可选 MoE balance。"""
        if self.use_moe and gate_probs is not None:
            loss_output = self.criterion(logits=logits, targets=labels, gate_probs=gate_probs)
        else:
            loss_output = self.criterion(logits=logits, targets=labels, gate_probs=None)
        loss, loss_ce, loss_bal = unpack_loss_output(loss_output)
        return loss, loss_ce, loss_bal

    def _compute_eval_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """验证 / 测试阶段只使用 CE loss。"""
        label_smoothing = float(getattr(self.config, "LABEL_SMOOTHING", 0.0))
        return F.cross_entropy(logits, labels, label_smoothing=label_smoothing)

    def train(
        self,
        train_loader,
        val_loader,
        save_path: str = "checkpoints/best_model.pth",
    ) -> None:
        """主训练流程。"""
        ensure_dir(os.path.dirname(save_path) or ".")

        print("=" * 90)
        print("*** Starting Training: PU File-level Fixed Split Protocol ***")
        print("=" * 90)

        param_info = count_parameters(self.model)
        print(f"Active modalities: {self.active_modalities}")
        print(f"Use BiMamba:       {self.use_bimamba}")
        print(f"Use LightMoE:      {self.use_moe}")
        print(f"Fusion type:       {self.fusion_type}")
        print(f"Device:            {self.device}")
        print(f"Total params:      {param_info['total']:,}")
        print(f"Trainable params:  {param_info['trainable']:,}")
        print(f"Save path:         {save_path}")
        print("=" * 90)

        learning_rate = float(getattr(self.config, "LEARNING_RATE", 3e-4))
        weight_decay = float(getattr(self.config, "WEIGHT_DECAY", 5e-4))
        total_epochs = int(getattr(self.config, "TOTAL_EPOCHS", 180))

        if total_epochs <= 0:
            raise ValueError(f"TOTAL_EPOCHS 必须大于 0，但收到: {total_epochs}")

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=float(getattr(self.config, "ETA_MIN", 1e-6)),
        )

        patience_counter = 0

        for epoch in range(1, total_epochs + 1):
            train_start = time.time()

            train_loss, train_ce_loss, train_bal_loss, train_acc = self._train_one_epoch(
                train_loader=train_loader,
                optimizer=optimizer,
            )

            scheduler.step()
            train_time = time.time() - train_start

            val_start = time.time()
            val_loss, val_metrics = self.evaluate(val_loader)
            val_time = time.time() - val_start
            val_acc = val_metrics["accuracy"]

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc_at_loss = val_acc
                self.best_val_metrics_at_loss = dict(val_metrics)

                torch.save(
                    {
                        "model_state_dict": self.model.state_dict(),
                        "epoch": epoch,
                        "best_val_loss": self.best_val_loss,
                        "best_val_acc_at_loss": self.best_val_acc_at_loss,
                        "best_val_metrics_at_loss": self.best_val_metrics_at_loss,
                        "config": get_config_dict(self.config),
                        "active_modalities": self.active_modalities,
                        "use_bimamba": self.use_bimamba,
                        "use_moe": self.use_moe,
                        "fusion_type": self.fusion_type,
                        "model_class": self.model.__class__.__name__,
                    },
                    save_path,
                )
                patience_counter = 0
                saved_flag = " 💾 [Best Val CE Loss Saved]"
            else:
                patience_counter += 1
                saved_flag = f" ⏳ [Patience: {patience_counter}/{self.patience}]"

            current_lr = optimizer.param_groups[0]["lr"]
            ce_str = f"{train_ce_loss:.4f}" if train_ce_loss is not None else "N/A"
            bal_str = f"{train_bal_loss:.6f}" if train_bal_loss is not None else "N/A"

            print(
                f"Epoch {epoch:03d} | "
                f"LR: {current_lr:.6e} | "
                f"Train Time: {train_time:.1f}s | "
                f"Train Loss: {train_loss:.4f} | "
                f"CE: {ce_str} | "
                f"MoE-Bal: {bal_str} | "
                f"Train Acc: {train_acc:.2f}% || "
                f"Val Time: {val_time:.1f}s | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.2f}% | "
                f"Val P: {val_metrics['precision']:.2f}% | "
                f"Val R: {val_metrics['recall']:.2f}% | "
                f"Val F1: {val_metrics['f1']:.2f}%"
                f"{saved_flag}"
            )

            if patience_counter >= self.patience:
                print(
                    f"\n[EARLY STOP] Val CE loss did not improve for "
                    f"{self.patience} consecutive epochs."
                )
                break

        print("\n*** Training Complete ***")
        print(f"Best val CE loss: {self.best_val_loss:.6f}")
        print(f"Best val loss Acc: {self.best_val_metrics_at_loss['accuracy']:.2f}%")
        print(f"Best val loss P:   {self.best_val_metrics_at_loss['precision']:.2f}%")
        print(f"Best val loss R:   {self.best_val_metrics_at_loss['recall']:.2f}%")
        print(f"Best val loss F1:  {self.best_val_metrics_at_loss['f1']:.2f}%")
        print(f"Best model saved: {save_path}")

    def _train_one_epoch(
        self,
        train_loader,
        optimizer,
    ) -> Tuple[float, Optional[float], Optional[float], float]:
        """训练一个 epoch。返回 avg_loss, avg_ce_loss, avg_bal_loss, avg_acc。"""
        self.model.train()

        total_loss = 0.0
        total_ce_loss = 0.0
        total_bal_loss = 0.0
        ce_count = 0
        bal_count = 0
        total_correct = 0
        total_samples = 0

        for batch in train_loader:
            if len(batch) != 3:
                raise ValueError(
                    "train_loader 每个 batch 必须返回 (modality_1, modality_2, labels)。"
                )
            modality_1, modality_2, labels = batch
            modality_1, modality_2, labels = self._prepare_batch(modality_1, modality_2, labels)

            optimizer.zero_grad(set_to_none=True)

            model_output = self.model(modality_1, modality_2)
            logits, gate_probs = unpack_model_output(model_output)

            loss, loss_ce, loss_bal = self._compute_train_loss(
                logits=logits, labels=labels, gate_probs=gate_probs,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"训练过程中出现非有限 loss: {loss.item()}")

            loss.backward()

            max_grad_norm = float(getattr(self.config, "MAX_GRAD_NORM", 1.0))
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_grad_norm)

            optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size

            if loss_ce is not None:
                total_ce_loss += float(loss_ce.item()) * batch_size
                ce_count += batch_size
            if loss_bal is not None:
                if torch.is_tensor(loss_bal):
                    total_bal_loss += float(loss_bal.item()) * batch_size
                else:
                    total_bal_loss += float(loss_bal) * batch_size
                bal_count += batch_size

            predicted = torch.argmax(logits, dim=1)
            total_correct += int((predicted == labels).sum().item())
            total_samples += batch_size

        if total_samples == 0:
            raise RuntimeError("训练集为空，无法训练。")

        avg_loss = total_loss / total_samples
        avg_acc = 100.0 * total_correct / total_samples
        avg_ce_loss = total_ce_loss / ce_count if ce_count > 0 else None
        avg_bal_loss = total_bal_loss / bal_count if bal_count > 0 else None

        return avg_loss, avg_ce_loss, avg_bal_loss, avg_acc

    def evaluate(self, dataloader) -> Tuple[float, Dict[str, float]]:
        """验证或测试。返回 avg_loss, metrics dict。"""
        self.model.eval()

        total_loss = 0.0
        total_samples = 0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            for batch in dataloader:
                if len(batch) != 3:
                    raise ValueError(
                        "dataloader 每个 batch 必须返回 (modality_1, modality_2, labels)。"
                    )
                modality_1, modality_2, labels = batch
                modality_1, modality_2, labels = self._prepare_batch(modality_1, modality_2, labels)

                model_output = self.model(modality_1, modality_2)
                logits, _ = unpack_model_output(model_output)

                loss = self._compute_eval_loss(logits=logits, labels=labels)

                batch_size = labels.size(0)
                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size

                predicted = torch.argmax(logits, dim=1)
                all_labels.append(labels.detach().cpu().numpy())
                all_preds.append(predicted.detach().cpu().numpy())

        if total_samples == 0 or len(all_labels) == 0:
            raise RuntimeError("evaluate 收到空 dataloader，无法计算指标。")

        avg_loss = total_loss / total_samples
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)

        metrics = compute_macro_metrics(
            y_true=y_true,
            y_pred=y_pred,
            num_classes=int(getattr(self.config, "NUM_CLASSES", 3)),
        )
        return avg_loss, metrics

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """加载保存的最佳模型。"""
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(
                f"[LOADED] Checkpoint: {checkpoint_path} | "
                f"epoch={checkpoint.get('epoch', 'N/A')} | "
                f"best_val_loss={checkpoint.get('best_val_loss', 'N/A')}"
            )
        else:
            self.model.load_state_dict(checkpoint)
            print(f"[LOADED] Legacy model weights: {checkpoint_path}")


def main() -> None:
    config = Config()

    if hasattr(config, "validate") and callable(getattr(config, "validate")):
        config.validate()

    seed = int(getattr(config, "DATA_SPLIT_SEED", 42))
    set_seed(seed)

    data_dir = getattr(config, "DATA_DIR", "data/raw/paderborn")

    print_protocol_summary(config, data_dir)

    train_loader, val_loader, test_loader = get_dataloaders(
        config=config,
        root_dir=data_dir,
    )

    checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
    ensure_dir(checkpoint_dir)

    model_save_path = os.path.join(checkpoint_dir, "best_file_level_fixed.pth")

    trainer = BaselineTrainer(config=config)

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_path=model_save_path,
    )

    print("\n" + "=" * 90)
    print("*** Final Test Set Evaluation: Loading best val CE loss model ***")
    print("=" * 90)

    trainer.load_checkpoint(model_save_path)

    test_start = time.time()
    test_loss, test_metrics = trainer.evaluate(test_loader)
    test_time = time.time() - test_start

    print("\n" + "=" * 90)
    print("*** Final Test Results ***")
    print("=" * 90)
    print(f"Test Time:      {test_time:.1f}s")
    print(f"Test Loss:      {test_loss:.6f}")
    print(f"Accuracy:       {test_metrics['accuracy']:.2f}%")
    print(f"Precision:      {test_metrics['precision']:.2f}%")
    print(f"Recall:         {test_metrics['recall']:.2f}%")
    print(f"F1-score:       {test_metrics['f1']:.2f}%")
    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
