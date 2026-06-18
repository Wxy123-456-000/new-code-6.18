# 文件路径：code/model/train_domain_transfer.py

"""
PU 四工况实验 1 / 实验 2 训练入口。

实验 1：mixed_condition + leave-one-bearing-out
    - 三分类：健康 / 内圈故障 / 外圈故障；
    - 四个工况全部出现在 train / val / test；
    - 每类 5 个轴承，每折固定为 3 个训练轴承、1 个完整验证轴承、1 个完整测试轴承；
    - train / val / test 在轴承身份层面严格隔离；
    - 四个工况均出现在三个 split 中，检验已知工况下的未见轴承泛化；
    - 默认自动运行 5 折，并汇总 mean、std、混淆矩阵及逐类指标。

实验 2：leave_one_domain_out
    每次 3 个 source domains 用于 train / val，1 个 held-out target domain
    只用于最终 test，target 不参与 early stopping / model selection。

本文件保留旧跨工况和消融入口，避免原工程其他命令直接失效。
"""

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    """
    兼容：
        python code/model/train_domain_transfer.py
        python -m code.model.train_domain_transfer

    工程目录名为 code，可能与 Python 标准库 code 模块重名。torch/pdb 有时会
    先加载标准库 code，因此这里保留标准库模块原有属性，同时为它补充本地包路径，
    使 code.model / code.utils 仍可正常导入。
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))

    candidate_dirs = [
        os.path.abspath(os.path.join(current_dir, "../..")),
        os.path.abspath(os.path.join(current_dir, "..")),
        current_dir,
        os.getcwd(),
    ]

    project_root = None
    for path in candidate_dirs:
        if os.path.isdir(os.path.join(path, "code")):
            project_root = path
            break

    if project_root is None:
        project_root = os.path.abspath(os.path.join(current_dir, "../.."))

    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    local_code_dir = os.path.join(project_root, "code")
    loaded_code_module = sys.modules.get("code")

    if loaded_code_module is not None and os.path.isdir(local_code_dir):
        current_paths = list(getattr(loaded_code_module, "__path__", []))
        if local_code_dir not in current_paths:
            current_paths.insert(0, local_code_dir)
        loaded_code_module.__path__ = current_paths


_add_project_root_to_sys_path()

from code.model.core_model import DualModalFaultDiagnosis  # noqa: E402
from code.model.loss import JointLoss, SupervisedContrastiveLoss  # noqa: E402
from code.utils.config import Config  # noqa: E402
from code.utils.dataloader_domain import (  # noqa: E402
    build_leave_one_domain_out_tasks,
    build_mixed_condition_task,
    clone_config_with_lobo_fold,
    get_domain_conditions,
    get_leave_one_domain_out_dataloaders,
    get_lobo_fold_assignment,
    get_mixed_condition_dataloaders,
    get_multi_source_to_target_dataloaders,
    preview_domain_conditions,
    validate_leave_one_bearing_out_config,
)


# ============================================================
# Basic utilities
# ============================================================
def set_seed(seed: int = 42) -> None:
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def sanitize_name(text: Any) -> str:
    s = str(text)
    for ch in ["/", "\\", ":", "*", "?", "\"", "<", ">", "|", " ", ",", ";"]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m:d}m {s:02d}s"
    return f"{s:d}s"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(rows: List[Dict[str, Any]], path: str) -> None:
    ensure_dir(os.path.dirname(path))

    if len(rows) == 0:
        return

    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            safe_row = {}
            for key in fieldnames:
                value = row.get(key, "")
                if isinstance(value, (dict, list, tuple)):
                    safe_row[key] = json.dumps(value, ensure_ascii=False)
                else:
                    safe_row[key] = value
            writer.writerow(safe_row)


def get_config_dict(config: Config) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    for key in dir(config):
        if not key.isupper():
            continue
        try:
            value = getattr(config, key)
            if callable(value):
                continue
            out[key] = value
        except Exception:
            continue

    return out


def parse_condition_list(text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None

    parts = [p.strip() for p in str(text).replace("+", ",").split(",")]
    parts = [p for p in parts if p]
    return parts if parts else None


def unpack_model_output(model_output):
    """
    兼容：
        logits
        logits, gate_probs
        logits, gate_probs, features
        dict(logits=..., gate_probs=..., pooled_features=...)
    """
    if isinstance(model_output, dict):
        logits = model_output.get("logits")
        gate_probs = model_output.get("gate_probs")
        features = model_output.get("pooled_features", model_output.get("features"))
        return logits, gate_probs, features

    if isinstance(model_output, tuple):
        logits = model_output[0]
        gate_probs = model_output[1] if len(model_output) > 1 else None
        features = model_output[2] if len(model_output) > 2 else None
        return logits, gate_probs, features

    return model_output, None, None


def unpack_loss_output(loss_output):
    if isinstance(loss_output, tuple):
        total_loss = loss_output[0]
        loss_ce = loss_output[1] if len(loss_output) > 1 else None
        loss_bal = loss_output[2] if len(loss_output) > 2 else None
        return total_loss, loss_ce, loss_bal

    return loss_output, None, None


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    if y_true.shape[0] == 0:
        raise ValueError("无法对空数组计算分类指标。")

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true 与 y_pred 数量不一致。")

    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for t, p in zip(y_true, y_pred):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            confusion[int(t), int(p)] += 1

    eps = 1e-12
    per_class: Dict[str, Dict[str, float]] = {}
    precisions = []
    recalls = []
    f1_scores = []

    for cls in range(num_classes):
        tp = float(confusion[cls, cls])
        fp = float(confusion[:, cls].sum() - confusion[cls, cls])
        fn = float(confusion[cls, :].sum() - confusion[cls, cls])
        support = int(confusion[cls, :].sum())

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        per_class[str(cls)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }

    accuracy = float(np.mean(y_true == y_pred))

    return {
        "acc": accuracy,
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1_scores)),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def compute_file_level_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    file_paths: Sequence[str],
    num_classes: int,
) -> Dict[str, Any]:
    """同一 .mat 文件的窗口 softmax 概率取平均后再分类。"""
    grouped: Dict[str, Dict[str, Any]] = {}
    for label, prob, path in zip(y_true, probabilities, file_paths):
        key = str(path)
        item = grouped.setdefault(key, {"label": int(label), "probs": []})
        if int(item["label"]) != int(label):
            raise RuntimeError(f"同一文件出现多个真实标签: {key}")
        item["probs"].append(np.asarray(prob, dtype=np.float64))
    file_true, file_pred = [], []
    for path in sorted(grouped):
        item = grouped[path]
        mean_prob = np.mean(np.stack(item["probs"], axis=0), axis=0)
        file_true.append(int(item["label"]))
        file_pred.append(int(np.argmax(mean_prob)))
    if not file_true:
        return {}
    metrics = compute_classification_metrics(
        np.asarray(file_true, dtype=np.int64),
        np.asarray(file_pred, dtype=np.int64),
        num_classes,
    )
    metrics["files"] = int(len(file_true))
    return metrics


def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: Sequence[Any],
    num_classes: int,
    name_map: Optional[Dict[Any, str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    groups = list(group_ids)
    for group in sorted(set(groups), key=lambda x: str(x)):
        mask = np.asarray([item == group for item in groups], dtype=bool)
        if int(mask.sum()) <= 0:
            continue
        metrics = compute_classification_metrics(y_true[mask], y_pred[mask], num_classes)
        metrics["samples"] = int(mask.sum())
        key = name_map.get(group, str(group)) if name_map else str(group)
        out[str(key)] = metrics
    return out


def flatten_metric_dict(prefix: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "loss",
        "ce_loss",
        "balance_loss",
        "supcon_loss",
        "acc",
        "precision",
        "recall",
        "f1",
        "samples",
    ]

    return {
        f"{prefix}_{key}": metrics[key]
        for key in keys
        if key in metrics
    }


# ============================================================
# Protocol switches and guards
# ============================================================
def apply_protocol_switches(config: Config, mode: str) -> Config:
    """
    实验 1 / 实验 2 的协议开关统一入口。

    mixed_condition：
        启用跨轴承 SupCon 和轻量时域增强。

    leave_one_domain_out：
        默认读取 LODO_USE_SUPCON / LODO_USE_DOMAIN_AUGMENT。

    ablation：
        尊重消融组自己写入的 USE_SUPCON / USE_DOMAIN_AUGMENT。
    """
    normalized_mode = "leave_one_domain_out" if mode == "lodo" else str(mode)

    if normalized_mode == "mixed_condition":
        use_supcon = bool(getattr(config, "MIXED_USE_SUPCON", False))
        use_domain_augment = bool(getattr(config, "MIXED_USE_DOMAIN_AUGMENT", False))

    elif normalized_mode == "leave_one_domain_out":
        use_supcon = bool(getattr(config, "LODO_USE_SUPCON", True))
        use_domain_augment = bool(getattr(config, "LODO_USE_DOMAIN_AUGMENT", True))

    elif normalized_mode in {"ablation", "single_source", "single_source_to_target_compat"}:
        use_supcon = bool(getattr(config, "USE_SUPCON", False))
        use_domain_augment = bool(getattr(config, "USE_DOMAIN_AUGMENT", False))

    else:
        use_supcon = bool(getattr(config, "USE_SUPCON", False))
        use_domain_augment = bool(getattr(config, "USE_DOMAIN_AUGMENT", False))

    if bool(getattr(config, "FORCE_DISABLE_SUPCON", False)):
        use_supcon = False

    if bool(getattr(config, "FORCE_DISABLE_DOMAIN_AUGMENT", False)):
        use_domain_augment = False

    setattr(config, "USE_SUPCON", bool(use_supcon))
    setattr(config, "USE_DOMAIN_AUGMENT", bool(use_domain_augment))

    return config


def resolve_skip_failed_tasks(config: Config, args=None, explicit: Optional[bool] = None) -> bool:
    if explicit is not None:
        return bool(explicit)

    skip_failed = bool(getattr(config, "SKIP_FAILED_DOMAIN_TASKS", False))

    if args is not None:
        if bool(getattr(args, "skip_failed", False)):
            skip_failed = True
        if bool(getattr(args, "no_skip_failed", False)):
            skip_failed = False

    return bool(skip_failed)


def infer_protocol_meta(
    experiment_mode: str,
    source_conditions: Sequence[str],
    target_condition: Optional[str],
) -> Dict[str, Any]:
    mode = str(experiment_mode)
    sources = list(source_conditions or [])
    target = target_condition or ""

    if mode == "mixed_condition":
        return {
            "protocol_name": "mixed_condition_leave_one_bearing_out",
            "protocol_valid": len(sources) == 4,
            "num_source_domains": len(sources),
            "num_target_domains": 0,
            "closed_set": True,
            "strict_target_isolation": False,
            "target_only_test": False,
            "target_used_for_train": False,
            "target_used_for_val": False,
            "target_used_for_test": False,
            "unseen_test_bearings": True,
            "bearing_split_unit": "bearing",
            "validation_split_unit": "bearing",
            "protocol_note": (
                "四个工况均为已知工况；每类固定 3 个训练轴承、1 个完整未见验证轴承、"
                "1 个完整未见测试轴承，三个 split 按轴承严格隔离。"
            ),
        }

    if mode == "leave_one_domain_out":
        target_in_sources = target in sources
        return {
            "protocol_name": "leave_one_domain_out_strict",
            "protocol_valid": len(sources) == 3 and bool(target) and not target_in_sources,
            "num_source_domains": len(sources),
            "num_target_domains": 1 if bool(target) else 0,
            "closed_set": False,
            "strict_target_isolation": not target_in_sources,
            "target_only_test": bool(target) and not target_in_sources,
            "target_used_for_train": target_in_sources,
            "target_used_for_val": target_in_sources,
            "target_used_for_test": True,
            "protocol_note": (
                "三个源工况用于 train/val；held-out target 只用于最终 test，"
                "不参与早停和模型选择。"
            ),
        }

    return {
        "protocol_name": mode,
        "protocol_valid": True,
        "num_source_domains": len(sources),
        "num_target_domains": 1 if bool(target) else 0,
        "closed_set": False,
        "strict_target_isolation": bool(target) and target not in sources,
        "target_only_test": bool(target) and target not in sources,
        "target_used_for_train": bool(target) and target in sources,
        "target_used_for_val": bool(target) and target in sources,
        "target_used_for_test": bool(target),
        "protocol_note": "兼容/自定义实验，不作为正式实验 1/2 主结论。",
    }


def build_lodo_tasks(
    config: Config,
    target_cond: Optional[str] = None,
    source_conditions: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    构建正式实验 2 的 LODO 任务。

    默认 4 个任务；指定 target 时只跑一个 target；如果手动指定 sources，
    必须仍然满足“剩余三个源工况 -> 一个目标工况”的正式 LODO 协议。
    """
    conditions = get_domain_conditions(config)

    if len(conditions) != 4:
        raise ValueError(
            f"正式实验 2 要求 DOMAIN_CONDITIONS 恰好包含 4 个工况，"
            f"当前为 {len(conditions)} 个: {conditions}\n"
            "不能因为个别坏文件删除整个工况；坏文件应由 dataset.py 跳过。"
        )

    if target_cond is not None and target_cond not in conditions:
        raise ValueError(
            f"target_cond={target_cond} 不在 DOMAIN_CONDITIONS 中: {conditions}"
        )

    if source_conditions is not None:
        if target_cond is None:
            raise ValueError("指定 source_conditions 时必须同时指定 target_cond。")

        sources = [str(cond).strip() for cond in source_conditions]
        expected_sources = [cond for cond in conditions if cond != target_cond]

        if len(sources) != 3:
            raise ValueError(
                f"正式 LODO 要求 source_conditions 恰好 3 个，当前为: {sources}"
            )

        if len(set(sources)) != len(sources):
            raise ValueError(
                f"source_conditions 中存在重复工况: {sources}"
            )

        if target_cond in sources:
            raise ValueError(
                f"target={target_cond} 不能出现在 sources={sources} 中。"
            )

        if set(sources) != set(expected_sources):
            raise ValueError(
                "正式 LODO 的 sources 必须是除 target 外的剩余三个工况。\n"
                f"target={target_cond}\n"
                f"当前 sources={sources}\n"
                f"期望 sources={expected_sources}"
            )

        return [
            {
                "task_name": f"lodo_target_{target_cond}",
                "sources": expected_sources,
                "target": target_cond,
                "protocol_name": "leave_one_domain_out_strict",
                "protocol_valid": True,
                "num_source_domains": 3,
                "num_target_domains": 1,
                "strict_target_isolation": True,
                "target_only_test": True,
            }
        ]

    return build_leave_one_domain_out_tasks(
        config=config,
        target_cond=target_cond,
    )


# ============================================================
# Trainer
# ============================================================
class CrossConditionTrainer:
    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, config: Config, experiment_name: Optional[str] = None):
        self.config = config
        self.experiment_name = experiment_name or str(
            getattr(config, "EXPERIMENT_MODE", "domain_transfer")
        )

        self.device = torch.device(
            getattr(config, "DEVICE", "cuda")
            if torch.cuda.is_available()
            else "cpu"
        )

        self.total_epochs = int(getattr(config, "TOTAL_EPOCHS", 150))
        self.patience = int(getattr(config, "PATIENCE", 30))
        self.learning_rate = float(getattr(config, "LEARNING_RATE", 1e-3))
        self.weight_decay = float(getattr(config, "WEIGHT_DECAY", 1e-4))
        self.eta_min = float(getattr(config, "ETA_MIN", 1e-6))
        self.max_grad_norm = float(getattr(config, "MAX_GRAD_NORM", 1.0))
        self.print_every = max(1, int(getattr(config, "DOMAIN_PRINT_EVERY", 1)))
        self.grad_accumulation_steps = max(1, int(getattr(config, "GRAD_ACCUMULATION_STEPS", 1)))
        self.warmup_epochs = max(0, int(getattr(config, "WARMUP_EPOCHS", 0)))
        self.supcon_warmup_epochs = max(0, int(getattr(config, "SUPCON_WARMUP_EPOCHS", 0)))
        self.use_amp = bool(getattr(config, "USE_AMP", True)) and self.device.type == "cuda"
        self.scaler = self._make_grad_scaler()

        if self.total_epochs <= 0:
            raise ValueError(
                f"TOTAL_EPOCHS 必须大于 0，但收到: {self.total_epochs}"
            )

        if self.patience <= 0:
            raise ValueError(
                f"PATIENCE 必须大于 0，但收到: {self.patience}"
            )

        self.use_moe = bool(getattr(config, "USE_MOE", True))
        self.use_supcon = bool(getattr(config, "USE_SUPCON", False))
        self.lambda_supcon = float(getattr(config, "LAMBDA_SUPCON", 0.0))

        base_ckpt_root = getattr(
            config,
            "DOMAIN_CHECKPOINT_DIR",
            os.path.join(getattr(config, "CHECKPOINT_DIR", "checkpoints"), "domain_transfer"),
        )
        base_results_root = getattr(
            config,
            "DOMAIN_RESULTS_DIR",
            os.path.join(getattr(config, "RESULTS_DIR", "results"), "domain_transfer"),
        )

        self.checkpoint_root = os.path.join(base_ckpt_root, sanitize_name(self.experiment_name))
        self.results_root = os.path.join(base_results_root, sanitize_name(self.experiment_name))

        ensure_dir(self.checkpoint_root)
        ensure_dir(self.results_root)

        self.criterion = JointLoss(
            num_experts=int(getattr(config, "MOE_NUM_EXPERTS", 3)),
            alpha=float(getattr(config, "MOE_BALANCE_ALPHA", 0.01)),
            label_smoothing=float(getattr(config, "LABEL_SMOOTHING", 0.0)),
            enable_balance_loss=bool(getattr(config, "USE_MOE_BALANCE_LOSS", True)) and self.use_moe,
        ).to(self.device)

        self.supcon_criterion = SupervisedContrastiveLoss(
            temperature=float(getattr(config, "SUPCON_TEMPERATURE", 0.1)),
            base_temperature=float(getattr(config, "SUPCON_BASE_TEMPERATURE", 0.1)),
            normalize_features=bool(getattr(config, "SUPCON_NORMALIZE_FEATURES", True)),
            cross_domain_only=bool(getattr(config, "SUPCON_CROSS_DOMAIN_ONLY", False)),
            cross_bearing_only=bool(getattr(config, "SUPCON_CROSS_BEARING_ONLY", True)),
        ).to(self.device)

    def _make_grad_scaler(self):
        try:
            return torch.amp.GradScaler("cuda", enabled=self.use_amp)
        except (AttributeError, TypeError):
            return torch.cuda.amp.GradScaler(enabled=self.use_amp)

    def _autocast_context(self):
        try:
            return torch.autocast(device_type=self.device.type, enabled=self.use_amp)
        except (AttributeError, TypeError):
            return torch.cuda.amp.autocast(enabled=self.use_amp)

    def _prepare_batch(self, batch, active_modalities: str):
        if active_modalities not in self.VALID_MODALITIES:
            raise ValueError(f"active_modalities 必须是 {sorted(self.VALID_MODALITIES)} 之一。")
        domain_labels = None
        bearing_ids = None
        file_paths = None
        if len(batch) == 3:
            modality_1, modality_2, labels = batch
        elif len(batch) == 4:
            modality_1, modality_2, labels, domain_labels = batch
        elif len(batch) == 5:
            modality_1, modality_2, labels, domain_labels, bearing_ids = batch
        elif len(batch) == 6:
            modality_1, modality_2, labels, domain_labels, bearing_ids, file_paths = batch
        else:
            raise ValueError(f"DataLoader batch 长度应为 3~6，但收到: {len(batch)}")

        labels = labels.to(self.device, non_blocking=True).long()
        if domain_labels is not None:
            domain_labels = domain_labels.to(self.device, non_blocking=True).long()
        if bearing_ids is not None:
            bearing_ids = bearing_ids.to(self.device, non_blocking=True).long()
        if active_modalities == "both":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None
        elif active_modalities == "modality_1_only":
            modality_1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            modality_2 = None
        else:
            modality_1 = None
            modality_2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None
        return modality_1, modality_2, labels, domain_labels, bearing_ids, file_paths

    def _build_model(self, active_modalities: str) -> torch.nn.Module:
        try:
            return DualModalFaultDiagnosis(
                config=self.config,
                active_modalities=active_modalities,
                fusion_type=getattr(self.config, "FUSION_TYPE", "gated"),
            ).to(self.device)
        except TypeError:
            setattr(self.config, "ACTIVE_MODALITIES", active_modalities)
            return DualModalFaultDiagnosis(config=self.config).to(self.device)

    def _checkpoint_path(self, task_name: str, active_modalities: str) -> str:
        filename = sanitize_name(
            f"{task_name}_{active_modalities}_{getattr(self.config, 'FUSION_TYPE', 'gated')}_"
            f"{'bimamba' if bool(getattr(self.config, 'USE_BIMAMBA', True)) else 'no_bimamba'}_"
            f"{'moe' if bool(getattr(self.config, 'USE_MOE', True)) else 'no_moe'}_"
            f"{'supcon' if bool(getattr(self.config, 'USE_SUPCON', False)) else 'ce'}_"
            f"{'aug' if bool(getattr(self.config, 'USE_DOMAIN_AUGMENT', False)) else 'no_aug'}_best.pt"
        )
        return os.path.join(self.checkpoint_root, filename)

    def _history_path(self, task_name: str, active_modalities: str) -> str:
        return os.path.join(
            self.results_root,
            sanitize_name(f"{task_name}_{active_modalities}_history.csv"),
        )

    def _metrics_json_path(self, task_name: str, split_name: str, active_modalities: str) -> str:
        return os.path.join(
            self.results_root,
            sanitize_name(f"{task_name}_{active_modalities}_{split_name}_metrics.json"),
        )

    def _confusion_csv_path(self, task_name: str, split_name: str, active_modalities: str) -> str:
        return os.path.join(
            self.results_root,
            sanitize_name(f"{task_name}_{active_modalities}_{split_name}_confusion.csv"),
        )

    def _per_class_csv_path(self, task_name: str, split_name: str, active_modalities: str) -> str:
        return os.path.join(
            self.results_root,
            sanitize_name(f"{task_name}_{active_modalities}_{split_name}_per_class.csv"),
        )

    def _current_supcon_lambda(self, epoch: int) -> float:
        if not self.use_supcon or self.lambda_supcon <= 0:
            return 0.0
        if self.supcon_warmup_epochs <= 0:
            return float(self.lambda_supcon)
        return float(self.lambda_supcon) * min(1.0, float(epoch) / float(self.supcon_warmup_epochs))

    def _compute_train_loss(
        self,
        logits,
        labels,
        gate_probs=None,
        features=None,
        domain_labels=None,
        bearing_ids=None,
        supcon_lambda: float = 0.0,
    ):
        loss_output = self.criterion(
            logits=logits,
            targets=labels,
            gate_probs=gate_probs if self.use_moe else None,
        )
        total_loss, loss_ce, loss_bal = unpack_loss_output(loss_output)
        loss_supcon = None
        if self.use_supcon and supcon_lambda > 0:
            if features is None:
                raise RuntimeError("USE_SUPCON=True 时模型必须返回 pooled features。")
            if bearing_ids is None and bool(getattr(self.config, "SUPCON_CROSS_BEARING_ONLY", True)):
                raise RuntimeError("跨轴承 SupCon 必须由 Dataset 返回 bearing_id。")
            loss_supcon = self.supcon_criterion(
                features=features,
                labels=labels,
                domain_labels=domain_labels,
                bearing_ids=bearing_ids,
            )
            total_loss = total_loss + float(supcon_lambda) * loss_supcon
        return total_loss, loss_ce, loss_bal, loss_supcon

    def _compute_eval_loss(self, logits, labels):
        loss_output = self.criterion(
            logits=logits,
            targets=labels,
            gate_probs=None,
        )
        _, loss_ce, _ = unpack_loss_output(loss_output)
        return loss_ce

    def train_one_epoch(self, model, loader, optimizer, active_modalities: str, epoch: int) -> Dict[str, Any]:
        model.train()
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(epoch)
        current_supcon_lambda = self._current_supcon_lambda(epoch)
        need_features = bool(self.use_supcon and current_supcon_lambda > 0)
        total_samples = total_correct = 0
        running_loss = running_ce = running_bal = running_supcon = 0.0
        bal_count = supcon_count = 0
        optimizer.zero_grad(set_to_none=True)
        num_batches = len(loader)

        for step, batch in enumerate(loader, start=1):
            modality_1, modality_2, labels, domain_labels, bearing_ids, _ = self._prepare_batch(
                batch, active_modalities
            )
            with self._autocast_context():
                model_output = model(modality_1, modality_2, return_features=need_features)
                logits, gate_probs, features = unpack_model_output(model_output)
                total_loss, loss_ce, loss_bal, loss_supcon = self._compute_train_loss(
                    logits=logits,
                    labels=labels,
                    gate_probs=gate_probs,
                    features=features,
                    domain_labels=domain_labels,
                    bearing_ids=bearing_ids,
                    supcon_lambda=current_supcon_lambda,
                )
                backward_loss = total_loss / float(self.grad_accumulation_steps)

            self.scaler.scale(backward_loss).backward()
            should_step = (step % self.grad_accumulation_steps == 0) or (step == num_batches)
            if should_step:
                if self.max_grad_norm is not None and self.max_grad_norm > 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.max_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad(set_to_none=True)

            batch_size = int(labels.size(0))
            preds = torch.argmax(logits, dim=1)
            running_loss += float(total_loss.detach().item()) * batch_size
            running_ce += safe_float(loss_ce.detach().item() if loss_ce is not None else None) * batch_size
            if loss_bal is not None:
                running_bal += float(loss_bal.detach().item()) * batch_size
                bal_count += batch_size
            if loss_supcon is not None:
                running_supcon += float(loss_supcon.detach().item()) * batch_size
                supcon_count += batch_size
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

        return {
            "loss": running_loss / max(1, total_samples),
            "ce_loss": running_ce / max(1, total_samples),
            "balance_loss": running_bal / max(1, bal_count) if bal_count else 0.0,
            "supcon_loss": running_supcon / max(1, supcon_count) if supcon_count else 0.0,
            "supcon_lambda": current_supcon_lambda,
            "acc": total_correct / max(1, total_samples),
            "samples": int(total_samples),
        }

    @torch.no_grad()
    def evaluate(
        self,
        model,
        loader,
        active_modalities: str,
        collect_outputs: bool = True,
    ) -> Dict[str, Any]:
        model.eval()
        total_samples = 0
        running_loss = 0.0
        all_labels: List[np.ndarray] = []
        all_preds: List[np.ndarray] = []
        all_probs: List[np.ndarray] = []
        all_domains: List[np.ndarray] = []
        all_bearings: List[np.ndarray] = []
        all_file_paths: List[str] = []

        for batch in loader:
            modality_1, modality_2, labels, domain_labels, bearing_ids, file_paths = self._prepare_batch(
                batch, active_modalities
            )
            with self._autocast_context():
                logits, _, _ = unpack_model_output(model(modality_1, modality_2))
                loss_ce = self._compute_eval_loss(logits, labels)
            batch_size = int(labels.size(0))
            running_loss += float(loss_ce.item()) * batch_size
            total_samples += batch_size

            if collect_outputs:
                probabilities = torch.softmax(logits.float(), dim=1)
                preds = torch.argmax(probabilities, dim=1)
                all_labels.append(labels.detach().cpu().numpy())
                all_preds.append(preds.detach().cpu().numpy())
                all_probs.append(probabilities.detach().cpu().numpy())
                if domain_labels is not None:
                    all_domains.append(domain_labels.detach().cpu().numpy())
                if bearing_ids is not None:
                    all_bearings.append(bearing_ids.detach().cpu().numpy())
                if file_paths is not None:
                    all_file_paths.extend([str(path) for path in file_paths])

        if total_samples <= 0:
            raise RuntimeError("evaluate 收到空 dataloader。")

        metrics: Dict[str, Any] = {
            "loss": running_loss / max(1, total_samples),
            "ce_loss": running_loss / max(1, total_samples),
            "balance_loss": 0.0,
            "supcon_loss": 0.0,
            "samples": int(total_samples),
        }
        if not collect_outputs:
            metrics.update({"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0})
            return metrics

        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        probabilities = np.concatenate(all_probs, axis=0)
        num_classes = int(getattr(self.config, "NUM_CLASSES", 3))
        metrics.update(compute_classification_metrics(y_true, y_pred, num_classes))

        domains = np.concatenate(all_domains, axis=0) if all_domains else None
        bearings = np.concatenate(all_bearings, axis=0) if all_bearings else None
        if domains is not None:
            metrics["domain_metrics"] = self._compute_metrics_by_domain(y_true, y_pred, domains)
        if bearings is not None:
            id_to_bearing_raw = getattr(self.config, "ID_TO_BEARING", {})
            id_to_bearing = {int(k): str(v) for k, v in id_to_bearing_raw.items()}
            metrics["bearing_metrics"] = compute_group_metrics(
                y_true, y_pred, bearings.tolist(), num_classes, id_to_bearing
            )
        if domains is not None and bearings is not None:
            id_to_domain = {
                int(v): str(k) for k, v in getattr(self.config, "DOMAIN_TO_ID", {}).items()
            }
            id_to_bearing = {int(k): str(v) for k, v in getattr(self.config, "ID_TO_BEARING", {}).items()}
            pair_ids = [(int(b), int(d)) for b, d in zip(bearings, domains)]
            pair_names = {
                pair: f"{id_to_bearing.get(pair[0], pair[0])}|{id_to_domain.get(pair[1], pair[1])}"
                for pair in set(pair_ids)
            }
            metrics["bearing_condition_metrics"] = compute_group_metrics(
                y_true, y_pred, pair_ids, num_classes, pair_names
            )
        if len(all_file_paths) == len(y_true):
            metrics["file_level"] = compute_file_level_metrics(
                y_true, probabilities, all_file_paths, num_classes
            )
        return metrics

    def _compute_metrics_by_domain(self, y_true, y_pred, domain_labels) -> Dict[str, Any]:
        domain_to_id = getattr(self.config, "DOMAIN_TO_ID", {})
        id_to_domain = {
            int(v): str(k)
            for k, v in domain_to_id.items()
        } if isinstance(domain_to_id, dict) else {}

        out: Dict[str, Any] = {}
        domain_labels = np.asarray(domain_labels, dtype=np.int64).reshape(-1)

        for domain_id in sorted(np.unique(domain_labels).tolist()):
            mask = domain_labels == domain_id
            if int(mask.sum()) <= 0:
                continue

            name = id_to_domain.get(int(domain_id), f"domain_{int(domain_id)}")

            m = compute_classification_metrics(
                y_true=np.asarray(y_true)[mask],
                y_pred=np.asarray(y_pred)[mask],
                num_classes=int(getattr(self.config, "NUM_CLASSES", 9)),
            )

            out[name] = {
                "acc": float(m["acc"]),
                "precision": float(m["precision"]),
                "recall": float(m["recall"]),
                "f1": float(m["f1"]),
                "samples": int(mask.sum()),
            }

        return out

    @torch.no_grad()
    def evaluate_domain_balanced(
        self,
        model,
        domain_loaders: Dict[str, Any],
        active_modalities: str,
    ) -> Dict[str, Any]:
        if not domain_loaders:
            raise ValueError("domain_loaders 不能为空。")

        per_domain = {}
        acc_values = []
        loss_values = []
        precision_values = []
        recall_values = []
        f1_values = []
        sample_values = []

        for domain_name, loader in domain_loaders.items():
            metrics = self.evaluate(
                model,
                loader,
                active_modalities,
                collect_outputs=True,
            )

            per_domain[domain_name] = metrics
            acc_values.append(float(metrics["acc"]))
            loss_values.append(float(metrics["loss"]))
            precision_values.append(float(metrics.get("precision", 0.0)))
            recall_values.append(float(metrics.get("recall", 0.0)))
            f1_values.append(float(metrics.get("f1", 0.0)))
            sample_values.append(int(metrics.get("samples", 0)))

        return {
            "loss": float(np.mean(loss_values)),
            "ce_loss": float(np.mean(loss_values)),
            "balance_loss": 0.0,
            "supcon_loss": 0.0,
            "acc": float(np.mean(acc_values)),
            "precision": float(np.mean(precision_values)),
            "recall": float(np.mean(recall_values)),
            "f1": float(np.mean(f1_values)),
            "samples": int(np.sum(sample_values)),
            "per_domain": per_domain,
        }

    def _build_scheduler(self, optimizer):
        """前 WARMUP_EPOCHS 线性 warmup，之后 cosine 衰减到 ETA_MIN。"""
        min_factor = self.eta_min / max(self.learning_rate, 1e-12)
        warmup = self.warmup_epochs
        total = self.total_epochs

        def lr_lambda(epoch_index: int) -> float:
            if warmup > 0 and epoch_index < warmup:
                return float(epoch_index + 1) / float(warmup)
            cosine_epochs = max(1, total - warmup)
            progress = min(1.0, max(0.0, float(epoch_index - warmup) / float(max(1, cosine_epochs - 1))))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_factor + (1.0 - min_factor) * cosine

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    def save_checkpoint(
        self,
        model,
        optimizer,
        scheduler,
        path: str,
        epoch: int,
        task_meta: Dict[str, Any],
        metrics: Dict[str, Any],
    ) -> None:
        ensure_dir(os.path.dirname(path))

        torch.save(
            {
                "epoch": int(epoch),
                "task_meta": task_meta,
                "metrics": metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "config": get_config_dict(self.config),
            },
            path,
        )

    def load_best_model(self, model, path: str) -> Dict[str, Any]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"未找到最佳模型 checkpoint: {path}")

        checkpoint = torch.load(path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint

    def save_evaluation_artifacts(
        self,
        task_name: str,
        split_name: str,
        active_modalities: str,
        metrics: Dict[str, Any],
    ) -> Dict[str, str]:
        """保存指标、混淆矩阵和逐类指标。"""
        paths: Dict[str, str] = {}

        json_path = self._metrics_json_path(task_name, split_name, active_modalities)
        save_json(metrics, json_path)
        paths["metrics_json"] = json_path

        class_names_raw = getattr(self.config, "CLASS_NAMES", {})
        class_names = {
            int(k): str(v)
            for k, v in class_names_raw.items()
        } if isinstance(class_names_raw, dict) else {}

        fold_assignment = None
        try:
            if str(getattr(self.config, "SPLIT_MODE", "")) == "leave_one_bearing_out":
                fold_assignment = get_lobo_fold_assignment(self.config)
        except Exception:
            fold_assignment = None

        if "confusion_matrix" in metrics:
            cm_path = self._confusion_csv_path(task_name, split_name, active_modalities)
            ensure_dir(os.path.dirname(cm_path))
            cm = metrics["confusion_matrix"]

            with open(cm_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                header_labels = [
                    f"{i}:{class_names.get(i, f'class_{i}')}"
                    for i in range(len(cm))
                ]
                writer.writerow(["true/pred"] + header_labels)

                for i, row in enumerate(cm):
                    writer.writerow([header_labels[i]] + row)

            paths["confusion_csv"] = cm_path

        if "per_class" in metrics:
            pc_path = self._per_class_csv_path(task_name, split_name, active_modalities)
            rows = []

            for cls_str, item in metrics["per_class"].items():
                cls_idx = int(cls_str)
                held_out = ""
                train_bearings = ""

                if fold_assignment is not None:
                    held_out = fold_assignment["test_bearings"].get(cls_idx, "")
                    train_bearings = "+".join(
                        fold_assignment["train_bearings"].get(cls_idx, [])
                    )

                rows.append({
                    "class_id": cls_idx,
                    "class_name": class_names.get(cls_idx, f"class_{cls_idx}"),
                    "held_out_test_bearing": held_out,
                    "train_bearings": train_bearings,
                    "precision": item.get("precision", 0.0),
                    "recall": item.get("recall", 0.0),
                    "f1": item.get("f1", 0.0),
                    "support": item.get("support", 0),
                })

            save_csv(rows, pc_path)
            paths["per_class_csv"] = pc_path

        artifact_stem = sanitize_name(f"{task_name}_{active_modalities}_{split_name}")
        if metrics.get("file_level", {}).get("confusion_matrix"):
            file_cm_path = os.path.join(self.results_root, f"{artifact_stem}_file_confusion.csv")
            cm = metrics["file_level"]["confusion_matrix"]
            with open(file_cm_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                labels = [f"{i}:{class_names.get(i, f'class_{i}')}" for i in range(len(cm))]
                writer.writerow(["true/pred"] + labels)
                for i, row in enumerate(cm):
                    writer.writerow([labels[i]] + row)
            paths["file_confusion_csv"] = file_cm_path

        for metric_key, suffix in [
            ("bearing_metrics", "bearing_metrics"),
            ("bearing_condition_metrics", "bearing_condition_metrics"),
            ("domain_metrics", "condition_metrics"),
        ]:
            if metrics.get(metric_key):
                rows = []
                for group_name, item in metrics[metric_key].items():
                    rows.append({
                        "group": group_name,
                        "accuracy": item.get("acc", 0.0),
                        "macro_precision": item.get("precision", 0.0),
                        "macro_recall": item.get("recall", 0.0),
                        "macro_f1": item.get("f1", 0.0),
                        "samples": item.get("samples", 0),
                        "confusion_matrix": item.get("confusion_matrix", []),
                    })
                group_path = os.path.join(self.results_root, f"{artifact_stem}_{suffix}.csv")
                save_csv(rows, group_path)
                paths[f"{suffix}_csv"] = group_path

        return paths

    def train_and_evaluate(
        self,
        task_name: str,
        train_loader,
        val_loader,
        test_loader,
        active_modalities: str,
        source_conditions: Sequence[str],
        target_condition: str,
        experiment_mode: str,
        domain_val_loaders: Optional[Dict[str, Any]] = None,
        extra_task_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"active_modalities 必须是 {sorted(self.VALID_MODALITIES)} 之一。"
            )

        source_conditions = list(source_conditions or [])
        protocol_meta = infer_protocol_meta(
            experiment_mode,
            source_conditions,
            target_condition,
        )

        can_use_domain_balanced = (
            experiment_mode != "mixed_condition"
            and bool(domain_val_loaders)
            and bool(getattr(self.config, "USE_DOMAIN_BALANCED_VAL", True))
        )

        extra_task_meta = dict(extra_task_meta or {})

        task_meta = {
            "task_name": task_name,
            "experiment_mode": experiment_mode,
            "source_conditions": source_conditions,
            "target_condition": target_condition,
            "active_modalities": active_modalities,
            "use_supcon": bool(self.use_supcon),
            "lambda_supcon": float(self.lambda_supcon),
            "use_domain_augment": bool(getattr(self.config, "USE_DOMAIN_AUGMENT", False)),
            "fusion_type": getattr(self.config, "FUSION_TYPE", "gated"),
            "use_bimamba": bool(getattr(self.config, "USE_BIMAMBA", True)),
            "use_moe": bool(getattr(self.config, "USE_MOE", True)),
            "use_domain_balanced_val": can_use_domain_balanced,
        }
        task_meta.update(protocol_meta)
        task_meta.update(extra_task_meta)

        print("\n" + "=" * 100)
        print("🚀 启动 PU 多工况训练任务")
        print("-" * 100)
        print(f"Task name:             {task_name}")
        print(f"Experiment mode:       {experiment_mode}")
        print(f"Protocol:              {protocol_meta['protocol_name']}")
        print(f"Protocol valid:        {protocol_meta['protocol_valid']}")
        print(f"Protocol note:         {protocol_meta['protocol_note']}")
        print(f"Source conditions:     {source_conditions}")
        print(f"Target condition:      {target_condition}")
        print(f"Target only test:      {protocol_meta['target_only_test']}")
        print(f"Active modalities:     {active_modalities}")
        print(f"Device:                {self.device}")
        print(f"Total epochs:          {self.total_epochs}")
        print(f"Patience:              {self.patience}")
        print(f"Use SupCon:            {self.use_supcon} | max lambda={self.lambda_supcon} | warmup={self.supcon_warmup_epochs}")
        print(f"Use light augment:     {bool(getattr(self.config, 'USE_DOMAIN_AUGMENT', False))}")
        print(f"AMP / grad accumulation: {self.use_amp} / {self.grad_accumulation_steps}")
        print(f"LR warmup:            {self.warmup_epochs} epoch(s)")

        if "fold_number" in extra_task_meta:
            print(
                f"LOBO fold:             {extra_task_meta.get('fold_number')} / "
                f"{extra_task_meta.get('num_folds', getattr(self.config, 'LOBO_NUM_FOLDS', 5))}"
            )
            print(f"Held-out bearings:     {extra_task_meta.get('test_bearings', {})}")

        if experiment_mode == "mixed_condition":
            print("Selection metric:      unseen-bearing val macro-F1; tie-breaker val loss")
        elif can_use_domain_balanced:
            print("Selection metric:      source-domain balanced val acc; tie-breaker balanced val loss")
        else:
            print("Selection metric:      merged val acc; tie-breaker merged val loss")

        print("=" * 100)

        task_start = time.time()

        model = self._build_model(active_modalities)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = self._build_scheduler(optimizer)
        self.scaler = self._make_grad_scaler()

        ckpt_path = self._checkpoint_path(task_name, active_modalities)
        history_path = self._history_path(task_name, active_modalities)

        best_selection_acc = -1.0
        best_selection_loss = float("inf")
        best_epoch = 0
        bad_epochs = 0
        history_rows: List[Dict[str, Any]] = []

        for epoch in range(1, self.total_epochs + 1):
            epoch_start = time.time()

            train_metrics = self.train_one_epoch(
                model,
                train_loader,
                optimizer,
                active_modalities,
                epoch,
            )

            merged_val_metrics = self.evaluate(
                model,
                val_loader,
                active_modalities,
                collect_outputs=True,
            )

            current_lr = optimizer.param_groups[0]["lr"]
            if experiment_mode == "mixed_condition":
                balanced_val_metrics = None
                selection_metrics = merged_val_metrics
                selection_metric_name = "val_macro_f1"
                selection_acc = float(selection_metrics["f1"])
            elif can_use_domain_balanced:
                balanced_val_metrics = self.evaluate_domain_balanced(
                    model,
                    domain_val_loaders,
                    active_modalities,
                )
                selection_metrics = balanced_val_metrics
                selection_metric_name = "domain_balanced_val_accuracy"
                selection_acc = float(selection_metrics["acc"])
            else:
                balanced_val_metrics = None
                selection_metrics = merged_val_metrics
                selection_metric_name = "merged_val_accuracy"
                selection_acc = float(selection_metrics["acc"])
            selection_loss = float(selection_metrics["loss"])

            improved = False
            if selection_acc > best_selection_acc + 1e-12:
                improved = True
            elif abs(selection_acc - best_selection_acc) <= 1e-12 and selection_loss < best_selection_loss:
                improved = True

            if improved:
                best_selection_acc = selection_acc
                best_selection_loss = selection_loss
                best_epoch = int(epoch)
                bad_epochs = 0

                self.save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    path=ckpt_path,
                    epoch=epoch,
                    task_meta=task_meta,
                    metrics={
                        "train": train_metrics,
                        "merged_val": merged_val_metrics,
                        "domain_balanced_val": balanced_val_metrics,
                        "selection_metric_name": selection_metric_name,
                        "best_selection_acc": best_selection_acc,
                        "best_selection_loss": best_selection_loss,
                    },
                )
                best_mark = "✅"
            else:
                bad_epochs += 1
                best_mark = "  "

            row = {
                "epoch": epoch,
                "task_name": task_name,
                "experiment_mode": experiment_mode,
                "source_conditions": "+".join(source_conditions),
                "target_condition": target_condition,
                "active_modalities": active_modalities,
                "fold_index": extra_task_meta.get("fold_index", ""),
                "fold_number": extra_task_meta.get("fold_number", ""),
                "test_bearings": extra_task_meta.get("test_bearings", {}),
                "protocol_name": protocol_meta["protocol_name"],
                "protocol_valid": bool(protocol_meta["protocol_valid"]),
                "target_only_test": bool(protocol_meta["target_only_test"]),
                "selection_metric_name": selection_metric_name,
                "selection_acc": selection_acc,
                "selection_loss": selection_loss,
                "best_selection_acc": best_selection_acc,
                "best_selection_loss": best_selection_loss,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "lr": current_lr,
                "supcon_lambda": train_metrics.get("supcon_lambda", 0.0),
                "epoch_time_sec": time.time() - epoch_start,
            }

            row.update(flatten_metric_dict("train", train_metrics))
            row.update(flatten_metric_dict("merged_val", merged_val_metrics))

            if balanced_val_metrics is not None:
                row.update(flatten_metric_dict("domain_balanced_val", balanced_val_metrics))
                for domain_name, dm in balanced_val_metrics.get("per_domain", {}).items():
                    safe_domain = sanitize_name(domain_name)
                    row[f"val_domain_{safe_domain}_acc"] = dm.get("acc", 0.0)
                    row[f"val_domain_{safe_domain}_loss"] = dm.get("loss", 0.0)
                    row[f"val_domain_{safe_domain}_samples"] = dm.get("samples", 0)

            history_rows.append(row)
            scheduler.step()

            if epoch == 1 or epoch % self.print_every == 0 or improved or bad_epochs >= self.patience:
                print(
                    f"{best_mark} Epoch [{epoch:03d}/{self.total_epochs:03d}] | "
                    f"Train Loss: {train_metrics['loss']:.4f}, "
                    f"Train CE: {train_metrics['ce_loss']:.4f}, "
                    f"Train SupCon: {train_metrics['supcon_loss']:.4f} (λ={train_metrics.get('supcon_lambda', 0.0):.3f}), "
                    f"Train Acc: {train_metrics['acc'] * 100:.2f}% | "
                    f"Val Acc/F1: {merged_val_metrics['acc'] * 100:.2f}%/{merged_val_metrics['f1'] * 100:.2f}%, "
                    f"Val Loss: {merged_val_metrics['loss']:.4f} | "
                    f"Select Score: {selection_acc * 100:.2f}%, "
                    f"Select Loss: {selection_loss:.4f} | "
                    f"Best: {best_selection_acc * 100:.2f}% @ {best_epoch} | "
                    f"Bad: {bad_epochs}/{self.patience} | "
                    f"LR: {current_lr:.2e} | "
                    f"Time: {format_seconds(time.time() - epoch_start)}"
                )

            if bad_epochs >= self.patience:
                print(
                    f"\n⏹️ Early stopping: selection score 连续 {self.patience} 个 epoch 未提升。"
                )
                break

        save_csv(history_rows, history_path)

        print("\n🔁 加载验证集选择出的最佳模型，开始最终 test...")
        best_checkpoint = self.load_best_model(model, ckpt_path)

        final_val_metrics = self.evaluate(
            model,
            val_loader,
            active_modalities,
            collect_outputs=True,
        )

        test_metrics = self.evaluate(
            model,
            test_loader,
            active_modalities,
            collect_outputs=True,
        )

        val_artifacts = self.save_evaluation_artifacts(
            task_name,
            "val",
            active_modalities,
            final_val_metrics,
        )

        test_artifacts = self.save_evaluation_artifacts(
            task_name,
            "test",
            active_modalities,
            test_metrics,
        )

        total_time = time.time() - task_start

        result = {
            "task_name": task_name,
            "experiment_mode": experiment_mode,
            "fold_index": extra_task_meta.get("fold_index", ""),
            "fold_number": extra_task_meta.get("fold_number", ""),
            "num_folds": extra_task_meta.get("num_folds", ""),
            "train_bearings": extra_task_meta.get("train_bearings", {}),
            "val_bearings": extra_task_meta.get("val_bearings", {}),
            "test_bearings": extra_task_meta.get("test_bearings", {}),
            "model_seed": extra_task_meta.get("model_seed", getattr(self.config, "MODEL_SEED", 42)),
            "source_conditions": "+".join(source_conditions),
            "target_condition": target_condition,
            "active_modalities": active_modalities,
            "protocol_name": protocol_meta["protocol_name"],
            "protocol_valid": bool(protocol_meta["protocol_valid"]),
            "num_source_domains": int(protocol_meta["num_source_domains"]),
            "num_target_domains": int(protocol_meta["num_target_domains"]),
            "closed_set": bool(protocol_meta["closed_set"]),
            "strict_target_isolation": bool(protocol_meta["strict_target_isolation"]),
            "target_only_test": bool(protocol_meta["target_only_test"]),
            "target_used_for_train": bool(protocol_meta["target_used_for_train"]),
            "target_used_for_val": bool(protocol_meta["target_used_for_val"]),
            "target_used_for_test": bool(protocol_meta["target_used_for_test"]),
            "protocol_note": protocol_meta["protocol_note"],
            "fusion_type": getattr(self.config, "FUSION_TYPE", "gated"),
            "use_bimamba": bool(getattr(self.config, "USE_BIMAMBA", True)),
            "use_moe": bool(getattr(self.config, "USE_MOE", True)),
            "use_supcon": bool(getattr(self.config, "USE_SUPCON", False)),
            "lambda_supcon": float(getattr(self.config, "LAMBDA_SUPCON", 0.0)),
            "use_domain_augment": bool(getattr(self.config, "USE_DOMAIN_AUGMENT", False)),
            "model_selection_metric": (
                "val_macro_f1" if experiment_mode == "mixed_condition"
                else ("domain_balanced_val_accuracy" if can_use_domain_balanced else "merged_val_accuracy")
            ),
            "model_selection_tie_breaker": "val_loss" if experiment_mode == "mixed_condition" else (
                "domain_balanced_val_loss" if can_use_domain_balanced else "merged_val_loss"
            ),
            "best_epoch": int(best_checkpoint.get("epoch", best_epoch)),
            "best_selection_acc": float(
                best_checkpoint.get("metrics", {}).get("best_selection_acc", best_selection_acc)
            ),
            "best_selection_score": float(
                best_checkpoint.get("metrics", {}).get("best_selection_acc", best_selection_acc)
            ),
            "best_selection_loss": float(
                best_checkpoint.get("metrics", {}).get("best_selection_loss", best_selection_loss)
            ),
            "final_val_loss": float(final_val_metrics["loss"]),
            "final_val_acc": float(final_val_metrics["acc"]),
            "final_val_precision": float(final_val_metrics.get("precision", 0.0)),
            "final_val_recall": float(final_val_metrics.get("recall", 0.0)),
            "final_val_f1": float(final_val_metrics.get("f1", 0.0)),
            "final_val_samples": int(final_val_metrics["samples"]),
            "test_loss": float(test_metrics["loss"]),
            "test_acc": float(test_metrics["acc"]),
            "test_precision": float(test_metrics.get("precision", 0.0)),
            "test_recall": float(test_metrics.get("recall", 0.0)),
            "test_f1": float(test_metrics.get("f1", 0.0)),
            "test_samples": int(test_metrics["samples"]),
            "test_confusion_matrix": test_metrics.get("confusion_matrix", []),
            "test_per_class": test_metrics.get("per_class", {}),
            "test_domain_metrics": test_metrics.get("domain_metrics", {}),
            "test_bearing_metrics": test_metrics.get("bearing_metrics", {}),
            "test_bearing_condition_metrics": test_metrics.get("bearing_condition_metrics", {}),
            "test_file_acc": float(test_metrics.get("file_level", {}).get("acc", 0.0)),
            "test_file_precision": float(test_metrics.get("file_level", {}).get("precision", 0.0)),
            "test_file_recall": float(test_metrics.get("file_level", {}).get("recall", 0.0)),
            "test_file_f1": float(test_metrics.get("file_level", {}).get("f1", 0.0)),
            "test_file_count": int(test_metrics.get("file_level", {}).get("files", 0)),
            "test_file_confusion_matrix": test_metrics.get("file_level", {}).get("confusion_matrix", []),
            "checkpoint_path": ckpt_path,
            "history_path": history_path,
            "val_metrics_json": val_artifacts.get("metrics_json", ""),
            "val_confusion_csv": val_artifacts.get("confusion_csv", ""),
            "val_per_class_csv": val_artifacts.get("per_class_csv", ""),
            "test_metrics_json": test_artifacts.get("metrics_json", ""),
            "test_confusion_csv": test_artifacts.get("confusion_csv", ""),
            "test_per_class_csv": test_artifacts.get("per_class_csv", ""),
            "test_file_confusion_csv": test_artifacts.get("file_confusion_csv", ""),
            "test_bearing_metrics_csv": test_artifacts.get("bearing_metrics_csv", ""),
            "test_bearing_condition_metrics_csv": test_artifacts.get("bearing_condition_metrics_csv", ""),
            "total_time_sec": float(total_time),
        }

        print("\n" + "-" * 100)
        print("🎯 任务完成")
        print(f"Task:                 {task_name}")
        print(f"Protocol:             {result['protocol_name']} | valid={result['protocol_valid']}")
        print(f"Source conditions:    {source_conditions}")
        print(f"Target condition:     {target_condition}")
        print(f"Best selection score: {result['best_selection_score'] * 100:.2f}%")
        print(f"Best epoch:           {result['best_epoch']}")
        print(f"Final val acc:        {result['final_val_acc'] * 100:.2f}%")
        print(f"Test window acc/F1:   {result['test_acc'] * 100:.2f}%/{result['test_f1'] * 100:.2f}%")
        print(f"Test file acc/F1:     {result['test_file_acc'] * 100:.2f}%/{result['test_file_f1'] * 100:.2f}%")
        print(f"Checkpoint:           {ckpt_path}")
        print(f"History CSV:          {history_path}")
        print(f"Task time:            {format_seconds(total_time)}")
        print("-" * 100 + "\n")

        return result


# ============================================================
# Experiment 1 aggregation helpers
# ============================================================
def _metric_stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _metrics_from_confusion(confusion: np.ndarray) -> Dict[str, Any]:
    confusion = np.asarray(confusion, dtype=np.int64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion 必须是方阵。")

    eps = 1e-12
    total = int(confusion.sum())
    per_class: Dict[str, Dict[str, float]] = {}
    precisions = []
    recalls = []
    f1_scores = []

    for cls in range(confusion.shape[0]):
        tp = float(confusion[cls, cls])
        fp = float(confusion[:, cls].sum() - confusion[cls, cls])
        fn = float(confusion[cls, :].sum() - confusion[cls, cls])
        support = int(confusion[cls, :].sum())

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[str(cls)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": support,
        }

    return {
        "acc": float(np.trace(confusion) / max(1, total)),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
        "f1": float(np.mean(f1_scores)),
        "samples": total,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }


def _save_confusion_matrix_csv(
    confusion: Sequence[Sequence[int]],
    class_names: Dict[int, str],
    path: str,
) -> None:
    ensure_dir(os.path.dirname(path))
    cm = np.asarray(confusion, dtype=np.int64)
    labels = [f"{i}:{class_names.get(i, f'class_{i}')}" for i in range(cm.shape[0])]

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + labels)
        for i, row in enumerate(cm.tolist()):
            writer.writerow([labels[i]] + row)


def aggregate_lobo_fold_results(
    results: Sequence[Dict[str, Any]],
    config: Config,
) -> Dict[str, Any]:
    success = [r for r in results if r.get("status") == "success"]
    failed = [r for r in results if r.get("status") == "failed"]
    metric_names = [
        "test_acc", "test_precision", "test_recall", "test_f1", "test_loss",
        "test_file_acc", "test_file_precision", "test_file_recall", "test_file_f1",
        "best_selection_score", "final_val_acc", "final_val_f1",
    ]
    metric_summary = {
        name: _metric_stats([float(r[name]) for r in success if name in r])
        for name in metric_names
    }
    num_classes = int(getattr(config, "NUM_CLASSES", 3))
    pooled_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    pooled_file_confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    per_bearing: Dict[str, Any] = {}
    per_bearing_condition: Dict[str, Any] = {}

    for result in success:
        cm = np.asarray(result.get("test_confusion_matrix", []), dtype=np.int64)
        if cm.shape == pooled_confusion.shape:
            pooled_confusion += cm
        file_cm = np.asarray(result.get("test_file_confusion_matrix", []), dtype=np.int64)
        if file_cm.shape == pooled_file_confusion.shape:
            pooled_file_confusion += file_cm
        for bearing, item in result.get("test_bearing_metrics", {}).items():
            per_bearing[bearing] = {"fold_number": result.get("fold_number", ""), **item}
        for key, item in result.get("test_bearing_condition_metrics", {}).items():
            per_bearing_condition[key] = {"fold_number": result.get("fold_number", ""), **item}

    pooled_metrics = _metrics_from_confusion(pooled_confusion)
    pooled_file_metrics = _metrics_from_confusion(pooled_file_confusion)
    pooled_file_metrics["files"] = int(pooled_file_confusion.sum())

    class_names_raw = getattr(config, "CLASS_NAMES", {})
    class_names = {int(k): str(v) for k, v in class_names_raw.items()} if isinstance(class_names_raw, dict) else {}
    per_class_summary: Dict[str, Dict[str, Any]] = {}
    for cls in range(num_classes):
        precision_values, recall_values, f1_values, supports = [], [], [], []
        for result in success:
            item = result.get("test_per_class", {}).get(str(cls), {})
            if item:
                precision_values.append(float(item.get("precision", 0.0)))
                recall_values.append(float(item.get("recall", 0.0)))
                f1_values.append(float(item.get("f1", 0.0)))
                supports.append(int(item.get("support", 0)))
        pooled_item = pooled_metrics["per_class"].get(str(cls), {})
        per_class_summary[str(cls)] = {
            "class_id": cls,
            "class_name": class_names.get(cls, f"class_{cls}"),
            "precision": _metric_stats(precision_values),
            "recall": _metric_stats(recall_values),
            "f1": _metric_stats(f1_values),
            "support_total": int(np.sum(supports)),
            "pooled_precision": float(pooled_item.get("precision", 0.0)),
            "pooled_recall": float(pooled_item.get("recall", 0.0)),
            "pooled_f1": float(pooled_item.get("f1", 0.0)),
            "pooled_support": int(pooled_item.get("support", 0)),
        }

    return {
        "protocol_name": "mixed_condition_unseen_bearing_3_1_1_5fold",
        "num_folds_configured": int(getattr(config, "LOBO_NUM_FOLDS", 5)),
        "num_folds_requested": len(results),
        "num_folds_success": len(success),
        "num_folds_failed": len(failed),
        "metrics": metric_summary,
        "pooled_metrics": pooled_metrics,
        "pooled_file_metrics": pooled_file_metrics,
        "per_class": per_class_summary,
        "per_bearing": per_bearing,
        "per_bearing_condition": per_bearing_condition,
        "failed_folds": [
            {"fold_number": r.get("fold_number", ""), "error": r.get("error", "")}
            for r in failed
        ],
    }


def save_lobo_aggregate_artifacts(
    aggregate: Dict[str, Any],
    config: Config,
    results_root: str,
    active_modalities: str,
) -> Dict[str, str]:
    ensure_dir(results_root)
    stem = sanitize_name(f"experiment1_lobo_{active_modalities}_aggregate")
    aggregate_json = os.path.join(results_root, f"{stem}.json")
    aggregate_csv = os.path.join(results_root, f"{stem}.csv")
    confusion_csv = os.path.join(results_root, f"{stem}_pooled_window_confusion.csv")
    file_confusion_csv = os.path.join(results_root, f"{stem}_pooled_file_confusion.csv")
    per_class_csv = os.path.join(results_root, f"{stem}_per_class.csv")
    per_bearing_csv = os.path.join(results_root, f"{stem}_per_bearing.csv")
    per_bearing_condition_csv = os.path.join(results_root, f"{stem}_per_bearing_condition.csv")
    save_json(aggregate, aggregate_json)

    flat_row: Dict[str, Any] = {
        "protocol_name": aggregate.get("protocol_name", ""),
        "num_folds_configured": aggregate.get("num_folds_configured", 0),
        "num_folds_requested": aggregate.get("num_folds_requested", 0),
        "num_folds_success": aggregate.get("num_folds_success", 0),
        "num_folds_failed": aggregate.get("num_folds_failed", 0),
    }
    for metric_name, stats in aggregate.get("metrics", {}).items():
        for stat_name, value in stats.items():
            flat_row[f"{metric_name}_{stat_name}"] = value
    for prefix, key in [("pooled_window", "pooled_metrics"), ("pooled_file", "pooled_file_metrics")]:
        for metric_name in ["acc", "precision", "recall", "f1", "samples", "files"]:
            if metric_name in aggregate.get(key, {}):
                flat_row[f"{prefix}_{metric_name}"] = aggregate[key][metric_name]
    save_csv([flat_row], aggregate_csv)

    class_names_raw = getattr(config, "CLASS_NAMES", {})
    class_names = {int(k): str(v) for k, v in class_names_raw.items()} if isinstance(class_names_raw, dict) else {}
    _save_confusion_matrix_csv(aggregate.get("pooled_metrics", {}).get("confusion_matrix", []), class_names, confusion_csv)
    _save_confusion_matrix_csv(aggregate.get("pooled_file_metrics", {}).get("confusion_matrix", []), class_names, file_confusion_csv)

    class_rows = []
    for cls_str, item in aggregate.get("per_class", {}).items():
        class_rows.append({
            "class_id": int(cls_str), "class_name": item.get("class_name", ""),
            "precision_mean": item.get("precision", {}).get("mean", 0.0),
            "precision_std": item.get("precision", {}).get("std", 0.0),
            "recall_mean": item.get("recall", {}).get("mean", 0.0),
            "recall_std": item.get("recall", {}).get("std", 0.0),
            "f1_mean": item.get("f1", {}).get("mean", 0.0),
            "f1_std": item.get("f1", {}).get("std", 0.0),
            "support_total": item.get("support_total", 0),
            "pooled_precision": item.get("pooled_precision", 0.0),
            "pooled_recall": item.get("pooled_recall", 0.0),
            "pooled_f1": item.get("pooled_f1", 0.0),
            "pooled_support": item.get("pooled_support", 0),
        })
    save_csv(class_rows, per_class_csv)

    def group_rows(items: Dict[str, Any]) -> List[Dict[str, Any]]:
        rows = []
        for name, item in sorted(items.items()):
            rows.append({
                "group": name,
                "fold_number": item.get("fold_number", ""),
                "accuracy": item.get("acc", 0.0),
                "macro_precision": item.get("precision", 0.0),
                "macro_recall": item.get("recall", 0.0),
                "macro_f1": item.get("f1", 0.0),
                "samples": item.get("samples", 0),
                "confusion_matrix": item.get("confusion_matrix", []),
            })
        return rows
    save_csv(group_rows(aggregate.get("per_bearing", {})), per_bearing_csv)
    save_csv(group_rows(aggregate.get("per_bearing_condition", {})), per_bearing_condition_csv)

    return {
        "aggregate_json": aggregate_json,
        "aggregate_csv": aggregate_csv,
        "pooled_confusion_csv": confusion_csv,
        "pooled_file_confusion_csv": file_confusion_csv,
        "per_class_csv": per_class_csv,
        "per_bearing_csv": per_bearing_csv,
        "per_bearing_condition_csv": per_bearing_condition_csv,
    }


# ============================================================
# Experiment runners
# ============================================================
def run_mixed_condition_experiment(
    config: Config,
    active_modalities: str = "both",
    fold_index: Optional[int] = None,
    skip_failed_tasks: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    实验 1：四工况混合、三分类、五折留一轴承。

    默认依次运行全部 5 折；fold_index 为 0-based，下发后只运行指定折。
    每一折都会重新构建 Dataset、模型、优化器和早停状态。
    """
    setattr(config, "ACTIVE_MODALITIES", active_modalities)
    setattr(config, "EXPERIMENT_MODE", "mixed_condition")
    setattr(config, "DOMAIN_TRANSFER_MODE", "mixed_condition")
    apply_protocol_switches(config, "mixed_condition")
    validate_leave_one_bearing_out_config(config)

    if skip_failed_tasks is None:
        skip_failed_tasks = resolve_skip_failed_tasks(config)

    num_folds = int(getattr(config, "LOBO_NUM_FOLDS", 5))
    if fold_index is None:
        fold_indices = list(range(num_folds))
    else:
        fold_index = int(fold_index)
        if fold_index < 0 or fold_index >= num_folds:
            raise ValueError(
                f"fold_index 必须在 [0, {num_folds - 1}]，但收到: {fold_index}"
            )
        fold_indices = [fold_index]

    results_root = str(
        getattr(
            config,
            "EXPERIMENT1_LOBO_RESULTS_DIR",
            os.path.join(getattr(config, "RESULTS_DIR", "results"), "experiment1_leave_one_bearing_out"),
        )
    )
    checkpoint_root = os.path.join(
        str(getattr(config, "CHECKPOINT_DIR", "checkpoints")),
        "experiment1_leave_one_bearing_out",
    )
    ensure_dir(results_root)
    ensure_dir(checkpoint_root)

    base_model_seed = int(
        getattr(config, "MODEL_SEED", getattr(config, "DATA_SPLIT_SEED", 42))
    )
    all_results: List[Dict[str, Any]] = []
    experiment_start = time.time()

    print("\n" + "=" * 100)
    print("🧪 实验 1：四工况混合 + 三分类 + 留一轴承交叉验证")
    print("-" * 100)
    print(f"Requested folds:       {[idx + 1 for idx in fold_indices]}")
    print(f"Active modalities:     {active_modalities}")
    print("Condition protocol:    四个工况均出现在 train / val / test")
    print("Bearing protocol:      每类 3 个训练轴承 + 1 个完整验证轴承 + 1 个完整测试轴承")
    print("Validation protocol:   完整未见轴承验证，按 val macro-F1 选模")
    print("Model selection:       validation only；test 不参与早停与选模")
    print(f"Skip failed folds:     {skip_failed_tasks}")
    print("=" * 100)

    for current_fold_index in fold_indices:
        fold_config = clone_config_with_lobo_fold(config, current_fold_index)
        setattr(fold_config, "ACTIVE_MODALITIES", active_modalities)
        setattr(fold_config, "EXPERIMENT_MODE", "mixed_condition")
        setattr(fold_config, "DOMAIN_TRANSFER_MODE", "mixed_condition")
        setattr(fold_config, "DOMAIN_RESULTS_DIR", results_root)
        setattr(fold_config, "DOMAIN_CHECKPOINT_DIR", checkpoint_root)
        apply_protocol_switches(fold_config, "mixed_condition")

        # 每折使用相同初始化种子，尽量只比较数据折差异。
        set_seed(base_model_seed)

        assignment = get_lobo_fold_assignment(fold_config)
        fold_number = int(assignment["fold_number"])
        fold_name = f"fold_{fold_number:02d}"

        print("\n" + "#" * 100)
        print(f"Fold {fold_number}/{num_folds}")
        for class_id in range(int(getattr(fold_config, "NUM_CLASSES", 3))):
            print(
                f"  Class {class_id}: train={assignment['train_bearings'][class_id]} | "
                f"val={assignment['val_bearings'][class_id]} | "
                f"test={assignment['test_bearings'][class_id]}"
            )
        print("#" * 100)

        try:
            task_info = build_mixed_condition_task(fold_config)
            conditions = list(task_info["conditions"])

            train_loader, val_loader, test_loader, domain_val_loaders = get_mixed_condition_dataloaders(
                config=fold_config,
                conditions=conditions,
                return_domain_val_loaders=True,
            )

            trainer = CrossConditionTrainer(
                config=fold_config,
                experiment_name=fold_name,
            )

            result = trainer.train_and_evaluate(
                task_name=task_info["task_name"],
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                active_modalities=active_modalities,
                source_conditions=conditions,
                target_condition="mixed_all_seen_conditions",
                experiment_mode="mixed_condition",
                domain_val_loaders=domain_val_loaders,
                extra_task_meta={
                    "fold_index": current_fold_index,
                    "fold_number": fold_number,
                    "num_folds": num_folds,
                    "train_bearings": assignment["train_bearings"],
                    "val_bearings": assignment["val_bearings"],
                    "test_bearings": assignment["test_bearings"],
                    "model_seed": base_model_seed,
                },
            )

            result.update({
                "status": "success",
                "error": "",
                "protocol_name": "mixed_condition_leave_one_bearing_out",
                "protocol_valid": bool(task_info.get("protocol_valid", True)),
                "num_source_domains": int(task_info.get("num_domains", len(conditions))),
                "num_target_domains": 0,
                "closed_set": True,
                "strict_target_isolation": False,
                "unseen_test_bearings": True,
                "bearing_split_unit": "bearing",
                "validation_split_unit": "bearing",
                "protocol_note": (
                    "四个工况已知；验证与测试轴承均完整未见；"
                    "train/val/test 按轴承身份严格隔离。"
                ),
            })
            all_results.append(result)

        except Exception as exc:
            failed_result = {
                "task_name": f"mixed_condition_lobo_fold_{fold_number}",
                "experiment_mode": "mixed_condition",
                "fold_index": current_fold_index,
                "fold_number": fold_number,
                "num_folds": num_folds,
                "train_bearings": assignment["train_bearings"],
                "val_bearings": assignment["val_bearings"],
                "test_bearings": assignment["test_bearings"],
                "active_modalities": active_modalities,
                "protocol_name": "mixed_condition_leave_one_bearing_out",
                "protocol_valid": True,
                "status": "failed",
                "error": str(exc),
            }
            all_results.append(failed_result)

            print("\n" + "!" * 100)
            print(f"❌ Fold {fold_number} failed")
            print(f"Error: {exc}")
            print("!" * 100 + "\n")

            if not skip_failed_tasks:
                raise

    fold_summary_csv = os.path.join(
        results_root,
        sanitize_name(f"experiment1_lobo_{active_modalities}_fold_summary.csv"),
    )
    fold_summary_json = os.path.join(
        results_root,
        sanitize_name(f"experiment1_lobo_{active_modalities}_fold_summary.json"),
    )
    save_csv(all_results, fold_summary_csv)
    save_json(all_results, fold_summary_json)

    aggregate = aggregate_lobo_fold_results(all_results, config)
    aggregate_paths = save_lobo_aggregate_artifacts(
        aggregate=aggregate,
        config=config,
        results_root=results_root,
        active_modalities=active_modalities,
    )

    total_time = time.time() - experiment_start
    success_results = [r for r in all_results if r.get("status") == "success"]

    print("\n" + "=" * 100)
    print("📊 实验 1 留一轴承交叉验证汇总")
    print("-" * 100)
    for result in success_results:
        held_out = result.get("test_bearings", {})
        print(
            f"Fold {int(result['fold_number'])}: test={held_out} | "
            f"Window Acc/F1={float(result['test_acc']) * 100:.2f}%/{float(result.get('test_f1', 0.0)) * 100:.2f}% | "
            f"File Acc/F1={float(result.get('test_file_acc', 0.0)) * 100:.2f}%/{float(result.get('test_file_f1', 0.0)) * 100:.2f}% | "
            f"Best epoch={result.get('best_epoch', '')}"
        )

    acc_stats = aggregate.get("metrics", {}).get("test_acc", {})
    f1_stats = aggregate.get("metrics", {}).get("test_f1", {})
    pooled = aggregate.get("pooled_metrics", {})
    file_acc_stats = aggregate.get("metrics", {}).get("test_file_acc", {})
    file_f1_stats = aggregate.get("metrics", {}).get("test_file_f1", {})
    pooled_file = aggregate.get("pooled_file_metrics", {})

    print("-" * 100)
    print(
        f"Successful folds:       {aggregate.get('num_folds_success', 0)}/"
        f"{aggregate.get('num_folds_requested', 0)}"
    )
    print(
        f"Fold accuracy:          {acc_stats.get('mean', 0.0) * 100:.2f}% "
        f"± {acc_stats.get('std', 0.0) * 100:.2f}%"
    )
    print(
        f"Fold macro-F1:          {f1_stats.get('mean', 0.0) * 100:.2f}% "
        f"± {f1_stats.get('std', 0.0) * 100:.2f}%"
    )
    print(f"Pooled window accuracy:{pooled.get('acc', 0.0) * 100:9.2f}%")
    print(
        f"Fold file accuracy:     {file_acc_stats.get('mean', 0.0) * 100:.2f}% "
        f"± {file_acc_stats.get('std', 0.0) * 100:.2f}%"
    )
    print(
        f"Fold file macro-F1:     {file_f1_stats.get('mean', 0.0) * 100:.2f}% "
        f"± {file_f1_stats.get('std', 0.0) * 100:.2f}%"
    )
    print(f"Pooled file accuracy:  {pooled_file.get('acc', 0.0) * 100:9.2f}%")
    print(f"Fold summary CSV:       {fold_summary_csv}")
    print(f"Fold summary JSON:      {fold_summary_json}")
    print(f"Aggregate CSV:          {aggregate_paths['aggregate_csv']}")
    print(f"Aggregate JSON:         {aggregate_paths['aggregate_json']}")
    print(f"Window confusion CSV:   {aggregate_paths['pooled_confusion_csv']}")
    print(f"File confusion CSV:     {aggregate_paths['pooled_file_confusion_csv']}")
    print(f"Per-class summary CSV:  {aggregate_paths['per_class_csv']}")
    print(f"Per-bearing CSV:        {aggregate_paths['per_bearing_csv']}")
    print(f"Bearing-condition CSV:  {aggregate_paths['per_bearing_condition_csv']}")
    print(f"Total time:             {format_seconds(total_time)}")
    print("=" * 100 + "\n")

    return all_results

def run_leave_one_domain_out_experiments(
    config: Config,
    active_modalities: str = "both",
    target_cond: Optional[str] = None,
    source_conditions: Optional[Sequence[str]] = None,
    skip_failed_tasks: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    实验 2：四工况 leave-one-domain-out。
    """
    setattr(config, "ACTIVE_MODALITIES", active_modalities)
    setattr(config, "EXPERIMENT_MODE", "leave_one_domain_out")
    setattr(config, "DOMAIN_TRANSFER_MODE", "leave_one_domain_out")
    apply_protocol_switches(config, "leave_one_domain_out")

    if skip_failed_tasks is None:
        skip_failed_tasks = resolve_skip_failed_tasks(config)

    tasks = build_lodo_tasks(
        config=config,
        target_cond=target_cond,
        source_conditions=source_conditions,
    )

    if len(tasks) == 0:
        raise RuntimeError("没有可运行的 leave-one-domain-out 任务。")

    print("\n" + "=" * 100)
    print("🌍 Leave-One-Domain-Out 跨工况泛化任务列表")
    print("-" * 100)
    print(f"Active modalities:    {active_modalities}")
    print(f"Total tasks:          {len(tasks)}")
    print(f"Skip failed tasks:    {skip_failed_tasks}")
    print("Protocol:             3 source domains train/val -> 1 held-out target test")
    print("Target isolation:     target 不参与 train / val / early stopping / model selection")
    print("Model selection:      source-domain balanced val acc，loss 作为 tie-breaker")
    print("-" * 100)

    for idx, task in enumerate(tasks, start=1):
        print(f"  {idx:02d}. {' + '.join(task['sources'])} -> {task['target']}")

    print("=" * 100 + "\n")

    trainer = CrossConditionTrainer(
        config=config,
        experiment_name="leave_one_domain_out",
    )

    all_results: List[Dict[str, Any]] = []
    experiment_start = time.time()

    for task_idx, task in enumerate(tasks, start=1):
        sources = list(task["sources"])
        target = str(task["target"])
        task_name = task.get("task_name", f"lodo_target_{target}")

        print("\n" + "#" * 100)
        print(f"🌍 LODO Task [{task_idx}/{len(tasks)}]: {' + '.join(sources)} -> {target}")
        print("#" * 100)

        try:
            train_loader, val_loader, test_loader, source_val_loaders_by_domain = get_leave_one_domain_out_dataloaders(
                config=config,
                target_cond=target,
                source_conds=sources,
                return_domain_val_loaders=True,
            )

            result = trainer.train_and_evaluate(
                task_name=task_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                active_modalities=active_modalities,
                source_conditions=sources,
                target_condition=target,
                experiment_mode="leave_one_domain_out",
                domain_val_loaders=source_val_loaders_by_domain,
            )

            result["status"] = "success"
            result["error"] = ""
            result.update({
                "protocol_name": task.get("protocol_name", "leave_one_domain_out_strict"),
                "protocol_valid": bool(task.get("protocol_valid", True)),
                "num_source_domains": int(task.get("num_source_domains", len(sources))),
                "num_target_domains": int(task.get("num_target_domains", 1)),
                "strict_target_isolation": bool(task.get("strict_target_isolation", True)),
                "target_only_test": bool(task.get("target_only_test", True)),
            })
            all_results.append(result)

        except Exception as exc:
            error_msg = str(exc)
            failed_result = {
                "task_name": task_name,
                "experiment_mode": "leave_one_domain_out",
                "source_conditions": "+".join(sources),
                "target_condition": target,
                "protocol_name": task.get("protocol_name", "leave_one_domain_out_strict"),
                "protocol_valid": bool(task.get("protocol_valid", False)),
                "num_source_domains": int(task.get("num_source_domains", len(sources))),
                "num_target_domains": int(task.get("num_target_domains", 1)),
                "strict_target_isolation": bool(task.get("strict_target_isolation", True)),
                "target_only_test": bool(task.get("target_only_test", True)),
                "active_modalities": active_modalities,
                "status": "failed",
                "error": error_msg,
                "best_epoch": "",
                "best_selection_acc": "",
                "best_selection_loss": "",
                "test_acc": "",
                "test_loss": "",
                "test_samples": "",
                "checkpoint_path": "",
                "history_path": "",
                "total_time_sec": "",
            }
            all_results.append(failed_result)

            print("\n" + "!" * 100)
            print(f"❌ LODO Task failed: {' + '.join(sources)} -> {target}")
            print(f"Error: {error_msg}")
            print("!" * 100 + "\n")

            if not skip_failed_tasks:
                raise

    total_time = time.time() - experiment_start

    summary_csv = os.path.join(
        trainer.results_root,
        f"lodo_summary_{active_modalities}.csv",
    )
    summary_json = os.path.join(
        trainer.results_root,
        f"lodo_summary_{active_modalities}.json",
    )

    save_csv(all_results, summary_csv)
    save_json(all_results, summary_json)

    print_lodo_summary(
        all_results,
        summary_csv,
        summary_json,
        total_time,
    )

    return all_results


def print_lodo_summary(
    all_results: List[Dict[str, Any]],
    summary_csv_path: str,
    summary_json_path: str,
    total_time: float,
) -> None:
    print("\n" + "=" * 100)
    print("📊 Leave-One-Domain-Out 跨工况泛化总结果")
    print("-" * 100)

    success_results = [r for r in all_results if r.get("status") == "success"]
    failed_results = [r for r in all_results if r.get("status") == "failed"]

    if success_results:
        invalid_success = [
            r for r in success_results
            if not bool(r.get("protocol_valid", False))
        ]

        if invalid_success:
            print(f"⚠️ Warning: {len(invalid_success)} 个成功任务 protocol_valid=False。")

        for r in success_results:
            print(
                f"{r['source_conditions']} -> {r['target_condition']} | "
                f"Best Select Acc: {float(r['best_selection_acc']) * 100:.2f}% | "
                f"Target Test Acc: {float(r['test_acc']) * 100:.2f}% | "
                f"Best Epoch: {r['best_epoch']}"
            )

        avg_test_acc = float(np.mean([
            float(r["test_acc"])
            for r in success_results
        ]))
        avg_test_f1 = float(np.mean([
            float(r.get("test_f1", 0.0))
            for r in success_results
        ]))
        avg_select_acc = float(np.mean([
            float(r["best_selection_acc"])
            for r in success_results
        ]))

        print("-" * 100)
        print(f"Successful tasks:        {len(success_results)}/{len(all_results)}")
        print(f"Average select acc:      {avg_select_acc * 100:.2f}%")
        print(f"Average target acc:      {avg_test_acc * 100:.2f}%")
        print(f"Average target macro F1: {avg_test_f1 * 100:.2f}%")

    if failed_results:
        print("-" * 100)
        print(f"Failed tasks:            {len(failed_results)}/{len(all_results)}")

        for r in failed_results:
            print(
                f"FAILED | {r['source_conditions']} -> {r['target_condition']} | {r['error']}"
            )

    print("-" * 100)
    print(f"Summary CSV:             {summary_csv_path}")
    print(f"Summary JSON:            {summary_json_path}")
    print(f"Total time:              {format_seconds(total_time)}")
    print("=" * 100 + "\n")


# ============================================================
# Ablation / compatibility runners
# ============================================================
def apply_config_overrides_for_ablation(
    config: Config,
    overrides: Optional[Dict[str, Any]],
) -> Config:
    new_config = copy.deepcopy(config)

    if overrides:
        for key, value in overrides.items():
            setattr(new_config, key, value)

    if bool(getattr(new_config, "FORCE_DISABLE_SUPCON", False)):
        setattr(new_config, "USE_SUPCON", False)

    if bool(getattr(new_config, "FORCE_DISABLE_DOMAIN_AUGMENT", False)):
        setattr(new_config, "USE_DOMAIN_AUGMENT", False)

    return new_config


def run_modality_ablation(
    config: Config,
    target_cond: Optional[str] = None,
    skip_failed_tasks: bool = True,
) -> List[Dict[str, Any]]:
    modalities = list(getattr(config, "MODALITY_ABLATIONS", [
        "modality_1_only",
        "modality_2_only",
        "both",
    ]))

    all_results: List[Dict[str, Any]] = []

    for modality in modalities:
        cfg = apply_config_overrides_for_ablation(
            config,
            {
                "ACTIVE_MODALITIES": modality,
                "EXPERIMENT_MODE": "ablation",
            },
        )

        results = run_leave_one_domain_out_experiments(
            cfg,
            modality,
            target_cond,
            None,
            skip_failed_tasks,
        )

        for r in results:
            r["ablation_type"] = "modality"
            r["ablation_name"] = modality

        all_results.extend(results)

    return all_results


def run_model_component_ablation(
    config: Config,
    active_modalities: str = "both",
    target_cond: Optional[str] = None,
    skip_failed_tasks: bool = True,
) -> List[Dict[str, Any]]:
    ablations = list(getattr(config, "MODEL_COMPONENT_ABLATIONS", [])) or [
        {"name": "full_model", "use_bimamba": True, "use_moe": True, "fusion_type": "gated"},
        {"name": "without_bimamba", "use_bimamba": False, "use_moe": True, "fusion_type": "gated"},
        {"name": "without_moe", "use_bimamba": True, "use_moe": False, "fusion_type": "gated"},
        {"name": "simple_fusion", "use_bimamba": True, "use_moe": True, "fusion_type": "average"},
    ]

    all_results: List[Dict[str, Any]] = []

    for item in ablations:
        name = str(item.get("name", "model_ablation"))

        cfg = apply_config_overrides_for_ablation(
            config,
            {
                "ACTIVE_MODALITIES": active_modalities,
                "USE_BIMAMBA": bool(item.get("use_bimamba", True)),
                "USE_MOE": bool(item.get("use_moe", True)),
                "FUSION_TYPE": str(item.get("fusion_type", "gated")),
                "USE_GATED_FUSION": str(item.get("fusion_type", "gated")) == "gated",
                "EXPERIMENT_MODE": "ablation",
            },
        )

        results = run_leave_one_domain_out_experiments(
            cfg,
            active_modalities,
            target_cond,
            None,
            skip_failed_tasks,
        )

        for r in results:
            r["ablation_type"] = "model_component"
            r["ablation_name"] = name

        all_results.extend(results)

    return all_results


def run_generalization_ablation(
    config: Config,
    active_modalities: str = "both",
    target_cond: Optional[str] = None,
    skip_failed_tasks: bool = True,
) -> List[Dict[str, Any]]:
    ablations = list(getattr(config, "GENERALIZATION_ABLATIONS", [])) or [
        {"name": "ce_only", "use_supcon": False, "use_domain_augment": False},
        {"name": "ce_supcon", "use_supcon": True, "use_domain_augment": False},
        {"name": "ce_light_augment", "use_supcon": False, "use_domain_augment": True},
        {"name": "ce_supcon_light_augment", "use_supcon": True, "use_domain_augment": True},
    ]

    all_results: List[Dict[str, Any]] = []

    for item in ablations:
        name = str(item.get("name", "generalization_ablation"))

        cfg = apply_config_overrides_for_ablation(
            config,
            {
                "ACTIVE_MODALITIES": active_modalities,
                "USE_SUPCON": bool(item.get("use_supcon", False)),
                "USE_DOMAIN_AUGMENT": bool(item.get("use_domain_augment", False)),
                "EXPERIMENT_MODE": "ablation",
            },
        )

        # 注意：这里不调用 apply_protocol_switches(..., "leave_one_domain_out")，
        # 避免消融开关被 LODO_USE_* 覆盖。
        setattr(cfg, "DOMAIN_TRANSFER_MODE", "ablation")

        results = run_leave_one_domain_out_experiments(
            cfg,
            active_modalities,
            target_cond,
            None,
            skip_failed_tasks,
        )

        for r in results:
            r["ablation_type"] = "generalization"
            r["ablation_name"] = name

        all_results.extend(results)

    return all_results


def run_ablation_experiments(
    config: Config,
    ablation_type: str = "all",
    active_modalities: str = "both",
    target_cond: Optional[str] = None,
    skip_failed_tasks: bool = True,
) -> List[Dict[str, Any]]:
    if ablation_type not in {"all", "modality", "model", "generalization"}:
        raise ValueError(
            f"ablation_type 必须是 all/modality/model/generalization 之一，但收到: {ablation_type}"
        )

    all_results: List[Dict[str, Any]] = []
    start = time.time()

    if ablation_type in {"all", "modality"}:
        all_results.extend(
            run_modality_ablation(
                config,
                target_cond,
                skip_failed_tasks,
            )
        )

    if ablation_type in {"all", "model"}:
        all_results.extend(
            run_model_component_ablation(
                config,
                active_modalities,
                target_cond,
                skip_failed_tasks,
            )
        )

    if ablation_type in {"all", "generalization"}:
        all_results.extend(
            run_generalization_ablation(
                config,
                active_modalities,
                target_cond,
                skip_failed_tasks,
            )
        )

    results_root = os.path.join(
        getattr(
            config,
            "DOMAIN_RESULTS_DIR",
            os.path.join(getattr(config, "RESULTS_DIR", "results"), "domain_transfer"),
        ),
        "ablation",
    )

    ensure_dir(results_root)

    summary_csv = os.path.join(results_root, f"ablation_{ablation_type}_summary.csv")
    summary_json = os.path.join(results_root, f"ablation_{ablation_type}_summary.json")

    save_csv(all_results, summary_csv)
    save_json(all_results, summary_json)

    print("\n" + "=" * 100)
    print("📊 消融实验完成")
    print(f"Ablation type: {ablation_type}")
    print(f"Total rows:    {len(all_results)}")
    print(f"Summary CSV:   {summary_csv}")
    print(f"Summary JSON:  {summary_json}")
    print(f"Total time:    {format_seconds(time.time() - start)}")
    print("=" * 100 + "\n")

    return all_results


def run_domain_transfer_experiments(
    config: Config,
    active_modalities: Optional[str] = None,
    source_cond: Optional[str] = None,
    target_cond: Optional[str] = None,
    skip_failed_tasks: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """
    兼容旧函数名。

    - source + target 同时给出：跑旧单源兼容实验；
    - 其他情况：跑正式 LODO。
    """
    if active_modalities is None:
        active_modalities = getattr(config, "ACTIVE_MODALITIES", "both")

    if source_cond is not None and target_cond is not None:
        source_conditions = [source_cond]

        setattr(config, "ACTIVE_MODALITIES", active_modalities)
        setattr(config, "EXPERIMENT_MODE", "single_source_to_target_compat")
        setattr(config, "DOMAIN_TRANSFER_MODE", "single_source_to_target_compat")
        apply_protocol_switches(config, "single_source_to_target_compat")

        trainer = CrossConditionTrainer(
            config=config,
            experiment_name="single_source_to_target_compat",
        )

        train_loader, val_loader, test_loader, domain_val_loaders = get_multi_source_to_target_dataloaders(
            config=config,
            source_conditions=source_conditions,
            target_condition=target_cond,
            return_domain_val_loaders=True,
        )

        result = trainer.train_and_evaluate(
            task_name=f"single_source_{source_cond}_to_{target_cond}",
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            active_modalities=active_modalities,
            source_conditions=source_conditions,
            target_condition=target_cond,
            experiment_mode="single_source_to_target_compat",
            domain_val_loaders=domain_val_loaders,
        )

        result["status"] = "success"
        result["error"] = ""

        return [result]

    return run_leave_one_domain_out_experiments(
        config=config,
        active_modalities=active_modalities,
        target_cond=target_cond,
        source_conditions=None,
        skip_failed_tasks=skip_failed_tasks,
    )


# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="PU 四工况多工况 / 跨工况 / 消融实验训练脚本"
    )

    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["mixed_condition", "leave_one_domain_out", "lodo", "ablation", "single_source"],
        help=(
            "实验模式。"
            "mixed_condition=实验1；"
            "leave_one_domain_out/lodo=实验2；"
            "ablation=消融；"
            "single_source=旧单源兼容。"
        ),
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help=(
            "实验 1 指定单个留一轴承折，使用 1-based 编号（1~5）。"
            "不指定时默认运行全部五折。"
        ),
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="single_source 模式使用的源工况。",
    )

    parser.add_argument(
        "--sources",
        type=str,
        default=None,
        help="LODO 显式 sources，用逗号或 + 分隔；必须仍是 3 个源工况。",
    )

    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="目标工况。LODO 下指定则只跑该 target。",
    )

    parser.add_argument(
        "--modality",
        type=str,
        default=None,
        choices=["both", "modality_1_only", "modality_2_only"],
        help="使用的模态。默认读取 config.ACTIVE_MODALITIES。",
    )

    parser.add_argument(
        "--ablation-type",
        type=str,
        default="all",
        choices=["all", "modality", "model", "generalization"],
        help="消融类型，仅 --mode ablation 时使用。",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="覆盖 config.TOTAL_EPOCHS。",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="覆盖 config.PATIENCE。",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖 DATA_SPLIT_SEED 和 MODEL_SEED。",
    )

    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="任务失败后记录并继续。正式实验不建议开启。",
    )

    parser.add_argument(
        "--no-skip-failed",
        action="store_true",
        help="任务失败后直接中断。",
    )

    parser.add_argument(
        "--no-supcon",
        action="store_true",
        help="临时关闭 SupCon。",
    )

    parser.add_argument(
        "--no-domain-augment",
        action="store_true",
        help="临时关闭轻量工况扰动增强。",
    )

    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="只打印任务列表，不训练。",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config()

    if args.epochs is not None:
        setattr(config, "TOTAL_EPOCHS", int(args.epochs))

    if args.patience is not None:
        setattr(config, "PATIENCE", int(args.patience))

    if args.seed is not None:
        setattr(config, "DATA_SPLIT_SEED", int(args.seed))
        setattr(config, "MODEL_SEED", int(args.seed))

    if args.no_supcon:
        setattr(config, "FORCE_DISABLE_SUPCON", True)

    if args.no_domain_augment:
        setattr(config, "FORCE_DISABLE_DOMAIN_AUGMENT", True)

    seed = int(getattr(config, "MODEL_SEED", getattr(config, "DATA_SPLIT_SEED", 42)))
    set_seed(seed)

    active_modalities = (
        args.modality
        if args.modality is not None
        else getattr(config, "ACTIVE_MODALITIES", "both")
    )
    setattr(config, "ACTIVE_MODALITIES", active_modalities)

    mode = (
        args.mode
        if args.mode is not None
        else getattr(config, "EXPERIMENT_MODE", "leave_one_domain_out")
    )

    if mode == "lodo":
        mode = "leave_one_domain_out"

    setattr(config, "EXPERIMENT_MODE", mode)

    if mode in {"mixed_condition", "leave_one_domain_out", "single_source"}:
        setattr(
            config,
            "DOMAIN_TRANSFER_MODE",
            "single_source_to_target_compat" if mode == "single_source" else mode,
        )
        apply_protocol_switches(config, mode)

    skip_failed_tasks = resolve_skip_failed_tasks(config, args=args)
    source_conditions = parse_condition_list(args.sources)

    print("\n" + "=" * 100)
    print("🌍 PU 四工况多工况 / 跨工况 / 消融实验")
    print("-" * 100)
    print(f"Mode:                 {mode}")
    print(f"Seed:                 {seed}")
    print(f"Active modalities:    {active_modalities}")
    print(f"Total epochs:         {getattr(config, 'TOTAL_EPOCHS', 'N/A')}")
    print(f"Patience:             {getattr(config, 'PATIENCE', 'N/A')}")
    print(f"Use SupCon:           {getattr(config, 'USE_SUPCON', 'N/A')}")
    print(f"Use domain augment:   {getattr(config, 'USE_DOMAIN_AUGMENT', 'N/A')}")

    if mode == "mixed_condition":
        print("Protocol guard:       Experiment 1 requires 4 conditions + strict leave-one-bearing-out")
    elif mode == "leave_one_domain_out":
        print("Protocol guard:       Experiment 2 requires strict 3-source -> 1-target LODO")

    print(f"Skip failed tasks:    {skip_failed_tasks}")
    print(f"Data dir:             {getattr(config, 'DATA_DIR', 'N/A')}")
    print(f"Checkpoint dir:       {getattr(config, 'CHECKPOINT_DIR', 'N/A')}")
    print(f"Results dir:          {getattr(config, 'RESULTS_DIR', 'N/A')}")
    print("=" * 100)

    preview_domain_conditions(config)

    if mode == "mixed_condition":
        validate_leave_one_bearing_out_config(config)
        num_folds = int(getattr(config, "LOBO_NUM_FOLDS", 5))

        if args.fold is not None:
            if args.fold < 1 or args.fold > num_folds:
                raise ValueError(
                    f"--fold 必须在 [1, {num_folds}]，但收到: {args.fold}"
                )
            requested_fold_indices = [args.fold - 1]
        else:
            requested_fold_indices = list(range(num_folds))

        print("\n即将运行：实验 1 四工况混合 + 三分类 + 留一轴承交叉验证。")
        print(f"Requested folds: {[idx + 1 for idx in requested_fold_indices]}")
        for idx in requested_fold_indices:
            fold_config = clone_config_with_lobo_fold(config, idx)
            assignment = get_lobo_fold_assignment(fold_config)
            print(
                f"  Fold {assignment['fold_number']}: "
                f"train={assignment['train_bearings']} | "
                f"val={assignment['val_bearings']} | "
                f"test={assignment['test_bearings']}"
            )

        if args.preview_only:
            print("\n✅ preview-only 模式：只打印任务列表，不启动训练。")
            return

        run_mixed_condition_experiment(
            config=config,
            active_modalities=active_modalities,
            fold_index=None if args.fold is None else args.fold - 1,
            skip_failed_tasks=skip_failed_tasks,
        )
        return

    if mode == "leave_one_domain_out":
        tasks = build_lodo_tasks(
            config=config,
            target_cond=args.target,
            source_conditions=source_conditions,
        )

        print("\n即将运行的 LODO 任务:")
        for idx, task in enumerate(tasks, start=1):
            print(f"  {idx:02d}: {' + '.join(task['sources'])} -> {task['target']}")

        print(f"\n总任务数: {len(tasks)}")

        if args.preview_only:
            print("\n✅ preview-only 模式：只打印任务列表，不启动训练。")
            return

        run_leave_one_domain_out_experiments(
            config=config,
            active_modalities=active_modalities,
            target_cond=args.target,
            source_conditions=source_conditions,
            skip_failed_tasks=skip_failed_tasks,
        )
        return

    if mode == "single_source":
        if args.source is None or args.target is None:
            raise ValueError("single_source 模式必须同时指定 --source 和 --target。")

        print("\n即将运行：兼容旧版单源 -> 单目标实验。")
        print(f"  {args.source} -> {args.target}")

        if args.preview_only:
            print("\n✅ preview-only 模式：只打印任务列表，不启动训练。")
            return

        run_domain_transfer_experiments(
            config=config,
            active_modalities=active_modalities,
            source_cond=args.source,
            target_cond=args.target,
            skip_failed_tasks=skip_failed_tasks,
        )
        return

    if mode == "ablation":
        print("\n即将运行：消融实验。")
        print(f"Ablation type: {args.ablation_type}")
        print("消融实验默认基于 leave-one-domain-out 协议。")

        if args.preview_only:
            print("\n✅ preview-only 模式：只打印任务列表，不启动训练。")
            return

        run_ablation_experiments(
            config=config,
            ablation_type=args.ablation_type,
            active_modalities=active_modalities,
            target_cond=args.target,
            skip_failed_tasks=skip_failed_tasks,
        )
        return

    raise ValueError(f"未知 mode={mode}")


if __name__ == "__main__":
    main()