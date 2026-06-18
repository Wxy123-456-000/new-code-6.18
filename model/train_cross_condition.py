# 文件路径：code/model/train_cross_condition.py
"""
跨工况迁移实验：单源工况 → 单目标工况，有方向性。

协议：
  - 12 个有方向任务（4 工况 × 3 目标）
  - 源工况：每个轴承前 15 个文件 → train，后 5 个文件 → val
  - 目标工况：每个轴承全部 20 个文件 → test（严格隔离，不参与训练/验证/早停/模型选择）
  - 窗口：1024 长度 / 1024 步长（非重叠），每文件 10% 随机无放回采样
  - 报告：窗口级指标 + 文件级指标（多数投票），12 任务均值 ± 标准差，混淆矩阵
"""

import csv
import os
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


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

from code.model.train import (
    set_seed,
    ensure_dir,
    count_parameters,
    compute_macro_metrics,
    get_config_dict,
    get_fusion_type,
    unpack_model_output,
    BaselineTrainer,
)
from code.utils.config import Config
from code.utils.dataloader import get_cross_condition_dataloaders


# ============================================================
# 跨工况测试集评估（含文件路径，用于文件级多数投票）
# ============================================================
def evaluate_with_metadata(
    trainer: BaselineTrainer,
    dataloader,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, List[str]]:
    """
    对测试集进行评估，同时返回每条样本的文件路径。

    返回:
        metrics:       窗口级 macro 指标 dict
        y_true:        所有窗口的真实标签 (N,)
        y_pred:        所有窗口的预测标签 (N,)
        file_paths:    每条样本对应的文件路径列表 (长度 N)
    """
    trainer.model.eval()

    total_loss = 0.0
    total_samples = 0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_file_paths: List[str] = []

    with torch.no_grad():
        for batch in dataloader:
            # 测试集返回 6 项: (modality_1, modality_2, labels, domain, bearing, file_path)
            if len(batch) == 6:
                modality_1, modality_2, labels, _domain, _bearing, file_paths = batch
            elif len(batch) == 3:
                modality_1, modality_2, labels = batch
                file_paths = ["unknown"] * labels.size(0)
            else:
                raise ValueError(
                    f"测试 batch 预期 3 或 6 项，但收到 {len(batch)} 项。"
                )

            modality_1, modality_2, labels = trainer._prepare_batch(
                modality_1, modality_2, labels
            )

            model_output = trainer.model(modality_1, modality_2)
            logits, _ = unpack_model_output(model_output)
            loss = trainer._compute_eval_loss(logits=logits, labels=labels)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            predicted = torch.argmax(logits, dim=1)
            all_labels.extend(labels.detach().cpu().numpy().tolist())
            all_preds.extend(predicted.detach().cpu().numpy().tolist())

            # file_paths 可能是 tuple/list，需要展平
            if isinstance(file_paths, (list, tuple)):
                all_file_paths.extend(list(file_paths))
            else:
                all_file_paths.extend([file_paths] * batch_size)

    if total_samples == 0:
        raise RuntimeError("evaluate_with_metadata 收到空 dataloader。")

    y_true = np.array(all_labels, dtype=np.int64)
    y_pred = np.array(all_preds, dtype=np.int64)

    metrics = compute_macro_metrics(
        y_true=y_true,
        y_pred=y_pred,
        num_classes=int(getattr(trainer.config, "NUM_CLASSES", 3)),
    )
    metrics["loss"] = float(total_loss / total_samples)

    return metrics, y_true, y_pred, all_file_paths


# ============================================================
# 文件级评估（多数投票）
# ============================================================
def compute_file_level_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    file_paths: List[str],
    num_classes: int,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, Dict[str, List[int]]]:
    """
    对每个文件做多数投票，计算文件级指标。

    返回:
        metrics:      文件级 macro 指标 dict
        file_labels:  每个文件的真实标签 (M,)
        file_preds:   每个文件的多数投票预测标签 (M,)
        file_details: {file_path: [window_preds]} 每个文件的所有窗口预测
    """
    # 按文件聚合窗口预测
    file_window_preds: Dict[str, List[int]] = {}
    file_true_label: Dict[str, int] = {}

    for true_lbl, pred_lbl, fpath in zip(y_true, y_pred, file_paths):
        fpath = str(fpath)
        if fpath not in file_window_preds:
            file_window_preds[fpath] = []
            file_true_label[fpath] = int(true_lbl)
        file_window_preds[fpath].append(int(pred_lbl))

    if not file_window_preds:
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
        }, np.array([]), np.array([]), {}

    # 多数投票
    file_labels_list: List[int] = []
    file_preds_list: List[int] = []

    for fpath in sorted(file_window_preds.keys()):
        true_lbl = file_true_label[fpath]
        preds = file_window_preds[fpath]
        # 多数投票，平局时取频率最高的第一个
        counter = Counter(preds)
        majority_pred = counter.most_common(1)[0][0]
        file_labels_list.append(true_lbl)
        file_preds_list.append(majority_pred)

    file_labels_arr = np.array(file_labels_list, dtype=np.int64)
    file_preds_arr = np.array(file_preds_list, dtype=np.int64)

    metrics = compute_macro_metrics(
        y_true=file_labels_arr,
        y_pred=file_preds_arr,
        num_classes=num_classes,
    )

    return metrics, file_labels_arr, file_preds_arr, file_window_preds


# ============================================================
# 混淆矩阵
# ============================================================
def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """计算混淆矩阵 (num_classes × num_classes)。"""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def format_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[Dict[int, str]] = None,
) -> str:
    """将混淆矩阵格式化为可打印的字符串。"""
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = {i: f"Class_{i}" for i in range(num_classes)}

    lines = []
    header = "            " + " ".join(
        f"{class_names.get(j, str(j)):>8s}" for j in range(num_classes)
    )
    lines.append(header)
    lines.append("  True\\Pred " + "-" * (9 * num_classes))

    for i in range(num_classes):
        row = f"  {class_names.get(i, str(i)):>8s}  "
        row += " ".join(f"{cm[i, j]:>8d}" for j in range(num_classes))
        lines.append(row)

    return "\n".join(lines)


# ============================================================
# 单任务训练 + 评估
# ============================================================
def run_single_transfer_task(
    config: Config,
    data_dir: str,
    source_condition: str,
    target_condition: str,
    checkpoint_dir: str,
    results_dir: str,
) -> Dict:
    """
    执行单个跨工况迁移任务：训练 → 测试评估。

    返回包含各项指标的 dict。
    """
    task_name = f"{source_condition}_to_{target_condition}"
    print("\n" + "=" * 100)
    print(f"*** Cross-Condition Transfer Task: {task_name} ***")
    print("=" * 100)

    # ---------- 1. 构建 DataLoader ----------
    train_loader, val_loader, test_loader = get_cross_condition_dataloaders(
        config=config,
        root_dir=data_dir,
        source_condition=source_condition,
        target_condition=target_condition,
    )

    # ---------- 2. 训练 ----------
    model_save_path = os.path.join(checkpoint_dir, f"{task_name}.pth")

    trainer = BaselineTrainer(config=config)

    start_time = time.time()
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_path=model_save_path,
    )
    train_time = time.time() - start_time

    # ---------- 3. 加载最佳模型 ----------
    trainer.load_checkpoint(model_save_path)

    # ---------- 4. 目标工况测试 ----------
    print("\n" + "=" * 100)
    print(f"*** Target Test Evaluation: {task_name} ***")
    print("=" * 100)

    test_start = time.time()
    window_metrics, y_true_win, y_pred_win, file_paths = evaluate_with_metadata(
        trainer=trainer,
        dataloader=test_loader,
    )
    test_time = time.time() - test_start

    num_classes = int(getattr(config, "NUM_CLASSES", 3))

    # 窗口级混淆矩阵
    cm_window = compute_confusion_matrix(y_true_win, y_pred_win, num_classes)

    # 文件级评估
    file_metrics, y_true_file, y_pred_file, file_details = compute_file_level_metrics(
        y_true=y_true_win,
        y_pred=y_pred_win,
        file_paths=file_paths,
        num_classes=num_classes,
    )
    cm_file = compute_confusion_matrix(y_true_file, y_pred_file, num_classes)

    # ---------- 5. 输出本任务结果 ----------
    class_names = {
        int(k): str(v)
        for k, v in getattr(config, "CLASS_NAMES", {}).items()
    }

    print(f"\n--- Window-Level Metrics ({task_name}) ---")
    print(f"  Accuracy:   {window_metrics['accuracy']:.2f}%")
    print(f"  Precision:  {window_metrics['precision']:.2f}%")
    print(f"  Recall:     {window_metrics['recall']:.2f}%")
    print(f"  F1-score:   {window_metrics['f1']:.2f}%")
    print(f"  Test Loss:  {window_metrics.get('loss', float('nan')):.6f}")
    print(f"\n  Window-Level Confusion Matrix:")
    print(format_confusion_matrix(cm_window, class_names))

    print(f"\n--- File-Level Metrics ({task_name}) ---")
    print(f"  Num files:  {len(file_details)}")
    print(f"  Accuracy:   {file_metrics['accuracy']:.2f}%")
    print(f"  Precision:  {file_metrics['precision']:.2f}%")
    print(f"  Recall:     {file_metrics['recall']:.2f}%")
    print(f"  F1-score:   {file_metrics['f1']:.2f}%")
    print(f"\n  File-Level Confusion Matrix:")
    print(format_confusion_matrix(cm_file, class_names))

    # ---------- 6. 汇总 ----------
    result = {
        "task": task_name,
        "source": source_condition,
        "target": target_condition,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "train_time_s": round(train_time, 1),
        "test_time_s": round(test_time, 1),
        # 窗口级
        "window_accuracy": round(window_metrics["accuracy"], 2),
        "window_precision": round(window_metrics["precision"], 2),
        "window_recall": round(window_metrics["recall"], 2),
        "window_f1": round(window_metrics["f1"], 2),
        "window_loss": round(window_metrics.get("loss", float("nan")), 6),
        # 文件级
        "file_accuracy": round(file_metrics["accuracy"], 2),
        "file_precision": round(file_metrics["precision"], 2),
        "file_recall": round(file_metrics["recall"], 2),
        "file_f1": round(file_metrics["f1"], 2),
        "num_test_files": len(file_details),
        # 混淆矩阵
        "cm_window": cm_window.tolist(),
        "cm_file": cm_file.tolist(),
    }

    return result


# ============================================================
# 汇总报告
# ============================================================
def print_summary_report(results: List[Dict]) -> None:
    """打印 12 任务的均值 ± 标准差。"""
    if not results:
        print("\n[WARN] 没有可汇总的结果。")
        return

    print("\n" + "=" * 100)
    print("*** Cross-Condition Transfer Summary: All 12 Tasks ***")
    print("=" * 100)

    # 按任务打印概览
    print(f"\n{'Task':<36s} {'Win Acc':>8s} {'Win F1':>8s} {'File Acc':>8s} {'File F1':>8s}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['task']:<36s} "
            f"{r['window_accuracy']:>7.2f}% "
            f"{r['window_f1']:>7.2f}% "
            f"{r['file_accuracy']:>7.2f}% "
            f"{r['file_f1']:>7.2f}%"
        )

    # 提取数值
    keys = [
        "window_accuracy", "window_precision", "window_recall", "window_f1",
        "file_accuracy", "file_precision", "file_recall", "file_f1",
    ]
    labels = [
        "Window Accuracy", "Window Precision", "Window Recall", "Window F1",
        "File Accuracy", "File Precision", "File Recall", "File F1",
    ]

    print("\n--- Mean ± Std (12 tasks) ---")
    print(f"{'Metric':<22s} {'Mean':>8s} {'Std':>8s} {'Min':>8s} {'Max':>8s}")
    print("-" * 56)

    summary_stats = {}
    for key, label in zip(keys, labels):
        values = [r[key] for r in results]
        mean_val = np.mean(values)
        std_val = np.std(values, ddof=1)
        min_val = np.min(values)
        max_val = np.max(values)
        summary_stats[key] = {
            "mean": round(float(mean_val), 2),
            "std": round(float(std_val), 2),
            "min": round(float(min_val), 2),
            "max": round(float(max_val), 2),
        }
        print(
            f"{label:<22s} {mean_val:>7.2f}% {std_val:>7.2f}% "
            f"{min_val:>7.2f}% {max_val:>7.2f}%"
        )

    # 训练时间
    train_times = [r["train_time_s"] for r in results]
    print(f"\n{'Train Time':<22s} {np.mean(train_times):>7.1f}s {np.std(train_times, ddof=1):>7.1f}s")

    print("=" * 100)


def save_results_csv(results: List[Dict], results_dir: str) -> None:
    """保存逐任务结果到 CSV。"""
    ensure_dir(results_dir)

    csv_path = os.path.join(results_dir, "cross_condition_per_task.csv")
    fieldnames = [
        "task", "source", "target",
        "train_samples", "val_samples", "test_samples",
        "train_time_s", "test_time_s",
        "window_accuracy", "window_precision", "window_recall", "window_f1", "window_loss",
        "file_accuracy", "file_precision", "file_recall", "file_f1", "num_test_files",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\n[SAVED] Per-task results: {csv_path}")


# ============================================================
# 主入口
# ============================================================
def main() -> None:
    config = Config()

    if hasattr(config, "validate") and callable(getattr(config, "validate")):
        config.validate()

    seed = int(getattr(config, "DATA_SPLIT_SEED", 42))
    set_seed(seed)

    data_dir = getattr(config, "DATA_DIR", "data/raw/paderborn")
    conditions = list(getattr(config, "DOMAIN_CONDITIONS", []))
    if len(conditions) < 2:
        raise ValueError("跨工况迁移至少需要 2 种工况。")

    checkpoint_dir = os.path.join(
        getattr(config, "CHECKPOINT_DIR", "checkpoints"),
        "cross_condition",
    )
    results_dir = os.path.join("results", "cross_condition")
    ensure_dir(checkpoint_dir)
    ensure_dir(results_dir)

    # 生成 12 个有方向任务
    tasks = [
        (src, tgt)
        for src in conditions
        for tgt in conditions
        if src != tgt
    ]

    print("\n" + "=" * 100)
    print("*** Cross-Condition Transfer Experiment ***")
    print("=" * 100)
    print(f"Data dir:           {data_dir}")
    print(f"Conditions:         {conditions}")
    print(f"Total tasks:        {len(tasks)}")
    print(f"Window length:      {getattr(config, 'CROSS_CONDITION_WINDOW_LENGTH', 1024)}")
    print(f"Window stride:      {getattr(config, 'CROSS_CONDITION_WINDOW_STRIDE', 1024)}")
    print(f"Sampling ratio:     {getattr(config, 'CROSS_CONDITION_SAMPLING_RATIO', 0.10)}")
    print(f"Source train files: {getattr(config, 'CROSS_CONDITION_SOURCE_TRAIN_FILES', 15)}")
    print(f"Source val files:   {getattr(config, 'CROSS_CONDITION_SOURCE_VAL_FILES', 5)}")
    print(f"Target test files:  {getattr(config, 'CROSS_CONDITION_TARGET_TEST_FILES', 20)}")
    print(f"Batch size:         {getattr(config, 'BATCH_SIZE', 64)}")
    print(f"Epochs:             {getattr(config, 'TOTAL_EPOCHS', 180)}")
    print(f"Checkpoint dir:     {checkpoint_dir}")
    print(f"Results dir:        {results_dir}")
    print("=" * 100)

    # 按顺序执行所有任务
    all_results: List[Dict] = []

    for task_idx, (source_cond, target_cond) in enumerate(tasks, 1):
        print(f"\n{'#' * 100}")
        print(f"### Task {task_idx}/{len(tasks)}: {source_cond} -> {target_cond}")
        print(f"{'#' * 100}")

        # 每个任务使用全新随机种子 + 偏移，确保训练独立
        task_seed = seed + task_idx * 10007
        set_seed(task_seed)

        result = run_single_transfer_task(
            config=config,
            data_dir=data_dir,
            source_condition=source_cond,
            target_condition=target_cond,
            checkpoint_dir=checkpoint_dir,
            results_dir=results_dir,
        )
        all_results.append(result)

    # ---------- 汇总 ----------
    print_summary_report(all_results)
    save_results_csv(all_results, results_dir)

    print("\n*** Cross-Condition Transfer Experiment Complete ***")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()
