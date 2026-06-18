"""
BJTU             

    : Validation Macro-F1        Validation Loss       
  : Accuracy, Macro P/R/F1,     ,      ,    (WC1-WC9)  ,      
"""

import os
import sys
import time
import json
import random
from typing import Optional, Tuple, Dict, Any
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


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
from code.model.loss import JointLoss
from code.utils.config_bjtu import BJTUConfig
from code.utils.dataloader_bjtu import get_dataloaders_bjtu


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================================================================
#       
# ================================================================

def compute_metrics(all_labels, all_preds, all_probs=None, num_classes=None):
    """
             
    """
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    if num_classes is None:
        num_classes = len(np.unique(np.concatenate([all_labels, all_preds])))

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_precision": precision_score(all_labels, all_preds, average="macro", zero_division=0),
        "macro_recall": recall_score(all_labels, all_preds, average="macro", zero_division=0),
        "macro_f1": f1_score(all_labels, all_preds, average="macro", zero_division=0),
    }

    #      
    per_class = {}
    for c in range(num_classes):
        mask_true = all_labels == c
        mask_pred = all_preds == c
        tp = np.sum(mask_true & mask_pred)
        fp = np.sum((~mask_true) & mask_pred)
        fn = np.sum(mask_true & (~mask_pred))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1, "support": int(np.sum(mask_true))}

    metrics["per_class"] = per_class

    #     
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    metrics["confusion_matrix"] = cm.tolist()

    return metrics


def compute_record_level_accuracy(index_map, all_probs, all_labels):
    """
             10    20        softmax                  
    """
    #        
    record_preds = defaultdict(list)
    record_labels = {}

    for i, entry in enumerate(index_map):
        fpath = entry["file_path"]
        record_preds[fpath].append(all_probs[i])
        record_labels[fpath] = all_labels[i]

    correct = 0
    total = 0
    record_results = {}

    for fpath, probs_list in record_preds.items():
        avg_prob = np.mean(probs_list, axis=0)
        pred = np.argmax(avg_prob)
        true_label = record_labels[fpath]
        correct += (pred == true_label)
        total += 1
        record_results[os.path.basename(fpath)] = {
            "true": int(true_label),
            "pred": int(pred),
            "correct": bool(pred == true_label),
        }

    return correct / total if total > 0 else 0.0, record_results


def compute_group_metrics(index_map, all_labels, all_preds):
    """
      group_id           
    """
    group_labels = defaultdict(list)
    group_preds = defaultdict(list)

    for i, entry in enumerate(index_map):
        group = entry["group_id"]
        group_labels[group].append(all_labels[i])
        group_preds[group].append(all_preds[i])

    group_metrics = {}
    for group in sorted(group_labels.keys()):
        gl = np.array(group_labels[group])
        gp = np.array(group_preds[group])
        group_metrics[group] = {
            "accuracy": accuracy_score(gl, gp),
            "macro_f1": f1_score(gl, gp, average="macro", zero_division=0),
            "count": len(gl),
        }

    return group_metrics


# ================================================================
# BJTU Trainer
# ================================================================

class BJTUTrainer:
    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}

    def __init__(self, config=None):
        self.config = config if config is not None else BJTUConfig()

        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")
        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"ACTIVE_MODALITIES     {sorted(self.VALID_MODALITIES)}   : {self.active_modalities}"
            )

        device_name = getattr(self.config, "DEVICE", "cuda")
        self.device = torch.device(device_name if torch.cuda.is_available() else "cpu")

        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)

        alpha_balance = float(getattr(self.config, "MOE_BALANCE_ALPHA", 0.01))
        self.criterion = JointLoss(alpha_balance=alpha_balance).to(self.device)
        self.ce_loss = torch.nn.CrossEntropyLoss().to(self.device)

        self.best_val_macro_f1 = 0.0
        self.best_val_loss_at_best_f1 = float("inf")
        self.best_epoch = -1
        self.patience = int(getattr(self.config, "PATIENCE", 15))

        self.history = []

    # -----------------------------------------------------------
    # Batch preparation
    # -----------------------------------------------------------
    def _prepare_batch(self, modality_1, modality_2, labels):
        labels = labels.to(self.device, non_blocking=True)

        if self.active_modalities == "both":
            m1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            m2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None
        elif self.active_modalities == "modality_1_only":
            m1 = modality_1.to(self.device, non_blocking=True) if modality_1 is not None else None
            m2 = None
        elif self.active_modalities == "modality_2_only":
            m1 = None
            m2 = modality_2.to(self.device, non_blocking=True) if modality_2 is not None else None
        else:
            raise ValueError(f"   active_modalities={self.active_modalities}")

        return m1, m2, labels

    def _forward_model(self, m1, m2):
        outputs = self.model(m1, m2)
        if isinstance(outputs, tuple):
            logits = outputs[0]
            gate_probs = outputs[1] if len(outputs) > 1 else None
        else:
            logits = outputs
            gate_probs = None
        return logits, gate_probs

    # -----------------------------------------------------------
    # Training
    # -----------------------------------------------------------
    def train(self, train_loader, val_loader, save_path="checkpoints/best_bjtu_motor.pth"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        print("=" * 90)
        print("[!]    BJTU-RAO         (    )")
        print("-" * 90)
        print(f"   : {self.config.NUM_CLASSES}")
        print(f"  1: {getattr(self.config, 'MODALITY_1_NAME', 'Vib')} |   : {self.config.IN_CHANNELS_MODALITY_1}")
        print(f"  2: {getattr(self.config, 'MODALITY_2_NAME', 'Cur')} |   : {self.config.IN_CHANNELS_MODALITY_2}")
        print(f"Active modalities: {self.active_modalities}")
        print(f"Device: {self.device}")
        print(f"    : Macro-F1 (tie-breaker: Val Loss)")
        print("=" * 90)

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(getattr(self.config, "LEARNING_RATE", 1e-3)),
            weight_decay=float(getattr(self.config, "WEIGHT_DECAY", 1e-5)),
        )

        total_epochs = int(getattr(self.config, "TOTAL_EPOCHS", 200))
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs,
            eta_min=float(getattr(self.config, "ETA_MIN", 1e-6)),
        )

        grad_clip = float(getattr(self.config, "GRAD_CLIP_NORM", 1.0))
        patience_counter = 0

        for epoch in range(total_epochs):
            epoch_idx = epoch + 1
            train_start = time.time()

            train_loss, train_acc = self._train_one_epoch(train_loader, optimizer, grad_clip)
            scheduler.step()
            train_time = time.time() - train_start

            val_start = time.time()
            val_results = self.evaluate(val_loader)
            val_time = time.time() - val_start

            val_loss = val_results["loss"]
            val_acc = val_results["accuracy"]
            val_macro_f1 = val_results["macro_f1"]

            current_lr = optimizer.param_groups[0]["lr"]

            saved_flag = ""
            #      Macro-F1        Val Loss      
            is_better = False
            if val_macro_f1 > self.best_val_macro_f1:
                is_better = True
            elif val_macro_f1 == self.best_val_macro_f1 and val_loss < self.best_val_loss_at_best_f1:
                is_better = True

            if is_better:
                self.best_val_macro_f1 = val_macro_f1
                self.best_val_loss_at_best_f1 = val_loss
                self.best_epoch = epoch_idx
                patience_counter = 0

                self._save_checkpoint(
                    save_path=save_path, epoch=epoch_idx,
                    optimizer=optimizer, scheduler=scheduler,
                    val_loss=val_loss, val_macro_f1=val_macro_f1,
                )
                saved_flag = " [!] [Best Model Saved]"
            else:
                patience_counter += 1
                saved_flag = f" [...] [Patience: {patience_counter}/{self.patience}]"

            self.history.append({
                "epoch": epoch_idx, "lr": current_lr,
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
                "best_val_macro_f1": self.best_val_macro_f1,
            })

            print(
                f"Epoch {epoch_idx:03d}/{total_epochs:03d} | "
                f"LR: {current_lr:.6e} | "
                f"Train: loss={train_loss:.4f}, acc={train_acc:.2f}%, time={train_time:.1f}s || "
                f"Val: loss={val_loss:.4f}, acc={val_acc:.2f}%, macro_f1={val_macro_f1:.4f}, time={val_time:.1f}s"
                f"{saved_flag}"
            )

            if patience_counter >= self.patience:
                print(f"\n[!]          Macro-F1    {self.patience}      ")
                break

        print("\n" + "=" * 90)
        print("[!] BJTU     ")
        print(f"   Epoch: {self.best_epoch}")
        print(f"Best Val Macro-F1: {self.best_val_macro_f1:.6f}")
        print(f"Val Loss at Best: {self.best_val_loss_at_best_f1:.6f}")
        print(f"        : {save_path}")
        print("=" * 90)

    def _train_one_epoch(self, train_loader, optimizer, grad_clip=1.0):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            modality_1, modality_2, labels = batch
            m1, m2, labels = self._prepare_batch(modality_1, modality_2, labels)

            optimizer.zero_grad(set_to_none=True)

            logits, gate_probs = self._forward_model(m1, m2)

            if gate_probs is not None:
                loss_outputs = self.criterion(logits, labels, moe_gate_probs=gate_probs)
                loss = loss_outputs[0] if isinstance(loss_outputs, tuple) else loss_outputs
            else:
                loss = self.ce_loss(logits, labels)

            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)

            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = torch.argmax(logits.detach(), dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

        if total == 0:
            raise RuntimeError("      ")

        return total_loss / total, 100.0 * correct / total

    # -----------------------------------------------------------
    # Evaluation (returns full metrics dict)
    # -----------------------------------------------------------
    def evaluate(self, dataloader):
        """
                  loss, accuracy, macro_f1        
        """
        self.model.eval()

        total_loss = 0.0
        all_labels = []
        all_preds = []
        all_probs = []
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                modality_1, modality_2, labels = batch
                m1, m2, labels = self._prepare_batch(modality_1, modality_2, labels)

                logits, _ = self._forward_model(m1, m2)
                loss = self.ce_loss(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size

                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                lbls = labels.cpu().numpy()

                all_probs.append(probs)
                all_preds.append(preds)
                all_labels.append(lbls)
                total += batch_size

        if total == 0:
            raise RuntimeError("      ")

        all_probs = np.concatenate(all_probs, axis=0)
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        metrics = compute_metrics(all_labels, all_preds, all_probs, self.config.NUM_CLASSES)
        metrics["loss"] = total_loss / total

        return metrics

    def evaluate_full(self, dataloader, index_map):
        """
             +      +       
        """
        self.model.eval()

        total_loss = 0.0
        all_labels = []
        all_preds = []
        all_probs = []
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                modality_1, modality_2, labels = batch
                m1, m2, labels = self._prepare_batch(modality_1, modality_2, labels)

                logits, _ = self._forward_model(m1, m2)
                loss = self.ce_loss(logits, labels)

                batch_size = labels.size(0)
                total_loss += loss.item() * batch_size

                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                lbls = labels.cpu().numpy()

                all_probs.append(probs)
                all_preds.append(preds)
                all_labels.append(lbls)
                total += batch_size

        all_probs = np.concatenate(all_probs, axis=0)
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        results = compute_metrics(all_labels, all_preds, all_probs, self.config.NUM_CLASSES)
        results["loss"] = total_loss / total

        #          
        results["group_metrics"] = compute_group_metrics(index_map, all_labels, all_preds)

        #      
        record_acc, record_results = compute_record_level_accuracy(index_map, all_probs, all_labels)
        results["record_level_accuracy"] = record_acc
        results["record_results"] = record_results

        return results

    # -----------------------------------------------------------
    # Checkpoint
    # -----------------------------------------------------------
    def _save_checkpoint(self, save_path, epoch, optimizer, scheduler, val_loss, val_macro_f1):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "val_loss": float(val_loss),
            "val_macro_f1": float(val_macro_f1),
            "norm_stats": {
                "mean_vib": getattr(self.config, "NORM_MEAN_VIB", None),
                "std_vib": getattr(self.config, "NORM_STD_VIB", None),
                "mean_cur": getattr(self.config, "NORM_MEAN_CUR", None),
                "std_cur": getattr(self.config, "NORM_STD_CUR", None),
            },
            "config": {
                "num_classes": int(self.config.NUM_CLASSES),
                "sequence_length": int(self.config.SEQUENCE_LENGTH),
                "in_channels_modality_1": int(self.config.IN_CHANNELS_MODALITY_1),
                "in_channels_modality_2": int(self.config.IN_CHANNELS_MODALITY_2),
                "active_modalities": self.active_modalities,
                "class_map": getattr(self.config, "DATASET_CLASS_MAP", {}),
                "class_names": getattr(self.config, "CLASS_NAMES", {}),
            },
        }
        torch.save(checkpoint, save_path)

    def load_best_checkpoint(self, checkpoint_path):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"      checkpoint: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            #         
            if "norm_stats" in checkpoint and checkpoint["norm_stats"] is not None:
                ns = checkpoint["norm_stats"]
                if ns.get("mean_vib") is not None:
                    self.config.NORM_MEAN_VIB = ns["mean_vib"]
                    self.config.NORM_STD_VIB = ns["std_vib"]
                    self.config.NORM_MEAN_CUR = ns["mean_cur"]
                    self.config.NORM_STD_CUR = ns["std_cur"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"[OK]       BJTU   : {checkpoint_path}")


# ================================================================
# Main
# ================================================================

def main():
    seed = 42
    set_seed(seed)

    config = BJTUConfig()

    data_dir = getattr(config, "DATA_DIR_BJTU", "raw/bjtu")
    results_dir = getattr(config, "RESULTS_DIR", "results/bjtu")
    checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_save_path = os.path.join(checkpoint_dir, "best_bjtu_motor.pth")

    #    DataLoaders
    train_loader, val_loader, test_loader, norm_stats = get_dataloaders_bjtu(
        root_dir=data_dir,
        batch_size=getattr(config, "BATCH_SIZE", None),
        config=config,
        seed=seed,
    )

    #   
    trainer = BJTUTrainer(config=config)
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        save_path=model_save_path,
    )

    #      
    print("\n" + "=" * 90)
    print("[!]       Test Split     ")
    print("=" * 90)

    trainer.load_best_checkpoint(model_save_path)

    test_ds = test_loader.dataset
    test_results = trainer.evaluate_full(test_loader, test_ds.index_map)

    print(f"\n[!]       :")
    print(f"   Accuracy:        {test_results['accuracy']*100:.2f}%")
    print(f"   Macro Precision: {test_results['macro_precision']:.4f}")
    print(f"   Macro Recall:    {test_results['macro_recall']:.4f}")
    print(f"   Macro F1:        {test_results['macro_f1']:.4f}")
    print(f"   Loss:            {test_results['loss']:.4f}")
    print(f"       Accuracy:  {test_results['record_level_accuracy']*100:.2f}%")

    print(f"\n        :")
    for c in range(config.NUM_CLASSES):
        pc = test_results['per_class'][c]
        print(f"        {c} ({config.CLASS_NAMES.get(c, '?')}): "
              f"P={pc['precision']:.4f}, R={pc['recall']:.4f}, F1={pc['f1']:.4f}, "
              f"  ={pc['support']}")

    print(f"\n        :")
    for group, gm in test_results["group_metrics"].items():
        print(f"     {group}: Acc={gm['accuracy']*100:.2f}%, Macro-F1={gm['macro_f1']:.4f}, "
              f"   ={gm['count']}")

    print(f"\n       :")
    cm = test_results["confusion_matrix"]
    for row in cm:
        print(f"     {row}")

    #     
    results_path = os.path.join(results_dir, "test_results.json")
    serializable = {
        "accuracy": test_results["accuracy"],
        "macro_precision": test_results["macro_precision"],
        "macro_recall": test_results["macro_recall"],
        "macro_f1": test_results["macro_f1"],
        "loss": test_results["loss"],
        "record_level_accuracy": test_results["record_level_accuracy"],
        "confusion_matrix": test_results["confusion_matrix"],
        "per_class": {str(k): v for k, v in test_results["per_class"].items()},
        "group_metrics": test_results["group_metrics"],
        "record_results": test_results["record_results"],
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n[!]      : {results_path}")

    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()
