import os
import sys
import argparse
import logging
from typing import Dict, Optional, Tuple, List

import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager


# ============================================================
# Matplotlib font config
# ============================================================
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

available_fonts = {f.name for f in font_manager.fontManager.ttflist}
if "Times New Roman" in available_fonts:
    plt.rcParams["font.family"] = "Times New Roman"
else:
    plt.rcParams["font.family"] = "DejaVu Serif"

plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 11
plt.rcParams["ytick.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 11
plt.rcParams["figure.dpi"] = 300
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    """
    Ensure project root is in sys.path so that commands like:
        python -m code.model.analyze_moe
    can correctly import modules under code/.
    """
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

from code.utils.config import Config
from code.model.core_model import DualModalFaultDiagnosis
from code.utils.dataloader import get_dataloaders


# ============================================================
# Utility functions
# ============================================================
def _list_existing_checkpoints(checkpoint_dir: str) -> List[str]:
    """
    List available .pth/.pt checkpoints under checkpoint_dir.
    """
    if not os.path.isdir(checkpoint_dir):
        return []

    files = []
    for name in os.listdir(checkpoint_dir):
        if name.endswith((".pth", ".pt")):
            files.append(os.path.join(checkpoint_dir, name))
    return sorted(files)


def resolve_checkpoint_path(config: Config, checkpoint_arg: Optional[str] = None) -> str:
    """
    Resolve model checkpoint path.

    Priority:
    1. User specified --checkpoint
    2. Config attributes if available
    3. Common checkpoint filenames
    4. First available .pth/.pt file in checkpoint directory
    """
    checkpoint_dir = getattr(config, "CHECKPOINT_DIR", "checkpoints")

    if checkpoint_arg is not None and checkpoint_arg.strip() != "":
        checkpoint_arg = checkpoint_arg.strip()
        if os.path.isfile(checkpoint_arg):
            return checkpoint_arg

        if not os.path.isabs(checkpoint_arg):
            candidate = os.path.join(checkpoint_dir, checkpoint_arg)
            if os.path.isfile(candidate):
                return candidate

        raise FileNotFoundError(
            f"❌ 指定的模型权重不存在: {checkpoint_arg}\n"
            f"请检查路径，或使用例如：--checkpoint checkpoints/best_pu_paper_protocol.pth"
        )

    config_candidates = []
    for attr in [
        "BEST_MODEL_PATH",
        "MODEL_PATH",
        "CHECKPOINT_PATH",
        "BEST_CHECKPOINT_PATH",
    ]:
        value = getattr(config, attr, None)
        if isinstance(value, str) and value.strip() != "":
            config_candidates.append(value)

    filename_candidates = [
        "best_pu_paper_protocol.pth",
        "best_model.pth",
        "best_baseline.pth",
        "best.pth",
        "last.pth",
        "checkpoint.pth",
    ]

    candidates = []

    for path in config_candidates:
        candidates.append(path)
        if not os.path.isabs(path):
            candidates.append(os.path.join(checkpoint_dir, path))

    for filename in filename_candidates:
        candidates.append(os.path.join(checkpoint_dir, filename))

    for path in candidates:
        if os.path.isfile(path):
            print(f"✅ 自动找到模型权重: {path}")
            return path

    existing = _list_existing_checkpoints(checkpoint_dir)
    if len(existing) > 0:
        print("⚠️ 未找到默认命名权重，将使用 checkpoints 目录下第一个可用权重文件：")
        print(f"   {existing[0]}")
        return existing[0]

    raise FileNotFoundError(
        "❌ 没有找到可用模型权重文件。\n"
        f"当前检查目录: {checkpoint_dir}\n"
        "已尝试常见文件名：\n"
        "  - best_pu_paper_protocol.pth\n"
        "  - best_model.pth\n"
        "  - best_baseline.pth\n"
        "  - best.pth\n"
        "  - last.pth\n"
        "  - checkpoint.pth\n\n"
        "你可以先运行：\n"
        "  ls checkpoints/\n\n"
        "然后指定实际存在的权重，例如：\n"
        "  python -m code.model.analyze_moe --checkpoint checkpoints/best_pu_paper_protocol.pth"
    )


def safe_numpy_concat(arrays: List[np.ndarray], empty_shape: Tuple[int, int] = (0, 0)) -> np.ndarray:
    if len(arrays) == 0:
        return np.empty(empty_shape)
    return np.concatenate(arrays, axis=0)


# ============================================================
# MoE Analyzer
# ============================================================
class MoEAnalyzer:
    VALID_MASK_MODES = {"none", "mask_mod1", "mask_mod2"}

    def __init__(self, model_path: str, config: Optional[Config] = None):
        self.config = config if config is not None else Config()
        self.device = torch.device(self.config.DEVICE if torch.cuda.is_available() else "cpu")
        self.model = DualModalFaultDiagnosis(config=self.config).to(self.device)
        self.active_modalities = getattr(self.config, "ACTIVE_MODALITIES", "both")

        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"❌ 找不到模型权重文件: {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)

        if missing_keys:
            print("⚠️ 加载权重时存在 missing keys:")
            for key in missing_keys:
                print(f"   - {key}")

        if unexpected_keys:
            print("⚠️ 加载权重时存在 unexpected keys:")
            for key in unexpected_keys:
                print(f"   - {key}")

        self.model.eval()
        print(f"✅ 模型权重加载完成: {model_path}")

    def _prepare_batch(self, batch, mask_mode: str):
        if len(batch) != 3:
            raise ValueError("每个 batch 必须返回 (modality_1, modality_2, labels)")

        modality_1, modality_2, labels = batch

        if mask_mode == "mask_mod2" and modality_2 is not None:
            modality_2 = torch.zeros_like(modality_2)

        if mask_mode == "mask_mod1" and modality_1 is not None:
            modality_1 = torch.zeros_like(modality_1)

        if modality_1 is not None:
            modality_1 = modality_1.to(self.device)

        if modality_2 is not None:
            modality_2 = modality_2.to(self.device)

        labels = labels.to(self.device)

        return modality_1, modality_2, labels

    def extract_moe_stats(self, dataloader, mask_mode: str = "none"):
        """
        Extract MoE gate probabilities, gate entropy, and prediction correctness.

        mask_mode:
            none      : use both modalities
            mask_mod1 : mask modality_1 as zeros
            mask_mod2 : mask modality_2 as zeros
        """
        if mask_mode not in self.VALID_MASK_MODES:
            raise ValueError(f"mask_mode 必须是 {self.VALID_MASK_MODES}")

        all_gate_probs = []
        all_entropies = []
        all_status = []

        if not hasattr(self.model, "moe") or self.model.moe is None:
            print("⚠️ 当前模型没有 self.model.moe，可能未启用 MoE，返回空结果")
            return np.empty((0, 0)), np.empty((0,)), np.empty((0,), dtype=str)

        def hook_fn(module, inputs, output):
            """
            Expected MoE output:
                output = (moe_features, gate_probs, ...)
            or:
                output = (moe_features, gate_probs)
            gate_probs shape may be:
                [B, E]
                [B, tokens, E]
            """
            if output is None:
                return

            gate_probs = None

            if isinstance(output, tuple) and len(output) > 1:
                candidate = output[1]
                if isinstance(candidate, torch.Tensor):
                    gate_probs = candidate

            if gate_probs is None and hasattr(module, "last_gate_probs"):
                candidate = getattr(module, "last_gate_probs")
                if isinstance(candidate, torch.Tensor):
                    gate_probs = candidate

            if gate_probs is None:
                return

            gate_probs = gate_probs.detach().cpu()

            if gate_probs.dim() == 1:
                gate_probs = gate_probs.unsqueeze(0)

            if gate_probs.dim() == 2:
                gate_probs_mean = gate_probs
            elif gate_probs.dim() == 3:
                gate_probs_mean = gate_probs.mean(dim=1)
            else:
                gate_probs_mean = gate_probs.reshape(gate_probs.shape[0], -1, gate_probs.shape[-1]).mean(dim=1)

            all_gate_probs.append(gate_probs_mean.numpy())

            entropy = -torch.sum(gate_probs_mean * torch.log(gate_probs_mean + 1e-8), dim=-1)
            all_entropies.extend(entropy.numpy())

        hook_handle = self.model.moe.register_forward_hook(hook_fn)

        try:
            with torch.no_grad():
                for batch in dataloader:
                    modality_1, modality_2, labels = self._prepare_batch(batch, mask_mode)

                    outputs = self.model(modality_1, modality_2)
                    logits = outputs[0] if isinstance(outputs, tuple) else outputs

                    preds = torch.argmax(logits, dim=1)
                    correct_mask = (preds == labels).detach().cpu().numpy()
                    all_status.extend(["Correct" if c else "Error" for c in correct_mask])

        finally:
            hook_handle.remove()

        gate_probs_mat = safe_numpy_concat(all_gate_probs, empty_shape=(0, 0))
        entropies = np.array(all_entropies)
        status = np.array(all_status, dtype=str)

        min_len = min(len(gate_probs_mat), len(entropies), len(status))
        if min_len == 0:
            print("⚠️ 未捕获到 MoE gate_probs，可能 MoE forward 没有返回 gate_probs")
            return np.empty((0, 0)), np.empty((0,)), np.empty((0,), dtype=str)

        gate_probs_mat = gate_probs_mat[:min_len]
        entropies = entropies[:min_len]
        status = status[:min_len]

        return gate_probs_mat, entropies, status

    def save_raw_results(
        self,
        probs_dict: Dict[str, np.ndarray],
        entropy_dict: Dict[str, np.ndarray],
        status_dict: Dict[str, np.ndarray],
        save_dir: str = "code/results",
    ) -> None:
        os.makedirs(save_dir, exist_ok=True)

        for mode, probs in probs_dict.items():
            safe_name = mode.replace(" ", "_").replace("&", "and").replace("/", "_")
            if probs.size > 0:
                np.save(os.path.join(save_dir, f"moe_gate_probs_{safe_name}.npy"), probs)

        rows = []
        for mode in entropy_dict:
            entropy_arr = entropy_dict[mode]
            status_arr = status_dict.get(mode, np.empty((0,), dtype=str))

            for idx, (ent, stat) in enumerate(zip(entropy_arr, status_arr)):
                rows.append(
                    {
                        "Input Mode": mode,
                        "Sample Index": idx,
                        "Gating Entropy": float(ent),
                        "Status": stat,
                    }
                )

        if rows:
            df = pd.DataFrame(rows)
            csv_path = os.path.join(save_dir, "moe_entropy_status.csv")
            df.to_csv(csv_path, index=False)
            print(f"✅ MoE 熵与预测状态已保存: {csv_path}")

    def plot_expert_distribution(
        self,
        probs_dict: Dict[str, np.ndarray],
        save_dir: str = "code/results",
        filename: str = "expert_distribution.png",
    ) -> None:
        os.makedirs(save_dir, exist_ok=True)

        avg_probs = {
            mode: np.mean(probs_dict[mode], axis=0)
            for mode in probs_dict
            if probs_dict[mode].size > 0
        }

        if not avg_probs:
            print("⚠️ 没有可用 gate_probs 绘制专家分布图")
            return

        num_experts = len(next(iter(avg_probs.values())))

        plt.figure(figsize=(8, 6))
        bottoms = np.zeros(len(avg_probs))
        modes = list(avg_probs.keys())

        colors = [
            "#FF6B6B",
            "#4ECDC4",
            "#556270",
            "#C7F464",
            "#C44D58",
            "#4D96FF",
            "#6BCB77",
            "#FFD93D",
        ]

        for exp_idx in range(num_experts):
            values = [avg_probs[mode][exp_idx] * 100.0 for mode in modes]
            plt.bar(
                modes,
                values,
                bottom=bottoms,
                color=colors[exp_idx % len(colors)],
                label=f"Expert {exp_idx + 1}",
                edgecolor="white",
                width=0.55,
            )
            bottoms += np.array(values)

        plt.ylabel("Average Routing Probability (%)", fontsize=12)
        plt.xlabel("Input Mode", fontsize=12)
        plt.title("Distribution of Experts under Different Signal Inputs", fontsize=14, fontweight="bold")
        plt.legend(
            bbox_to_anchor=(0.5, 1.15),
            loc="upper center",
            ncol=max(1, min(num_experts, 4)),
            frameon=False,
        )
        plt.ylim(0, 100)
        plt.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()

        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ 专家分布图已保存: {save_path}")

    def plot_gating_entropy(
        self,
        entropy_dict: Dict[str, np.ndarray],
        status_dict: Dict[str, np.ndarray],
        save_dir: str = "code/results",
        filename: str = "gating_entropy.png",
    ) -> None:
        os.makedirs(save_dir, exist_ok=True)

        data = []
        for mode in entropy_dict:
            entropy_arr = entropy_dict[mode]
            status_arr = status_dict.get(mode, np.empty((0,), dtype=str))

            for ent, stat in zip(entropy_arr, status_arr):
                data.append(
                    {
                        "Signal Input": mode,
                        "Gating Entropy": float(ent),
                        "Status": stat,
                    }
                )

        if len(data) == 0:
            print("⚠️ 没有可用熵数据绘制门控熵图")
            return

        df = pd.DataFrame(data)

        plt.figure(figsize=(9, 6))

        unique_status = sorted(df["Status"].unique().tolist())
        if len(unique_status) > 1:
            sns.violinplot(
                x="Signal Input",
                y="Gating Entropy",
                hue="Status",
                data=df,
                split=False,
                inner="quart",
                palette={"Correct": "#FF9999", "Error": "#99CCCC"},
                linewidth=1.2,
            )
            plt.legend(title=None, loc="upper right")
        else:
            sns.violinplot(
                x="Signal Input",
                y="Gating Entropy",
                data=df,
                inner="quart",
                color="#99CCCC",
                linewidth=1.2,
            )

        plt.ylabel("Gating Entropy", fontsize=12)
        plt.xlabel("Input Modality", fontsize=12)
        plt.title("Gate Entropy Distribution", fontsize=14, fontweight="bold")
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()

        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ 门控熵小提琴图已保存: {save_path}")

    def print_summary(
        self,
        probs_dict: Dict[str, np.ndarray],
        entropy_dict: Dict[str, np.ndarray],
        status_dict: Dict[str, np.ndarray],
    ) -> None:
        print("\n" + "=" * 80)
        print("📊 MoE Analysis Summary")
        print("=" * 80)

        for mode in probs_dict:
            probs = probs_dict[mode]
            entropies = entropy_dict.get(mode, np.empty((0,)))
            status = status_dict.get(mode, np.empty((0,), dtype=str))

            print(f"\n[{mode}]")
            if probs.size == 0:
                print("  ⚠️ 无可用 gate_probs")
                continue

            avg_prob = np.mean(probs, axis=0)
            for idx, prob in enumerate(avg_prob):
                print(f"  Expert {idx + 1}: {prob * 100:.2f}%")

            if entropies.size > 0:
                print(f"  Mean entropy: {np.mean(entropies):.4f}")
                print(f"  Std entropy:  {np.std(entropies):.4f}")

            if status.size > 0:
                acc = np.mean(status == "Correct") * 100.0
                print(f"  Accuracy under this input mode: {acc:.2f}%")

        print("=" * 80 + "\n")


# ============================================================
# Main
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Analyze MoE routing behavior for dual-modal fault diagnosis model.")

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Path to model checkpoint. "
            "Example: --checkpoint checkpoints/best_pu_paper_protocol.pth"
        ),
    )

    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save MoE analysis results. Default: config.RESULTS_DIR or code/results",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Dataset root directory. Default: config.DATA_DIR or data/raw/paderborn",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    config = Config()

    data_dir = args.data_dir if args.data_dir is not None else getattr(config, "DATA_DIR", "data/raw/paderborn")
    save_dir = args.save_dir if args.save_dir is not None else getattr(config, "RESULTS_DIR", "code/results")

    try:
        model_weight_path = resolve_checkpoint_path(config=config, checkpoint_arg=args.checkpoint)
    except FileNotFoundError as err:
        print(err)
        sys.exit(1)

    print("=" * 80)
    print("🔍 启动 MoE 路由行为分析")
    print("=" * 80)
    print(f"Data dir:     {data_dir}")
    print(f"Checkpoint:   {model_weight_path}")
    print(f"Save dir:     {save_dir}")
    print("=" * 80)

    analyzer = MoEAnalyzer(model_weight_path, config=config)

    try:
        _, _, test_loader = get_dataloaders(config=config, root_dir=data_dir)
    except Exception as err:
        print(f"❌ 数据加载失败: {err}")
        sys.exit(1)

    probs_dict = {}
    entropy_dict = {}
    status_dict = {}

    mod1_name = getattr(config, "MODALITY_1_NAME", "Modality_1")
    mod2_name = getattr(config, "MODALITY_2_NAME", "Modality_2")

    test_modes = {
        f"{mod1_name} Only": "mask_mod2",
        f"{mod2_name} Only": "mask_mod1",
        f"{mod1_name} & {mod2_name} Fused": "none",
    }

    for display_name, mode in test_modes.items():
        print(f"\n🔍 提取 [{display_name}] MoE 统计信息...")

        try:
            p, e, s = analyzer.extract_moe_stats(test_loader, mask_mode=mode)
            probs_dict[display_name] = p
            entropy_dict[display_name] = e
            status_dict[display_name] = s

            if p.size > 0:
                print(f"✅ [{display_name}] gate_probs shape: {p.shape}")
            else:
                print(f"⚠️ [{display_name}] 未提取到 gate_probs")

        except Exception as err:
            print(f"❌ 提取失败 [{display_name}]: {err}")
            probs_dict[display_name] = np.empty((0, 0))
            entropy_dict[display_name] = np.empty((0,))
            status_dict[display_name] = np.empty((0,), dtype=str)

    analyzer.print_summary(probs_dict, entropy_dict, status_dict)

    analyzer.save_raw_results(
        probs_dict=probs_dict,
        entropy_dict=entropy_dict,
        status_dict=status_dict,
        save_dir=save_dir,
    )

    analyzer.plot_expert_distribution(
        probs_dict=probs_dict,
        save_dir=save_dir,
        filename="expert_distribution.png",
    )

    analyzer.plot_gating_entropy(
        entropy_dict=entropy_dict,
        status_dict=status_dict,
        save_dir=save_dir,
        filename="gating_entropy.png",
    )

    print("✅ MoE 分析完成")