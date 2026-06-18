# 文件路径：code/train_ablation.py

"""
PU 四工况消融实验入口。

本文件不再单独构造单工况 train / val / test。根据 Word 方案，消融实验必须
在同一个多工况协议下完成，默认使用 leave-one-domain-out：

    Train: 3 个 source domains 的 train split 合并
    Val:   3 个 source domains 的 val split，并使用 source-domain balanced val accuracy 选模型
    Test:  1 个 held-out target domain 的 test split

实际训练逻辑统一复用 code/model/train_domain_transfer.py，避免两套训练代码产生
模型选择、SupCon、轻量增强、坏文件跳过等协议不一致的问题。
"""

import argparse
import os
import sys
from typing import Optional


# ============================================================
# Robust project-root import
# ============================================================
def _add_project_root_to_sys_path() -> None:
    """
    稳健地把项目根目录加入 sys.path。

    适配：
    1. python code/train_ablation.py
    2. python -m code.train_ablation
    3. 从项目根目录或其他目录执行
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

    fallback = os.path.abspath(os.path.join(current_dir, ".."))
    if fallback not in sys.path:
        sys.path.insert(0, fallback)


_add_project_root_to_sys_path()

from code.utils.config import Config
from code.model.train_domain_transfer import (  # noqa: E402
    apply_protocol_switches,
    preview_domain_conditions,
    resolve_skip_failed_tasks,
    run_ablation_experiments,
    set_seed,
)


# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="PU 四工况 leave-one-domain-out 消融实验入口"
    )

    parser.add_argument(
        "--ablation-type",
        type=str,
        default="all",
        choices=["all", "modality", "model", "generalization"],
        help=(
            "消融类型："
            "modality=模态消融；"
            "model=结构消融；"
            "generalization=泛化约束消融；"
            "all=全部。"
        ),
    )

    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="只跑某一个 held-out target 工况；默认跑 4 个 LODO 任务。",
    )

    parser.add_argument(
        "--modality",
        type=str,
        default=None,
        choices=["both", "modality_1_only", "modality_2_only"],
        help="结构消融 / 泛化约束消融时使用的模态；默认读取 config.ACTIVE_MODALITIES。",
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
        help="覆盖 config.DATA_SPLIT_SEED 和 config.MODEL_SEED。",
    )

    parser.add_argument(
        "--skip-failed",
        action="store_true",
        help="某个 LODO 任务失败时记录失败并继续。正式实验不建议开启。",
    )

    parser.add_argument(
        "--no-skip-failed",
        action="store_true",
        help="某个 LODO 任务失败时直接中断。当前 config 默认就是这个行为。",
    )

    parser.add_argument(
        "--no-supcon",
        action="store_true",
        help="强制关闭 SupCon。会覆盖泛化约束消融中尝试打开 SupCon 的组。",
    )

    parser.add_argument(
        "--no-domain-augment",
        action="store_true",
        help="强制关闭轻量工况扰动增强。会覆盖泛化约束消融中尝试打开增强的组。",
    )

    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="只打印当前四工况和 LODO 任务，不训练。",
    )

    return parser.parse_args()


def _apply_basic_overrides(config: Config, args) -> Config:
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

    setattr(config, "EXPERIMENT_MODE", "ablation")
    setattr(config, "DOMAIN_TRANSFER_MODE", "leave_one_domain_out")

    # ablation 的具体 USE_SUPCON / USE_DOMAIN_AUGMENT 由各消融组覆盖。
    # 这里调用一次主要是应用 CLI 强制关闭标记，避免打印信息误导。
    apply_protocol_switches(config, "ablation")

    return config


# ============================================================
# Main
# ============================================================
def main() -> None:
    args = parse_args()
    config = _apply_basic_overrides(Config(), args)

    seed = int(getattr(config, "MODEL_SEED", getattr(config, "DATA_SPLIT_SEED", 42)))
    set_seed(seed)

    active_modalities: str = (
        args.modality
        if args.modality is not None
        else getattr(config, "ACTIVE_MODALITIES", "both")
    )
    setattr(config, "ACTIVE_MODALITIES", active_modalities)

    skip_failed_tasks = resolve_skip_failed_tasks(config, args=args)

    print("\n" + "=" * 100)
    print("🧪 PU 四工况消融实验 Ablation Studies")
    print("-" * 100)
    print("Protocol:             leave-one-domain-out")
    print(f"Ablation type:        {args.ablation_type}")
    print(f"Target condition:     {args.target if args.target is not None else 'ALL'}")
    print(f"Active modalities:    {active_modalities}")
    print(f"Seed:                 {seed}")
    print(f"Total epochs:         {getattr(config, 'TOTAL_EPOCHS', 'N/A')}")
    print(f"Patience:             {getattr(config, 'PATIENCE', 'N/A')}")
    print(f"Skip failed tasks:    {skip_failed_tasks}")
    print(f"Data dir:             {getattr(config, 'DATA_DIR', 'N/A')}")
    print(f"Results dir:          {getattr(config, 'DOMAIN_RESULTS_DIR', 'results/domain_transfer')}")
    print("=" * 100)

    preview_domain_conditions(config)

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


if __name__ == "__main__":
    main()
