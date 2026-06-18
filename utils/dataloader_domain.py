# 文件路径：code/utils/dataloader_domain.py

"""
PU 多工况 DataLoader 组合器。

当前首先服务于实验 1：
    四工况混合 + 三分类 + 五折留一轴承（LOBO）。

实验 1 的关键约束：
    1. 每折每类固定 3 个训练轴承、1 个完整验证轴承、1 个完整测试轴承；
    2. train / val / test 按轴承身份严格隔离；
    3. train 使用轴承均衡 BatchSampler；
    4. 四个工况均出现在 train / val / test，因此工况是已知的；
    5. 测试轴承在训练阶段完全不可见，因此评价的是未见轴承泛化。

本文件仍保留实验 2 的 leave-one-domain-out 接口，方便后续继续修改。
"""

import copy
import os
import platform
import random
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any

from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, Dataset, Sampler

from code.utils.config import Config
from code.utils.dataset import PUDataset


# ============================================================
# PU operating conditions from PHME16 / Paderborn dataset
# ============================================================
DEFAULT_PU_DOMAIN_CONDITIONS = [
    "N15_M07_F10",
    "N09_M07_F10",
    "N15_M07_F04",
    "N15_M01_F10",
]


# ============================================================
# Dataset wrapper
# ============================================================
class MultiDomainDataset(ConcatDataset):
    """
    多工况 Dataset 包装器。

    本质上是 torch.utils.data.ConcatDataset，但额外保存：
    - conditions
    - split
    - protocol_name
    - domain_lengths

    这样 train_domain_transfer.py 后续可以方便打印和保存实验元信息。
    """

    def __init__(
        self,
        datasets: Sequence[Dataset],
        conditions: Sequence[str],
        split: str,
        protocol_name: str,
    ):
        if len(datasets) == 0:
            raise ValueError("MultiDomainDataset 至少需要一个 Dataset。")

        if len(datasets) != len(conditions):
            raise ValueError(
                f"datasets 数量 {len(datasets)} 与 conditions 数量 {len(conditions)} 不一致。"
            )

        super().__init__(list(datasets))

        self.conditions = list(conditions)
        self.split = split
        self.protocol_name = protocol_name
        self.domain_lengths = {
            cond: int(len(ds))
            for cond, ds in zip(self.conditions, datasets)
        }

        fold_indices = {
            int(getattr(ds, "fold_index"))
            for ds in datasets
            if hasattr(ds, "fold_index")
        }
        if len(fold_indices) > 1:
            raise ValueError(
                f"同一个 MultiDomainDataset 中出现多个 LOBO fold: {sorted(fold_indices)}"
            )
        self.fold_index = next(iter(fold_indices)) if fold_indices else None

    def summary(self) -> Dict[str, Any]:
        return {
            "protocol_name": self.protocol_name,
            "split": self.split,
            "conditions": list(self.conditions),
            "domain_lengths": dict(self.domain_lengths),
            "fold_index": self.fold_index,
            "fold_number": None if self.fold_index is None else self.fold_index + 1,
            "total_length": int(len(self)),
        }


# ============================================================
# Config helpers
# ============================================================
def clone_config_with_condition(
    config: Config,
    condition: str,
    protocol_name: Optional[str] = None,
    return_domain_label: Optional[bool] = None,
    use_domain_augment: Optional[bool] = None,
    return_sample_metadata: Optional[bool] = None,
) -> Config:
    """
    深拷贝 config，并将 TARGET_CONDITION 临时替换为指定工况。

    Parameters
    ----------
    config:
        原始配置对象。
    condition:
        PU 工况名，例如：N15_M07_F10。
    protocol_name:
        写入 DATA_PROTOCOL，便于 manifest 区分不同实验协议。
    return_domain_label:
        是否让 PUDataset 返回 domain_label。
        跨工况训练建议 True，单工况 baseline 可保持 False。
    use_domain_augment:
        是否启用轻量工况扰动增强。
        Dataset 内部仍会保证只在 train split 生效。

    Returns
    -------
    new_config:
        拷贝后的配置对象，不污染原始 config。
    """
    new_config = copy.deepcopy(config)

    setattr(new_config, "TARGET_CONDITION", condition)

    if protocol_name is not None:
        setattr(new_config, "DATA_PROTOCOL", protocol_name)
        # 只让实验 1 使用完整未见验证轴承；实验 2 继续沿用源轴承内部的文件级验证。
        setattr(
            new_config,
            "USE_DEDICATED_VAL_BEARING",
            str(protocol_name).startswith("pu_experiment1_mixed_condition_lobo"),
        )

    if return_domain_label is not None:
        setattr(new_config, "RETURN_DOMAIN_LABEL", bool(return_domain_label))

    if use_domain_augment is not None:
        setattr(new_config, "USE_DOMAIN_AUGMENT", bool(use_domain_augment))

    if return_sample_metadata is not None:
        setattr(new_config, "RETURN_SAMPLE_METADATA", bool(return_sample_metadata))

    return new_config


def clone_config_with_lobo_fold(config: Config, fold_index: int) -> Config:
    """
    深拷贝配置并切换到指定留一轴承折。

    后续五折训练入口可以直接调用该函数，避免修改原配置对象。
    """
    new_config = copy.deepcopy(config)
    setattr(new_config, "LOBO_FOLD_INDEX", int(fold_index))
    validate_leave_one_bearing_out_config(new_config)
    return new_config


def get_lobo_fold_index(config: Config) -> int:
    """返回当前留一轴承折的 0-based 下标。"""
    folds = getattr(config, "LOBO_FOLDS", None)
    if not isinstance(folds, (list, tuple)) or len(folds) == 0:
        raise ValueError("LOBO_FOLDS 必须是非空 list/tuple。")

    fold_index = int(getattr(config, "LOBO_FOLD_INDEX", 0))
    if fold_index < 0 or fold_index >= len(folds):
        raise ValueError(
            f"LOBO_FOLD_INDEX 必须在 [0, {len(folds) - 1}]，"
            f"但收到: {fold_index}"
        )
    return fold_index


def get_lobo_fold_assignment(config: Config) -> Dict[str, Any]:
    """返回当前折的 3/1/1 训练、验证和测试轴承分配。"""
    fold_index = get_lobo_fold_index(config)
    num_classes = int(getattr(config, "NUM_CLASSES", 0))
    class_to_bearings = getattr(config, "CLASS_TO_BEARINGS", None)
    test_folds = getattr(config, "LOBO_FOLDS", None)
    val_folds = getattr(config, "LOBO_VAL_FOLDS", None)
    if num_classes <= 1 or not isinstance(class_to_bearings, dict):
        raise ValueError("NUM_CLASSES / CLASS_TO_BEARINGS 配置非法。")
    if not isinstance(val_folds, (list, tuple)) or len(val_folds) != len(test_folds):
        raise ValueError("LOBO_VAL_FOLDS 必须与 LOBO_FOLDS 等长。")

    raw_test = test_folds[fold_index]
    raw_val = val_folds[fold_index]
    expected_ids = list(range(num_classes))
    train_bearings: Dict[int, List[str]] = {}
    source_bearings: Dict[int, List[str]] = {}
    val_bearings: Dict[int, str] = {}
    test_bearings: Dict[int, str] = {}

    for class_id in expected_ids:
        raw_codes = class_to_bearings.get(class_id, class_to_bearings.get(str(class_id)))
        codes = [str(code).strip() for code in raw_codes]
        test_code = str(raw_test.get(class_id, raw_test.get(str(class_id)))).strip()
        val_code = str(raw_val.get(class_id, raw_val.get(str(class_id)))).strip()
        if test_code not in codes or val_code not in codes:
            raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的 val/test 轴承不属于 {codes}。")
        if test_code == val_code:
            raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的 val/test 轴承相同。")
        train_codes = [code for code in codes if code not in {test_code, val_code}]
        if len(train_codes) != 3:
            raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 应有 3 个训练轴承。")
        train_bearings[class_id] = train_codes
        source_bearings[class_id] = [code for code in codes if code != test_code]
        val_bearings[class_id] = val_code
        test_bearings[class_id] = test_code

    return {
        "fold_index": fold_index,
        "fold_number": fold_index + 1,
        "test_bearings": test_bearings,
        "val_bearings": val_bearings,
        "train_bearings": train_bearings,
        "source_bearings": source_bearings,
    }

def validate_leave_one_bearing_out_config(config: Config) -> None:
    """检查五折留一轴承定义及当前折是否严格有效。"""
    num_classes = int(getattr(config, "NUM_CLASSES", 0))
    num_folds = int(getattr(config, "LOBO_NUM_FOLDS", 0))
    folds = getattr(config, "LOBO_FOLDS", None)
    class_to_bearings = getattr(config, "CLASS_TO_BEARINGS", None)

    if num_classes <= 1:
        raise ValueError(f"NUM_CLASSES 必须大于 1，但收到: {num_classes}")
    if num_folds <= 1:
        raise ValueError(f"LOBO_NUM_FOLDS 必须大于 1，但收到: {num_folds}")
    if not isinstance(folds, (list, tuple)) or len(folds) != num_folds:
        actual = len(folds) if isinstance(folds, (list, tuple)) else None
        raise ValueError(
            f"LOBO_FOLDS 数量必须等于 LOBO_NUM_FOLDS={num_folds}，"
            f"但收到: {actual}"
        )
    if not isinstance(class_to_bearings, dict):
        raise ValueError("CLASS_TO_BEARINGS 必须是 dict。")

    expected_ids = list(range(num_classes))
    seen_by_class: Dict[int, List[str]] = {class_id: [] for class_id in expected_ids}

    for class_id in expected_ids:
        raw_codes = class_to_bearings.get(class_id, class_to_bearings.get(str(class_id)))
        if not isinstance(raw_codes, (list, tuple)):
            raise ValueError(f"CLASS_TO_BEARINGS[{class_id}] 必须是 list/tuple。")
        codes = [str(code).strip() for code in raw_codes]
        if len(codes) != num_folds:
            raise ValueError(
                f"类别 {class_id} 应包含 {num_folds} 个轴承以完成 {num_folds} 折，"
                f"但收到: {codes}"
            )

    for fold_index, raw_fold in enumerate(folds):
        if not isinstance(raw_fold, dict):
            raise ValueError(f"LOBO_FOLDS[{fold_index}] 必须是 dict。")
        normalized_keys = sorted(int(key) for key in raw_fold.keys())
        if normalized_keys != expected_ids:
            raise ValueError(
                f"LOBO_FOLDS[{fold_index}] 必须为全部类别 {expected_ids} "
                f"各指定一个测试轴承，但收到键: {normalized_keys}"
            )

        for class_id in expected_ids:
            raw_codes = class_to_bearings.get(class_id, class_to_bearings.get(str(class_id)))
            codes = [str(code).strip() for code in raw_codes]
            held_out = str(raw_fold.get(class_id, raw_fold.get(str(class_id)))).strip()
            if held_out not in codes:
                raise ValueError(
                    f"LOBO_FOLDS[{fold_index}][{class_id}]={held_out} "
                    f"不属于类别 {class_id}: {codes}"
                )
            seen_by_class[class_id].append(held_out)

    for class_id in expected_ids:
        raw_codes = class_to_bearings.get(class_id, class_to_bearings.get(str(class_id)))
        codes = sorted(str(code).strip() for code in raw_codes)
        if sorted(seen_by_class[class_id]) != codes:
            raise ValueError(
                f"类别 {class_id} 的测试轴承没有在 {num_folds} 折中恰好覆盖一次。\n"
                f"配置轴承: {codes}\n"
                f"折中出现: {sorted(seen_by_class[class_id])}"
            )

    val_folds = getattr(config, "LOBO_VAL_FOLDS", None)
    if not isinstance(val_folds, (list, tuple)) or len(val_folds) != num_folds:
        raise ValueError("LOBO_VAL_FOLDS 数量必须等于 LOBO_NUM_FOLDS。")
    for fold_index, val_fold in enumerate(val_folds):
        if not isinstance(val_fold, dict):
            raise ValueError(f"LOBO_VAL_FOLDS[{fold_index}] 必须是 dict。")
        for class_id in expected_ids:
            val_code = str(val_fold.get(class_id, val_fold.get(str(class_id)))).strip()
            test_code = str(folds[fold_index].get(class_id, folds[fold_index].get(str(class_id)))).strip()
            codes = [str(code).strip() for code in class_to_bearings[class_id]]
            if val_code not in codes or val_code == test_code:
                raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的验证轴承配置非法。")

    get_lobo_fold_assignment(config)


def get_domain_conditions(config: Config) -> List[str]:
    """
    获取跨工况实验的工况列表。

    当前方案必须保留四个工况：
        N15_M07_F10
        N09_M07_F10
        N15_M07_F04
        N15_M01_F10

    注意：
    - N15_M01_F10 中如果有个别坏文件，不应删除整个工况；
    - 坏文件跳过逻辑由 dataset.py 负责；
    - dataloader_domain.py 只负责按协议组合工况。
    """
    conditions = getattr(config, "DOMAIN_CONDITIONS", None)

    if conditions is None:
        conditions = DEFAULT_PU_DOMAIN_CONDITIONS

    if not isinstance(conditions, (list, tuple)):
        raise ValueError(
            "DOMAIN_CONDITIONS 必须是 list 或 tuple，例如：\n"
            "DOMAIN_CONDITIONS = [\n"
            "    'N15_M07_F10',\n"
            "    'N09_M07_F10',\n"
            "    'N15_M07_F04',\n"
            "    'N15_M01_F10',\n"
            "]"
        )

    conditions = [str(cond).strip() for cond in conditions]

    if len(conditions) < 2:
        raise ValueError(
            f"跨工况实验至少需要两个工况，但当前只有: {conditions}"
        )

    if len(set(conditions)) != len(conditions):
        raise ValueError(
            f"DOMAIN_CONDITIONS 中存在重复工况: {conditions}"
        )

    for cond in conditions:
        if len(cond) == 0:
            raise ValueError(
                f"DOMAIN_CONDITIONS 中存在空工况名: {conditions}"
            )

    return conditions


def get_domain_to_id(config: Config) -> Dict[str, int]:
    """
    返回工况名到 domain id 的映射。
    """
    domain_to_id = getattr(config, "DOMAIN_TO_ID", None)
    conditions = get_domain_conditions(config)

    if isinstance(domain_to_id, dict):
        missing = [cond for cond in conditions if cond not in domain_to_id]
        if len(missing) == 0:
            return {cond: int(domain_to_id[cond]) for cond in conditions}

    return {cond: idx for idx, cond in enumerate(conditions)}


def validate_condition_name(condition: str, config: Config) -> None:
    """
    检查 condition 是否在允许的工况列表中。
    """
    conditions = get_domain_conditions(config)

    if condition not in conditions:
        raise ValueError(
            f"未知工况: {condition}\n"
            f"当前允许的 DOMAIN_CONDITIONS: {conditions}\n"
            f"如果你的数据中确实存在该工况，请在 config.py 中添加。"
        )


def validate_condition_names(conditions: Sequence[str], config: Config) -> None:
    for cond in conditions:
        validate_condition_name(cond, config)


def _as_condition_list(
    value: Union[str, Sequence[str]],
    arg_name: str,
) -> List[str]:
    """
    将 source condition 参数统一成 list[str]。
    """
    if isinstance(value, str):
        conditions = [value]
    elif isinstance(value, (list, tuple)):
        conditions = list(value)
    else:
        raise TypeError(
            f"{arg_name} 必须是 str/list/tuple，但收到: {type(value)}"
        )

    conditions = [str(cond).strip() for cond in conditions]

    if len(conditions) == 0:
        raise ValueError(f"{arg_name} 不能为空。")

    if any(len(cond) == 0 for cond in conditions):
        raise ValueError(f"{arg_name} 中存在空工况名: {conditions}")

    if len(set(conditions)) != len(conditions):
        raise ValueError(f"{arg_name} 中存在重复工况: {conditions}")

    return conditions


def validate_domain_transfer_config(config: Config) -> None:
    """
    检查多工况 DataLoader 与三分类留一轴承配置是否合法。

    旧版代码把 ``DATASET_CLASS_MAP`` 的长度当成类别数；现在该映射是
    15 个轴承代码 -> 3 个类别，因此必须检查唯一类别编号，而不是字典长度。
    """
    batch_size = int(getattr(config, "BATCH_SIZE", 64))
    if batch_size <= 0:
        raise ValueError(f"BATCH_SIZE 必须大于 0，但收到: {batch_size}")

    active_modalities = str(getattr(config, "ACTIVE_MODALITIES", "both"))
    valid_modalities = {"both", "modality_1_only", "modality_2_only"}
    if active_modalities not in valid_modalities:
        raise ValueError(
            f"ACTIVE_MODALITIES 必须是 {sorted(valid_modalities)} 之一，"
            f"但收到: {active_modalities}"
        )

    data_dir = getattr(config, "DATA_DIR", None)
    if data_dir is None or not isinstance(data_dir, str) or not data_dir.strip():
        raise ValueError("config.DATA_DIR 不能为空。")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"config.DATA_DIR 不存在或不是目录: {data_dir}\n"
            "请检查 Paderborn 数据集路径。"
        )

    class_map = getattr(config, "DATASET_CLASS_MAP", None)
    if not isinstance(class_map, dict) or len(class_map) == 0:
        raise ValueError(
            "DATASET_CLASS_MAP 必须是非空 dict，格式为 bearing_code -> class_id。"
        )

    normalized_class_map: Dict[str, int] = {}
    for bearing_code, class_id in class_map.items():
        code = str(bearing_code).strip()
        if not code:
            raise ValueError("DATASET_CLASS_MAP 中存在空轴承代码。")
        if code in normalized_class_map:
            raise ValueError(f"DATASET_CLASS_MAP 中存在重复轴承代码: {code}")
        normalized_class_map[code] = int(class_id)

    num_classes = int(getattr(config, "NUM_CLASSES", 0))
    if num_classes <= 1:
        raise ValueError(f"NUM_CLASSES 必须大于 1，但收到: {num_classes}")

    unique_class_ids = sorted(set(normalized_class_map.values()))
    expected_class_ids = list(range(num_classes))
    if unique_class_ids != expected_class_ids:
        raise ValueError(
            "DATASET_CLASS_MAP 的唯一类别编号必须从 0 连续到 NUM_CLASSES-1。\n"
            f"当前唯一编号: {unique_class_ids}\n"
            f"期望编号: {expected_class_ids}"
        )

    class_to_bearings = getattr(config, "CLASS_TO_BEARINGS", None)
    if not isinstance(class_to_bearings, dict):
        raise ValueError("CLASS_TO_BEARINGS 必须是 dict。")

    normalized_class_to_bearings: Dict[int, List[str]] = {}
    all_bearings: List[str] = []
    for class_id in expected_class_ids:
        raw_codes = class_to_bearings.get(class_id, class_to_bearings.get(str(class_id)))
        if not isinstance(raw_codes, (list, tuple)) or len(raw_codes) == 0:
            raise ValueError(
                f"CLASS_TO_BEARINGS[{class_id}] 必须是非空 list/tuple。"
            )
        codes = [str(code).strip() for code in raw_codes]
        if any(not code for code in codes):
            raise ValueError(f"CLASS_TO_BEARINGS[{class_id}] 中存在空轴承代码。")
        if len(codes) != len(set(codes)):
            raise ValueError(
                f"CLASS_TO_BEARINGS[{class_id}] 中存在重复轴承: {codes}"
            )
        normalized_class_to_bearings[class_id] = codes
        all_bearings.extend(codes)

    if len(all_bearings) != len(set(all_bearings)):
        raise ValueError("同一个轴承不能同时属于多个类别。")

    generated_map = {
        code: class_id
        for class_id, codes in normalized_class_to_bearings.items()
        for code in codes
    }
    if generated_map != normalized_class_map:
        raise ValueError(
            "DATASET_CLASS_MAP 与 CLASS_TO_BEARINGS 不一致。\n"
            f"由 CLASS_TO_BEARINGS 生成: {generated_map}\n"
            f"DATASET_CLASS_MAP: {normalized_class_map}"
        )

    split_total = (
        int(getattr(config, "TRAIN_SAMPLES_PER_CLASS", 0))
        + int(getattr(config, "VAL_SAMPLES_PER_CLASS", 0))
        + int(getattr(config, "TEST_SAMPLES_PER_CLASS", 0))
    )
    samples_per_class = int(getattr(config, "SAMPLES_PER_CLASS", 0))
    if split_total != samples_per_class:
        raise ValueError(
            "样本划分数量不一致："
            f"TRAIN + VAL + TEST = {split_total}，"
            f"但 SAMPLES_PER_CLASS = {samples_per_class}"
        )

    split_mode = str(getattr(config, "SPLIT_MODE", ""))
    if split_mode != "leave_one_bearing_out":
        raise ValueError(
            "当前 dataset.py 只实现 SPLIT_MODE='leave_one_bearing_out'，"
            f"但收到: {split_mode}"
        )

    sample_selection = str(getattr(config, "SAMPLE_SELECTION", ""))
    valid_selections = {
        "balanced_across_files",
        "balanced_across_bearings_and_files",
    }
    if sample_selection not in valid_selections:
        raise ValueError(
            f"SAMPLE_SELECTION 必须是 {sorted(valid_selections)} 之一，"
            f"但收到: {sample_selection}"
        )

    conditions = get_domain_conditions(config)
    if len(conditions) < 4:
        print(
            f"⚠️ 当前 DOMAIN_CONDITIONS 只有 {len(conditions)} 个工况: {conditions}\n"
            "   正式实验 1 建议保留全部四个工况。"
        )

    validate_leave_one_bearing_out_config(config)

    # 保留 Config 中对模型、优化器等其余参数的统一检查。
    # Config.validate 是 classmethod；实例上临时覆盖的 fold 由上面的函数单独检查。
    if hasattr(config, "validate") and callable(getattr(config, "validate")):
        try:
            config.validate()
        except TypeError:
            Config.validate()


def get_formal_domain_conditions(config: Config) -> List[str]:
    """
    返回 Word 方案要求的正式四工况列表。

    默认就是 PU 四工况：
        N15_M07_F10
        N09_M07_F10
        N15_M07_F04
        N15_M01_F10

    如果后续确实要换数据集或换正式工况，可以在 config.py 中显式增加：
        FORMAL_DOMAIN_CONDITIONS = [...]
    """
    formal_conditions = getattr(config, "FORMAL_DOMAIN_CONDITIONS", None)

    if formal_conditions is None:
        formal_conditions = DEFAULT_PU_DOMAIN_CONDITIONS

    if not isinstance(formal_conditions, (list, tuple)):
        raise ValueError(
            "FORMAL_DOMAIN_CONDITIONS 必须是 list 或 tuple，"
            f"但收到: {type(formal_conditions)}"
        )

    formal_conditions = [str(cond).strip() for cond in formal_conditions]

    if len(formal_conditions) != 4:
        raise ValueError(
            "正式 PU 四工况实验要求 FORMAL_DOMAIN_CONDITIONS 恰好包含 4 个工况，"
            f"但当前为 {len(formal_conditions)} 个: {formal_conditions}"
        )

    if len(set(formal_conditions)) != len(formal_conditions):
        raise ValueError(
            f"FORMAL_DOMAIN_CONDITIONS 中存在重复工况: {formal_conditions}"
        )

    if any(len(cond) == 0 for cond in formal_conditions):
        raise ValueError(
            f"FORMAL_DOMAIN_CONDITIONS 中存在空工况名: {formal_conditions}"
        )

    return formal_conditions


def _format_condition_set_error(
    actual: Sequence[str],
    expected: Sequence[str],
    context: str,
) -> str:
    actual_list = list(actual)
    expected_list = list(expected)
    actual_set = set(actual_list)
    expected_set = set(expected_list)

    missing = [cond for cond in expected_list if cond not in actual_set]
    extra = [cond for cond in actual_list if cond not in expected_set]

    lines = [
        f"{context} 不符合正式 PU 四工况实验协议。",
        f"当前工况: {actual_list}",
        f"正式要求: {expected_list}",
    ]

    if missing:
        lines.append(f"缺失工况: {missing}")

    if extra:
        lines.append(f"多余/未知工况: {extra}")

    lines.append(
        "正式实验 1/2 不能因为个别坏文件而删除整个工况；"
        "坏文件应由 dataset.py 跳过，工况本身必须保留。"
    )

    return "\n".join(lines)


def _require_formal_four_conditions(
    config: Config,
    conditions: Sequence[str],
    context: str,
) -> List[str]:
    """
    强制检查正式实验必须使用 Word 方案中的四个工况。
    """
    conditions = _as_condition_list(conditions, "conditions")
    formal_conditions = get_formal_domain_conditions(config)

    if len(conditions) != len(formal_conditions) or set(conditions) != set(formal_conditions):
        raise ValueError(
            _format_condition_set_error(
                actual=conditions,
                expected=formal_conditions,
                context=context,
            )
        )

    ordered = [cond for cond in formal_conditions if cond in set(conditions)]
    validate_condition_names(ordered, config)
    return ordered


def _validate_mixed_condition_protocol(
    config: Config,
    conditions: Sequence[str],
) -> List[str]:
    """
    实验 1：四工况混合、留一轴承协议中的工况集合检查。
    """
    return _require_formal_four_conditions(
        config=config,
        conditions=conditions,
        context="实验 1 mixed_condition + leave_one_bearing_out",
    )


def _validate_leave_one_domain_out_task(
    config: Config,
    source_conditions: Sequence[str],
    target_condition: str,
) -> Tuple[List[str], str]:
    """
    实验 2：四工况 leave-one-domain-out 单个任务协议检查。
    """
    formal_conditions = get_formal_domain_conditions(config)
    available_conditions = get_domain_conditions(config)

    _require_formal_four_conditions(
        config=config,
        conditions=available_conditions,
        context="实验 2 leave_one_domain_out 的 DOMAIN_CONDITIONS",
    )

    target_condition = str(target_condition).strip()
    validate_condition_name(target_condition, config)

    if target_condition not in formal_conditions:
        raise ValueError(
            f"target_condition={target_condition} 不在正式四工况中: {formal_conditions}"
        )

    source_conditions = _as_condition_list(source_conditions, "source_conditions")
    validate_condition_names(source_conditions, config)

    if target_condition in source_conditions:
        raise ValueError(
            f"target_condition={target_condition} 出现在 source_conditions={source_conditions} 中。\n"
            "严格 leave-one-domain-out 要求 target 只用于最终 test，不能参与 train/val/早停/模型选择。"
        )

    expected_sources = [cond for cond in formal_conditions if cond != target_condition]

    if len(source_conditions) != 3 or set(source_conditions) != set(expected_sources):
        raise ValueError(
            "实验 2 leave-one-domain-out 任务不符合 3 source -> 1 target 协议。\n"
            f"Target: {target_condition}\n"
            f"当前 sources: {source_conditions}\n"
            f"期望 sources: {expected_sources}\n"
            "正式实验 2 必须每次使用剩余三个工况作为 source，只把 held-out 工况作为 target test。"
        )

    ordered_sources = [cond for cond in expected_sources if cond in set(source_conditions)]
    return ordered_sources, target_condition


def _validate_basic_source_target_isolation(
    config: Config,
    source_conditions: Sequence[str],
    target_condition: str,
) -> Tuple[List[str], str]:
    """
    通用多源到目标任务的基础检查。
    """
    source_conditions = _as_condition_list(source_conditions, "source_conditions")
    target_condition = str(target_condition).strip()

    validate_condition_names(source_conditions, config)
    validate_condition_name(target_condition, config)

    strict_target_isolation = bool(
        getattr(config, "STRICT_TARGET_DOMAIN_ISOLATION", True)
    )

    if target_condition in source_conditions:
        message = (
            f"target_condition={target_condition} 出现在 source_conditions 中："
            f"{source_conditions}。"
        )
        if strict_target_isolation:
            raise ValueError(
                message + " 严格跨工况泛化要求 target 不能参与 train/val。"
            )
        print(f"⚠️ {message}")

    return source_conditions, target_condition


# ============================================================
# Bearing-balanced batch sampler
# ============================================================
class BearingBalancedBatchSampler(Sampler[List[int]]):
    """每个 batch = 3 类 × 每类 3 个训练轴承 × 每轴承 2 个窗口。"""

    def __init__(self, dataset: Dataset, config: Config):
        self.dataset = dataset
        self.config = config
        self.samples_per_bearing = int(getattr(config, "BATCH_SAMPLES_PER_BEARING", 2))
        self.seed = int(getattr(config, "DATA_SPLIT_SEED", 42))
        self.epoch = 0
        self.num_classes = int(getattr(config, "NUM_CLASSES", 3))
        self.assignment = get_lobo_fold_assignment(config)
        self.bearing_to_id = {str(k): int(v) for k, v in getattr(config, "BEARING_TO_ID", {}).items()}
        self.groups: Dict[int, Dict[Tuple[int, int], List[int]]] = {}
        self._build_groups()
        expected_batch = self.num_classes * 3 * self.samples_per_bearing
        configured_batch = int(getattr(config, "BATCH_SIZE", expected_batch))
        if configured_batch != expected_batch:
            raise ValueError(f"BATCH_SIZE={configured_batch}，但轴承均衡 batch 需要 {expected_batch}。")

    def _leaf_datasets(self):
        if isinstance(self.dataset, MultiDomainDataset):
            offset = 0
            for ds in self.dataset.datasets:
                yield ds, offset
                offset += len(ds)
        else:
            yield self.dataset, 0

    def _build_groups(self) -> None:
        for ds, offset in self._leaf_datasets():
            if not hasattr(ds, "samples"):
                raise TypeError("BearingBalancedBatchSampler 需要带 samples 元数据的 PUDataset。")
            for local_idx, sample in enumerate(ds.samples):
                domain_id = int(sample.get("domain_label", getattr(ds, "domain_label", 0)))
                class_id = int(sample["label"])
                bearing_id = int(sample.get("bearing_id", self.bearing_to_id[sample["bearing_code"]]))
                self.groups.setdefault(domain_id, {}).setdefault((class_id, bearing_id), []).append(offset + local_idx)

        for domain_id, group_map in self.groups.items():
            for class_id in range(self.num_classes):
                for code in self.assignment["train_bearings"][class_id]:
                    key = (class_id, self.bearing_to_id[code])
                    if key not in group_map or len(group_map[key]) < self.samples_per_bearing:
                        raise RuntimeError(f"工况 {domain_id} 缺少训练组 {key} 的足够样本。")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _batches_for_domain(self, domain_id: int) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch * 1_000_003 + domain_id * 10_007)
        pools: Dict[Tuple[int, int], List[int]] = {}
        required_keys = []
        for class_id in range(self.num_classes):
            for code in self.assignment["train_bearings"][class_id]:
                key = (class_id, self.bearing_to_id[code])
                values = list(self.groups[domain_id][key])
                rng.shuffle(values)
                pools[key] = values
                required_keys.append(key)
        n_batches = min(len(pools[key]) // self.samples_per_bearing for key in required_keys)
        batches = []
        for batch_idx in range(n_batches):
            batch = []
            start = batch_idx * self.samples_per_bearing
            end = start + self.samples_per_bearing
            for key in required_keys:
                batch.extend(pools[key][start:end])
            rng.shuffle(batch)
            batches.append(batch)
        return batches

    def __iter__(self):
        per_domain = {domain: self._batches_for_domain(domain) for domain in sorted(self.groups)}
        max_len = max((len(v) for v in per_domain.values()), default=0)
        domain_ids = sorted(per_domain)
        for i in range(max_len):
            ordered = list(domain_ids)
            random.Random(self.seed + self.epoch * 97 + i).shuffle(ordered)
            for domain_id in ordered:
                if i < len(per_domain[domain_id]):
                    yield per_domain[domain_id][i]

    def __len__(self) -> int:
        total = 0
        for domain_id, group_map in self.groups.items():
            counts = []
            for class_id in range(self.num_classes):
                for code in self.assignment["train_bearings"][class_id]:
                    counts.append(len(group_map[(class_id, self.bearing_to_id[code])]) // self.samples_per_bearing)
            total += min(counts)
        return total


# ============================================================
# DataLoader helpers
# ============================================================
def _get_num_workers(config: Config, split: str) -> int:
    """
    根据 split 和运行环境返回 DataLoader num_workers。

    - train 使用 NUM_WORKERS_TRAIN；
    - val/test 使用 NUM_WORKERS_EVAL；
    - FORCE_SINGLE_PROCESS_DATALOADER=True 时强制为 0。
    """
    if split == "train":
        workers = int(getattr(config, "NUM_WORKERS_TRAIN", 4))
    elif split in {"val", "test", "eval"}:
        workers = int(getattr(config, "NUM_WORKERS_EVAL", 2))
    else:
        raise ValueError(
            f"split 必须是 train / val / test / eval 之一，但收到: {split}"
        )

    if workers < 0:
        raise ValueError(f"num_workers 不能为负数，但收到: {workers}")

    force_single_process = bool(
        getattr(config, "FORCE_SINGLE_PROCESS_DATALOADER", False)
    )

    if force_single_process:
        return 0

    return workers


def _should_use_bearing_balanced_sampler(config: Config) -> bool:
    """轴承均衡 batch 仅对实验 1 mixed_condition 生效。"""
    if not bool(getattr(config, "USE_BEARING_BALANCED_BATCH_SAMPLER", True)):
        return False
    mode = str(
        getattr(
            config,
            "DOMAIN_TRANSFER_MODE",
            getattr(config, "EXPERIMENT_MODE", "mixed_condition"),
        )
    )
    if mode == "mixed_condition":
        return bool(getattr(config, "MIXED_USE_BEARING_BALANCED_BATCH_SAMPLER", True))
    if mode in {"leave_one_domain_out", "lodo", "single_source"}:
        return bool(getattr(config, "LODO_USE_BEARING_BALANCED_BATCH_SAMPLER", False))
    return False


def _build_dataloader(
    dataset: Dataset,
    config: Config,
    split: str,
) -> DataLoader:
    """train 使用轴承均衡 batch_sampler；val/test 保持顺序评估。"""
    batch_size = int(getattr(config, "BATCH_SIZE", 18))
    num_workers = _get_num_workers(config, split="train" if split == "train" else "eval")
    pin_memory = bool(getattr(config, "PIN_MEMORY", True))
    persistent_workers = bool(getattr(config, "PERSISTENT_WORKERS", False)) and num_workers > 0
    common = dict(dataset=dataset, num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers)
    if num_workers > 0:
        common["prefetch_factor"] = int(getattr(config, "PREFETCH_FACTOR", 2))

    if split == "train" and _should_use_bearing_balanced_sampler(config):
        batch_sampler = BearingBalancedBatchSampler(dataset, config)
        return DataLoader(batch_sampler=batch_sampler, **common)
    if split not in {"train", "val", "test"}:
        raise ValueError(f"未知 split: {split}")
    return DataLoader(
        batch_size=batch_size,
        shuffle=(split == "train"),
        drop_last=bool(getattr(config, "DROP_LAST_TRAIN", False)) if split == "train" else False,
        **common,
    )

def _should_return_domain_label(config: Config) -> bool:
    return bool(getattr(config, "DOMAIN_DATALOADER_RETURN_DOMAIN_LABEL", True))


def _should_return_sample_metadata(config: Config) -> bool:
    return bool(getattr(config, "DOMAIN_DATALOADER_RETURN_SAMPLE_METADATA", True))


def _should_use_domain_augment(config: Config) -> bool:
    """
    根据实验协议决定是否启用轻量工况增强。

    这样即使外部直接调用 get_mixed_condition_dataloaders(config)，也不会因为
    Config.USE_DOMAIN_AUGMENT 的全局默认值而把实验 1 悄悄变成增强版。

    实验 1：读取 MIXED_USE_DOMAIN_AUGMENT（正式配置为开启轻量增强）。
    实验 2：默认读取 LODO_USE_DOMAIN_AUGMENT。
    消融实验：尊重具体消融组写入的 USE_DOMAIN_AUGMENT。
    """
    if bool(getattr(config, "FORCE_DISABLE_DOMAIN_AUGMENT", False)):
        return False

    experiment_mode = str(getattr(config, "EXPERIMENT_MODE", ""))
    mode = str(
        getattr(
            config,
            "DOMAIN_TRANSFER_MODE",
            getattr(config, "EXPERIMENT_MODE", "leave_one_domain_out"),
        )
    )

    if experiment_mode == "ablation" or mode == "ablation":
        return bool(getattr(config, "USE_DOMAIN_AUGMENT", False))

    if experiment_mode == "single_source_to_target_compat" or mode == "single_source_to_target_compat":
        return bool(getattr(config, "USE_DOMAIN_AUGMENT", False))

    if mode == "mixed_condition":
        return bool(getattr(config, "MIXED_USE_DOMAIN_AUGMENT", False))

    if mode in {"leave_one_domain_out", "lodo", "single_source"}:
        return bool(getattr(config, "LODO_USE_DOMAIN_AUGMENT", True))

    return bool(getattr(config, "USE_DOMAIN_AUGMENT", False))


def _build_dataset_for_condition(
    config: Config,
    condition: str,
    split: str,
    protocol_name: str,
    return_domain_label: Optional[bool] = None,
    use_domain_augment: Optional[bool] = None,
    return_sample_metadata: Optional[bool] = None,
) -> PUDataset:
    """
    为指定工况和 split 构建 PUDataset。

    PUDataset 仍然是单工况数据集：
    - TARGET_CONDITION 控制扫描哪个工况；
    - split 控制返回 train / val / test 子集；
    - return_domain_label=True 时返回四元组：
        modality_1, modality_2, class_label, domain_label
    """
    validate_condition_name(condition, config)

    if return_domain_label is None:
        return_domain_label = _should_return_domain_label(config)

    if use_domain_augment is None:
        use_domain_augment = _should_use_domain_augment(config)
    if return_sample_metadata is None:
        return_sample_metadata = _should_return_sample_metadata(config)

    condition_config = clone_config_with_condition(
        config=config,
        condition=condition,
        protocol_name=protocol_name,
        return_domain_label=return_domain_label,
        use_domain_augment=use_domain_augment,
        return_sample_metadata=return_sample_metadata,
    )

    root_dir = getattr(condition_config, "DATA_DIR", "data/raw/paderborn")
    seed = int(getattr(condition_config, "DATA_SPLIT_SEED", 42))

    dataset = PUDataset(
        root_dir=root_dir,
        split=split,
        seed=seed,
        config=condition_config,
    )

    if len(dataset) == 0:
        raise RuntimeError(
            f"{split} dataset 为空。\n"
            f"Condition: {condition}\n"
            f"Root dir: {root_dir}\n"
            f"请检查数据路径、类别映射、工况名称和样本划分设置。"
        )

    return dataset


def _build_datasets_for_conditions(
    config: Config,
    conditions: Sequence[str],
    split: str,
    protocol_name: str,
    return_domain_label: Optional[bool] = None,
    use_domain_augment: Optional[bool] = None,
    return_sample_metadata: Optional[bool] = None,
) -> List[PUDataset]:
    """
    为多个工况构建同一个 split 的 PUDataset 列表。
    """
    conditions = _as_condition_list(conditions, "conditions")
    validate_condition_names(conditions, config)

    datasets = []
    for cond in conditions:
        ds = _build_dataset_for_condition(
            config=config,
            condition=cond,
            split=split,
            protocol_name=protocol_name,
            return_domain_label=return_domain_label,
            use_domain_augment=use_domain_augment,
            return_sample_metadata=return_sample_metadata,
        )
        datasets.append(ds)

    return datasets


def _concat_or_single_dataset(
    datasets: Sequence[Dataset],
    conditions: Sequence[str],
    split: str,
    protocol_name: str,
) -> Dataset:
    """
    单个工况直接返回原 Dataset；多个工况返回 MultiDomainDataset。
    """
    if len(datasets) == 0:
        raise ValueError("datasets 不能为空。")

    if len(datasets) == 1:
        return datasets[0]

    return MultiDomainDataset(
        datasets=datasets,
        conditions=conditions,
        split=split,
        protocol_name=protocol_name,
    )


def _dataset_length_by_condition(dataset: Dataset, conditions: Sequence[str]) -> Dict[str, int]:
    """
    获取每个工况的数据量。
    """
    if isinstance(dataset, MultiDomainDataset):
        return dict(dataset.domain_lengths)

    if len(conditions) == 1:
        return {conditions[0]: int(len(dataset))}

    return {cond: -1 for cond in conditions}


def _expected_len_per_split(config: Config, split: str, num_conditions: int) -> int:
    num_classes = int(getattr(config, "NUM_CLASSES", 9))

    if split == "train":
        per_class = int(getattr(config, "TRAIN_SAMPLES_PER_CLASS", 500))
    elif split == "val":
        per_class = int(getattr(config, "VAL_SAMPLES_PER_CLASS", 200))
    elif split == "test":
        per_class = int(getattr(config, "TEST_SAMPLES_PER_CLASS", 300))
    else:
        raise ValueError(f"未知 split: {split}")

    return int(num_conditions * num_classes * per_class)


def _collect_sample_metadata(dataset: Dataset) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if isinstance(dataset, MultiDomainDataset):
        for ds in dataset.datasets:
            rows.extend(list(getattr(ds, "samples", [])))
    else:
        rows.extend(list(getattr(dataset, "samples", [])))
    return rows


def _assert_split_isolation(train_dataset: Dataset, val_dataset: Dataset, test_dataset: Dataset, config: Config) -> None:
    assignment = get_lobo_fold_assignment(config)
    split_rows = {
        "train": _collect_sample_metadata(train_dataset),
        "val": _collect_sample_metadata(val_dataset),
        "test": _collect_sample_metadata(test_dataset),
    }
    file_sets = {name: {row["file_path"] for row in rows} for name, rows in split_rows.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = file_sets[a] & file_sets[b]
        if overlap:
            raise RuntimeError(f"{a}/{b} 存在文件泄漏，示例: {next(iter(overlap))}")
    for class_id in range(int(getattr(config, "NUM_CLASSES", 3))):
        actual = {
            name: {row["bearing_code"] for row in rows if int(row["label"]) == class_id}
            for name, rows in split_rows.items()
        }
        expected = {
            "train": set(assignment["train_bearings"][class_id]),
            "val": {assignment["val_bearings"][class_id]},
            "test": {assignment["test_bearings"][class_id]},
        }
        if actual != expected:
            raise RuntimeError(f"类别 {class_id} 的 3/1/1 轴承隔离失败: actual={actual}, expected={expected}")


def _print_loader_summary(
    title: str,
    config: Config,
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    train_conditions: Sequence[str],
    val_conditions: Sequence[str],
    test_conditions: Sequence[str],
    extra_lines: Optional[List[str]] = None,
) -> None:
    """打印 DataLoader、工况和当前留一轴承折的汇总信息。"""
    batch_size = int(getattr(config, "BATCH_SIZE", 64))
    num_workers_train = _get_num_workers(config, split="train")
    num_workers_eval = _get_num_workers(config, split="eval")

    expected_train = _expected_len_per_split(config, "train", len(train_conditions))
    expected_val = _expected_len_per_split(config, "val", len(val_conditions))
    expected_test = _expected_len_per_split(config, "test", len(test_conditions))
    fold = get_lobo_fold_assignment(config)
    class_names = getattr(config, "CLASS_NAMES", {})

    print("\n" + "=" * 100)
    print(title)
    print("-" * 100)

    if extra_lines:
        for line in extra_lines:
            print(line)

    print(f"Data root:             {getattr(config, 'DATA_DIR', 'data/raw/paderborn')}")
    print(f"LOBO fold:             {fold['fold_number']} / {getattr(config, 'LOBO_NUM_FOLDS', len(getattr(config, 'LOBO_FOLDS', [])))}")
    print(f"Sequence length:       {getattr(config, 'SEQUENCE_LENGTH', 'N/A')}")
    print(f"Window stride:         {getattr(config, 'WINDOW_STRIDE', 'N/A')}")
    print(f"Number of classes:     {getattr(config, 'NUM_CLASSES', 'N/A')}")
    print(f"Samples per class:     {getattr(config, 'SAMPLES_PER_CLASS', 'N/A')}")
    print(
        "Split per class:       "
        f"train={getattr(config, 'TRAIN_SAMPLES_PER_CLASS', 'N/A')}, "
        f"val={getattr(config, 'VAL_SAMPLES_PER_CLASS', 'N/A')}, "
        f"test={getattr(config, 'TEST_SAMPLES_PER_CLASS', 'N/A')}"
    )
    print(f"Batch size:            {batch_size}")
    print(f"Active modalities:     {getattr(config, 'ACTIVE_MODALITIES', 'both')}")
    print(f"Return domain label:   {_should_return_domain_label(config)}")
    print(f"Use domain augment:    {_should_use_domain_augment(config)}")
    print(f"Train workers:         {num_workers_train}")
    print(f"Eval workers:          {num_workers_eval}")
    print(f"Pin memory:            {bool(getattr(config, 'PIN_MEMORY', True))}")
    print(f"Platform:              {platform.system()}")

    print("-" * 100)
    print("Bearing assignment:")
    for class_id in range(int(getattr(config, "NUM_CLASSES", 0))):
        name = class_names.get(class_id, class_names.get(str(class_id), str(class_id)))
        summary_mode = str(
            getattr(
                config,
                "DOMAIN_TRANSFER_MODE",
                getattr(config, "EXPERIMENT_MODE", "mixed_condition"),
            )
        )
        if summary_mode == "mixed_condition":
            assignment_text = (
                f"train={fold['train_bearings'][class_id]} | "
                f"val={fold['val_bearings'][class_id]} | "
                f"test={fold['test_bearings'][class_id]}"
            )
        else:
            assignment_text = (
                f"source_train_val={fold['source_bearings'][class_id]} | "
                f"test={fold['test_bearings'][class_id]}"
            )
        print(f"  Class {class_id} ({name}): {assignment_text}")

    print("-" * 100)
    print(f"Train conditions:      {list(train_conditions)}")
    print(f"Val conditions:        {list(val_conditions)}")
    print(f"Test conditions:       {list(test_conditions)}")

    print("-" * 100)
    print(f"Train samples:         {len(train_dataset)} | expected={expected_train}")
    print(f"Val samples:           {len(val_dataset)} | expected={expected_val}")
    print(f"Test samples:          {len(test_dataset)} | expected={expected_test}")

    if len(train_dataset) != expected_train:
        raise RuntimeError(
            f"train 样本数异常: actual={len(train_dataset)}, expected={expected_train}"
        )
    if len(val_dataset) != expected_val:
        raise RuntimeError(
            f"val 样本数异常: actual={len(val_dataset)}, expected={expected_val}"
        )
    if len(test_dataset) != expected_test:
        raise RuntimeError(
            f"test 样本数异常: actual={len(test_dataset)}, expected={expected_test}"
        )

    print("-" * 100)
    print("Train by domain:")
    for cond, count in _dataset_length_by_condition(train_dataset, train_conditions).items():
        print(f"  {cond}: {count}")

    print("Val by domain:")
    for cond, count in _dataset_length_by_condition(val_dataset, val_conditions).items():
        print(f"  {cond}: {count}")

    print("Test by domain:")
    for cond, count in _dataset_length_by_condition(test_dataset, test_conditions).items():
        print(f"  {cond}: {count}")

    print("=" * 100 + "\n")


def build_leave_one_domain_out_tasks(
    config: Config,
    target_cond: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    构建 leave-one-domain-out 任务列表。

    返回格式：
        [
            {
                "task_name": "sources_to_target_xxx",
                "sources": [...],
                "target": "...",
            },
            ...
        ]
    """
    conditions = _require_formal_four_conditions(
        config=config,
        conditions=get_domain_conditions(config),
        context="实验 2 leave_one_domain_out 的 DOMAIN_CONDITIONS",
    )

    if target_cond is not None:
        validate_condition_name(target_cond, config)
        targets = [str(target_cond).strip()]
    else:
        targets = conditions

    tasks = []
    for target in targets:
        sources = [cond for cond in conditions if cond != target]
        sources, target = _validate_leave_one_domain_out_task(
            config=config,
            source_conditions=sources,
            target_condition=target,
        )
        tasks.append(
            {
                "task_name": f"lodo_target_{target}",
                "sources": sources,
                "target": target,
                "protocol_valid": True,
                "num_source_domains": len(sources),
                "num_target_domains": 1,
                "strict_target_isolation": True,
            }
        )

    return tasks


def build_mixed_condition_task(
    config: Config,
    conditions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    构建实验 1 的单折任务描述：四工况已知、测试轴承未知。
    """
    if conditions is None:
        conditions = get_domain_conditions(config)
    else:
        conditions = _as_condition_list(conditions, "conditions")
        validate_condition_names(conditions, config)

    conditions = _validate_mixed_condition_protocol(config, conditions)
    fold = get_lobo_fold_assignment(config)

    return {
        "task_name": f"mixed_condition_lobo_fold_{fold['fold_number']}",
        "conditions": list(conditions),
        "fold_index": fold["fold_index"],
        "fold_number": fold["fold_number"],
        "train_bearings": fold["train_bearings"],
        "val_bearings": fold["val_bearings"],
        "test_bearings": fold["test_bearings"],
        "protocol_valid": True,
        "num_domains": len(conditions),
        "closed_set_conditions": True,
        "unseen_test_bearings": True,
    }


def get_mixed_condition_dataloaders(
    config: Config,
    conditions: Optional[Sequence[str]] = None,
    return_domain_val_loaders: bool = False,
):
    """
    构建实验 1 当前折的四工况留一轴承 DataLoader。

    协议：
        Train = 四工况 × 每类 3 个训练轴承
        Val   = 四工况 × 每类 1 个完整未见验证轴承
        Test  = 四工况 × 每类 1 个完整未见测试轴承

    工况在训练阶段已知，但测试轴承完全不可见。
    """
    validate_domain_transfer_config(config)

    if conditions is None:
        conditions = get_domain_conditions(config)
    else:
        conditions = _as_condition_list(conditions, "conditions")
        validate_condition_names(conditions, config)

    conditions = _validate_mixed_condition_protocol(config, conditions)
    fold = get_lobo_fold_assignment(config)
    protocol_name = f"pu_experiment1_mixed_condition_lobo_fold_{fold['fold_number']}"

    print("\n" + "=" * 100)
    print("🌐 构建实验 1：四工况混合 + 留一轴承 DataLoader")
    print("-" * 100)
    print(f"LOBO fold:       {fold['fold_number']} / {getattr(config, 'LOBO_NUM_FOLDS', len(getattr(config, 'LOBO_FOLDS', [])))}")
    print("Condition scope: 四个工况均出现在 train / val / test")
    print("Bearing scope:   测试轴承完全不进入 train / val")
    print("Validation:      每类 1 个完整未见轴承")
    print(f"Conditions:      {list(conditions)}")
    for class_id in range(int(getattr(config, "NUM_CLASSES", 0))):
        print(
            f"Class {class_id}: train={fold['train_bearings'][class_id]} | "
            f"val={fold['val_bearings'][class_id]} | "
            f"test={fold['test_bearings'][class_id]}"
        )
    print("Check:           formal 4-condition + LOBO protocol = PASS")
    print("=" * 100)

    train_datasets = _build_datasets_for_conditions(
        config=config,
        conditions=conditions,
        split="train",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )
    val_datasets = _build_datasets_for_conditions(
        config=config,
        conditions=conditions,
        split="val",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )
    test_datasets = _build_datasets_for_conditions(
        config=config,
        conditions=conditions,
        split="test",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )

    train_dataset = _concat_or_single_dataset(
        train_datasets, conditions, "train", protocol_name
    )
    val_dataset = _concat_or_single_dataset(
        val_datasets, conditions, "val", protocol_name
    )
    test_dataset = _concat_or_single_dataset(
        test_datasets, conditions, "test", protocol_name
    )

    _assert_split_isolation(train_dataset, val_dataset, test_dataset, config)

    train_loader = _build_dataloader(train_dataset, config=config, split="train")
    val_loader = _build_dataloader(val_dataset, config=config, split="val")
    test_loader = _build_dataloader(test_dataset, config=config, split="test")

    domain_val_loaders = {
        cond: _build_dataloader(ds, config=config, split="val")
        for cond, ds in zip(conditions, val_datasets)
    }

    _print_loader_summary(
        title="📦 实验 1 当前 LOBO 折 DataLoader 构建完成",
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_conditions=conditions,
        val_conditions=conditions,
        test_conditions=conditions,
        extra_lines=[
            "Experiment:            experiment1_mixed_condition_lobo",
            f"Fold:                  {fold['fold_number']} / {getattr(config, 'LOBO_NUM_FOLDS', len(getattr(config, 'LOBO_FOLDS', [])))}",
            "Condition protocol:    known conditions / four-condition mixed",
            "Bearing protocol:      unseen held-out bearings",
            "Leakage control:       test bearings excluded from train and val",
        ],
    )

    if return_domain_val_loaders:
        return train_loader, val_loader, test_loader, domain_val_loaders

    return train_loader, val_loader, test_loader


def get_multi_condition_closed_set_dataloaders(
    config: Config,
    conditions: Optional[Sequence[str]] = None,
    return_domain_val_loaders: bool = False,
):
    return get_mixed_condition_dataloaders(
        config=config,
        conditions=conditions,
        return_domain_val_loaders=return_domain_val_loaders,
    )


# ============================================================
# Public API: leave-one-domain-out / multi-source transfer
# ============================================================
def get_multi_source_to_target_dataloaders(
    config: Config,
    source_conditions: Sequence[str],
    target_condition: str,
    return_domain_val_loaders: bool = False,
    enforce_lodo_protocol: bool = False,
):
    """
    构建多源域 -> 单目标域 DataLoader。

    协议：
        Train = 多个 source domains 的 train split 合并
        Val   = 多个 source domains 的 val split 合并
        Test  = target domain 的 test split

    严格约束：
        target_condition 不能出现在 source_conditions 中；
        target 不参与训练、不参与验证、不参与早停、不参与模型选择。

    return_domain_val_loaders=True 时额外返回：
        source_val_loaders_by_domain: Dict[str, DataLoader]

    用于后续 train_domain_transfer.py 分别计算每个 source domain 的 val accuracy，
    再取 domain-balanced average accuracy 作为模型选择指标。
    """
    validate_domain_transfer_config(config)

    if enforce_lodo_protocol:
        source_conditions, target_condition = _validate_leave_one_domain_out_task(
            config=config,
            source_conditions=source_conditions,
            target_condition=target_condition,
        )
    else:
        source_conditions, target_condition = _validate_basic_source_target_isolation(
            config=config,
            source_conditions=source_conditions,
            target_condition=target_condition,
        )

    protocol_name = "pu_leave_one_domain_out" if enforce_lodo_protocol else "pu_multi_source_to_target"

    print("\n" + "=" * 90)
    print("🌍 构建多源域 -> 目标域 DataLoader")
    print("-" * 90)
    if enforce_lodo_protocol:
        print("Protocol: formal LODO | 3 source domains train/val -> 1 held-out target test")
        print("Check:    formal four-condition LODO task = PASS")
    else:
        print("Protocol: custom multi-source train/val -> target test")
        print("Check:    basic target isolation = PASS")
    print(f"Source conditions: {list(source_conditions)}")
    print(f"Target condition:  {target_condition}")
    print("=" * 90)

    source_train_datasets = _build_datasets_for_conditions(
        config=config,
        conditions=source_conditions,
        split="train",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )

    source_val_datasets = _build_datasets_for_conditions(
        config=config,
        conditions=source_conditions,
        split="val",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )

    target_test_dataset = _build_dataset_for_condition(
        config=config,
        condition=target_condition,
        split="test",
        protocol_name=protocol_name,
        return_domain_label=_should_return_domain_label(config),
        use_domain_augment=_should_use_domain_augment(config),
        return_sample_metadata=_should_return_sample_metadata(config),
    )

    train_dataset = _concat_or_single_dataset(
        source_train_datasets,
        source_conditions,
        "train",
        protocol_name,
    )

    val_dataset = _concat_or_single_dataset(
        source_val_datasets,
        source_conditions,
        "val",
        protocol_name,
    )

    test_dataset = target_test_dataset

    train_loader = _build_dataloader(train_dataset, config=config, split="train")
    val_loader = _build_dataloader(val_dataset, config=config, split="val")
    test_loader = _build_dataloader(test_dataset, config=config, split="test")

    source_val_loaders_by_domain = {
        cond: _build_dataloader(ds, config=config, split="val")
        for cond, ds in zip(source_conditions, source_val_datasets)
    }

    _print_loader_summary(
        title="📦 多源域 -> 目标域 DataLoader 构建完成",
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        train_conditions=source_conditions,
        val_conditions=source_conditions,
        test_conditions=[target_condition],
        extra_lines=[
            "Experiment:            leave_one_domain_out" if enforce_lodo_protocol else "Experiment:            multi_source_to_target",
            "Protocol check:        PASS | 3 source -> 1 target" if enforce_lodo_protocol else "Protocol check:        PASS | basic target isolation",
            "Isolation:             target 只用于 test，不参与 train/val/early stopping/model selection",
        ],
    )

    if return_domain_val_loaders:
        return train_loader, val_loader, test_loader, source_val_loaders_by_domain

    return train_loader, val_loader, test_loader


def get_leave_one_domain_out_dataloaders(
    config: Config,
    target_cond: str,
    source_conds: Optional[Sequence[str]] = None,
    return_domain_val_loaders: bool = False,
):
    """
    构建单个 leave-one-domain-out 任务的 DataLoader。

    如果不显式传 source_conds：
        source_conds = DOMAIN_CONDITIONS 中除 target_cond 外的所有工况。
    """
    validate_domain_transfer_config(config)
    validate_condition_name(target_cond, config)

    if source_conds is None:
        conditions = get_domain_conditions(config)
        source_conds = [cond for cond in conditions if cond != target_cond]
    else:
        source_conds = _as_condition_list(source_conds, "source_conds")

    source_conds, target_cond = _validate_leave_one_domain_out_task(
        config=config,
        source_conditions=source_conds,
        target_condition=target_cond,
    )

    return get_multi_source_to_target_dataloaders(
        config=config,
        source_conditions=source_conds,
        target_condition=target_cond,
        return_domain_val_loaders=return_domain_val_loaders,
        enforce_lodo_protocol=True,
    )


# ============================================================
# Public API: compatibility with old single-source interface
# ============================================================
def get_single_to_single_dataloaders(
    config: Config,
    source_cond: str,
    target_cond: str,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    兼容旧版接口：单源工况 -> 单目标工况。

    这个函数仍然保留，便于临时对照旧实验；
    但正式主实验建议使用 get_leave_one_domain_out_dataloaders，
    即三个 source domains -> 一个 target domain。
    """
    return get_multi_source_to_target_dataloaders(
        config=config,
        source_conditions=[source_cond],
        target_condition=target_cond,
        return_domain_val_loaders=False,
    )


def get_domain_transfer_dataloaders(
    config: Config,
    source_cond: Optional[Union[str, Sequence[str]]] = None,
    target_cond: Optional[str] = None,
    source_conditions: Optional[Sequence[str]] = None,
    return_domain_val_loaders: bool = False,
):
    """
    通用跨工况 DataLoader 构建函数。

    支持三种写法：

    1. 单源旧接口：
        get_domain_transfer_dataloaders(config, source_cond="A", target_cond="B")

    2. 多源接口：
        get_domain_transfer_dataloaders(config, source_conditions=["A", "B", "C"], target_cond="D")

    3. source_cond 直接传 list：
        get_domain_transfer_dataloaders(config, source_cond=["A", "B", "C"], target_cond="D")
    """
    if target_cond is None:
        raise ValueError("target_cond 不能为空。")

    if source_conditions is not None:
        sources = source_conditions
    elif source_cond is not None:
        sources = source_cond
    else:
        conditions = get_domain_conditions(config)
        sources = [cond for cond in conditions if cond != target_cond]

    sources = _as_condition_list(sources, "sources")

    return get_multi_source_to_target_dataloaders(
        config=config,
        source_conditions=sources,
        target_condition=target_cond,
        return_domain_val_loaders=return_domain_val_loaders,
    )


# ============================================================
# Preview helpers
# ============================================================
def preview_domain_conditions(config: Config) -> None:
    """打印当前工况、实验 1 留一轴承折和实验 2 LODO 任务。"""
    conditions = get_domain_conditions(config)
    domain_to_id = get_domain_to_id(config)

    print("\n可用工况列表:")
    for cond in conditions:
        print(f"  {domain_to_id.get(cond, -1)}: {cond}")

    _require_formal_four_conditions(
        config=config,
        conditions=conditions,
        context="preview_domain_conditions",
    )
    print("\n正式四工况协议检查: PASS")

    fold = get_lobo_fold_assignment(config)
    print(
        f"\n实验 1 当前留一轴承折: "
        f"{fold['fold_number']} / {getattr(config, 'LOBO_NUM_FOLDS', len(getattr(config, 'LOBO_FOLDS', [])))}"
    )
    for class_id in range(int(getattr(config, "NUM_CLASSES", 0))):
        print(
            f"  Class {class_id}: train={fold['train_bearings'][class_id]} | "
            f"val={fold['val_bearings'][class_id]} | "
            f"test={fold['test_bearings'][class_id]}"
        )

    print("\n实验 2 leave-one-domain-out 任务列表:")
    tasks = build_leave_one_domain_out_tasks(config)
    for idx, task in enumerate(tasks, start=1):
        src_text = " + ".join(task["sources"])
        print(f"  {idx:02d}: {src_text} -> {task['target']}")

    expected_mixed_train = _expected_len_per_split(config, "train", len(conditions))
    expected_mixed_val = _expected_len_per_split(config, "val", len(conditions))
    expected_mixed_test = _expected_len_per_split(config, "test", len(conditions))

    expected_lodo_train = _expected_len_per_split(
        config, "train", max(0, len(conditions) - 1)
    )
    expected_lodo_val = _expected_len_per_split(
        config, "val", max(0, len(conditions) - 1)
    )
    expected_lodo_test = _expected_len_per_split(config, "test", 1)

    print("\n理论样本数:")
    print(
        "  experiment1 mixed+LOBO: "
        f"train={expected_mixed_train}, val={expected_mixed_val}, "
        f"test={expected_mixed_test}"
    )
    print(
        "  experiment2 domain LODO: "
        f"source_train={expected_lodo_train}, source_val={expected_lodo_val}, "
        f"target_test={expected_lodo_test}"
    )


