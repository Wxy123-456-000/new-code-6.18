# 文件路径：code/utils/dataset.py

import csv
import os
import random
import re
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
from scipy.signal import filtfilt, iirnotch
from torch.utils.data import Dataset

from code.utils.config import Config


class PUDataset(Dataset):
    """
    Paderborn University Bearing Dataset。

    支持两种划分协议：
    1. file_level_fixed（当前主协议）：
       - 15 个轴承 × 4 种工况 = 60 个轴承—工况组合
       - 每个组合 20 个测量文件：前 12 train，第 13-16 val，第 17-20 test
       - 窗口 1024 点、步长 1024 点
       - 每文件窗口固定随机种子无放回抽取 10%
       - 合并所有类别、轴承、工况的样本

    2. leave_one_bearing_out（旧协议，兼容保留）：
       - 五折留一轴承交叉验证
    """

    VALID_SPLITS = {"train", "val", "test"}
    VALID_SPLIT_MODES = {"file_level_fixed", "leave_one_bearing_out", "cross_condition_transfer"}
    VALID_SAMPLE_SELECTIONS = {
        "random_fixed_ratio",
        "balanced_across_files",
        "balanced_across_bearings_and_files",
    }

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        seed: Optional[int] = None,
        config: Optional[Config] = None,
        transfer_source: Optional[str] = None,
        transfer_target: Optional[str] = None,
    ):
        super().__init__()

        if split not in self.VALID_SPLITS:
            raise ValueError(
                f"split 必须是 {sorted(self.VALID_SPLITS)} 之一，但收到: {split}"
            )

        self.config = config if config is not None else Config()
        self.root_dir = os.path.abspath(root_dir)
        self.split = str(split)
        self.seed = int(
            seed
            if seed is not None
            else getattr(self.config, "DATA_SPLIT_SEED", 42)
        )

        # ------------------------------------------------------------
        # 基础信号参数
        # ------------------------------------------------------------
        self.seq_len = int(getattr(self.config, "SEQUENCE_LENGTH", 1024))
        self.window_stride = int(
            getattr(self.config, "WINDOW_STRIDE", self.seq_len)
        )
        self.sample_rate = int(getattr(self.config, "SAMPLE_RATE", 64000))

        # 跨工况迁移参数（独立于 file_level_fixed）
        self.transfer_source: Optional[str] = transfer_source
        self.transfer_target: Optional[str] = transfer_target

        if self.seq_len <= 0:
            raise ValueError(f"SEQUENCE_LENGTH 必须大于 0，但收到: {self.seq_len}")
        if self.window_stride <= 0:
            raise ValueError(f"WINDOW_STRIDE 必须大于 0，但收到: {self.window_stride}")
        if self.sample_rate <= 0:
            raise ValueError(f"SAMPLE_RATE 必须大于 0，但收到: {self.sample_rate}")

        # ------------------------------------------------------------
        # 三分类与轴承映射
        # ------------------------------------------------------------
        self.num_classes = int(getattr(self.config, "NUM_CLASSES", 3))
        self.class_names = self._read_class_names()
        self.class_to_bearings = self._read_class_to_bearings()
        self.bearing_to_class = self._read_bearing_to_class()
        self.bearing_to_id = {
            str(code): int(bearing_id)
            for code, bearing_id in getattr(self.config, "BEARING_TO_ID", {}).items()
        }

        self._validate_class_mapping()
        expected_codes = set(self.bearing_to_class.keys())
        if set(self.bearing_to_id.keys()) != expected_codes:
            raise ValueError("BEARING_TO_ID 必须完整覆盖 CLASS_TO_BEARINGS 中的 15 个轴承。")

        self.class_map = dict(self.bearing_to_class)
        self.idx_to_code = {
            class_id: list(bearings)
            for class_id, bearings in self.class_to_bearings.items()
        }

        # ------------------------------------------------------------
        # 工况配置
        # ------------------------------------------------------------
        self.domain_conditions = list(
            getattr(self.config, "DOMAIN_CONDITIONS", [])
        )
        self.domain_to_id = dict(
            getattr(self.config, "DOMAIN_TO_ID", {})
        )

        # ------------------------------------------------------------
        # 实验协议
        # ------------------------------------------------------------
        self.split_mode = str(
            getattr(self.config, "SPLIT_MODE", "file_level_fixed")
        )
        self.sample_selection = str(
            getattr(self.config, "SAMPLE_SELECTION", "random_fixed_ratio")
        )

        if self.split_mode not in self.VALID_SPLIT_MODES:
            raise ValueError(
                f"SPLIT_MODE 必须是 {sorted(self.VALID_SPLIT_MODES)} 之一，"
                f"但收到: {self.split_mode}"
            )
        if self.sample_selection not in self.VALID_SAMPLE_SELECTIONS:
            raise ValueError(
                "SAMPLE_SELECTION 必须是 "
                f"{sorted(self.VALID_SAMPLE_SELECTIONS)} 之一，"
                f"但收到: {self.sample_selection}"
            )

        # ------------------------------------------------------------
        # 跨工况迁移参数覆盖（独立于 file_level_fixed）
        # ------------------------------------------------------------
        if self.split_mode == "cross_condition_transfer":
            self.seq_len = int(getattr(self.config, "CROSS_CONDITION_WINDOW_LENGTH", 1024))
            self.window_stride = int(getattr(self.config, "CROSS_CONDITION_WINDOW_STRIDE", 1024))
            self.window_sampling_ratio = float(
                getattr(self.config, "CROSS_CONDITION_SAMPLING_RATIO", 0.10)
            )
            self.window_sampling_seed = int(
                getattr(self.config, "CROSS_CONDITION_SAMPLING_SEED", 42)
            )
            if self.transfer_source is None or self.transfer_target is None:
                raise ValueError(
                    "cross_condition_transfer 模式必须指定 transfer_source 和 transfer_target。"
                )
            if self.transfer_source not in self.domain_conditions:
                raise ValueError(
                    f"transfer_source={self.transfer_source} 不在 DOMAIN_CONDITIONS 中。"
                )
            if self.transfer_target not in self.domain_conditions:
                raise ValueError(
                    f"transfer_target={self.transfer_target} 不在 DOMAIN_CONDITIONS 中。"
                )
            if self.transfer_source == self.transfer_target:
                raise ValueError(
                    f"transfer_source 与 transfer_target 不能相同: {self.transfer_source}"
                )

        # ------------------------------------------------------------
        # 文件级固定划分参数
        # ------------------------------------------------------------
        self.file_split_train = int(getattr(self.config, "FILE_SPLIT_TRAIN_COUNT", 12))
        self.file_split_val = int(getattr(self.config, "FILE_SPLIT_VAL_COUNT", 4))
        self.file_split_test = int(getattr(self.config, "FILE_SPLIT_TEST_COUNT", 4))
        if self.split_mode != "cross_condition_transfer":
            self.window_sampling_ratio = float(
                getattr(self.config, "WINDOW_SAMPLING_RATIO", 0.10)
            )
            self.window_sampling_seed = int(
                getattr(self.config, "WINDOW_SAMPLING_SEED", 42)
            )

        # ------------------------------------------------------------
        # 旧协议兼容参数（file_level_fixed 模式下不使用）
        # ------------------------------------------------------------
        self.use_dedicated_val_bearing = bool(
            getattr(self.config, "USE_DEDICATED_VAL_BEARING", False)
        )
        self.fold_index = int(getattr(self.config, "LOBO_FOLD_INDEX", 0))

        self.target_samples_per_class = 0  # file_level_fixed 不限制每类样本数

        # LOBO folds（仅在 leave_one_bearing_out 模式下使用）
        if self.split_mode == "leave_one_bearing_out":
            self.fold_definition = self._resolve_lobo_fold(self.fold_index)
            self.val_bearings = self.fold_definition["val_bearings"]
            self.test_bearings = self.fold_definition["test_bearings"]
            self.train_bearings = (
                self.fold_definition["train_bearings"]
                if self.use_dedicated_val_bearing
                else self.fold_definition["source_bearings"]
            )
            # 旧协议每类样本数
            self.train_samples_per_class = int(
                getattr(self.config, "TRAIN_SAMPLES_PER_CLASS", 3000)
            )
            self.val_samples_per_class = int(
                getattr(self.config, "VAL_SAMPLES_PER_CLASS", 1000)
            )
            self.test_samples_per_class = int(
                getattr(self.config, "TEST_SAMPLES_PER_CLASS", 1000)
            )
            self.samples_per_class = int(
                getattr(self.config, "SAMPLES_PER_CLASS", 5000)
            )
            self.target_samples_per_class = {
                "train": self.train_samples_per_class,
                "val": self.val_samples_per_class,
                "test": self.test_samples_per_class,
            }[self.split]
        else:
            self.fold_definition = {}
            self.val_bearings = {}
            self.test_bearings = {}
            self.train_bearings = {}

        # 旧协议文件级划分参数（兼容保留）
        self.val_file_ratio = float(getattr(self.config, "LOBO_VAL_FILE_RATIO", 0.20))
        self.file_split_seed = int(getattr(self.config, "LOBO_FILE_SPLIT_SEED", self.seed))
        self.min_train_files_per_bearing = int(
            getattr(self.config, "LOBO_MIN_TRAIN_FILES_PER_BEARING", 1)
        )
        self.min_val_files_per_bearing = int(
            getattr(self.config, "LOBO_MIN_VAL_FILES_PER_BEARING", 1)
        )
        self.strict_test_bearing_isolation = bool(
            getattr(self.config, "STRICT_TEST_BEARING_ISOLATION", True)
        )

        # ------------------------------------------------------------
        # 归一化与预处理
        # ------------------------------------------------------------
        self.normalization = str(
            getattr(self.config, "NORMALIZATION", "instance_zscore")
        )
        if self.normalization not in {"instance_zscore", "none"}:
            raise ValueError(
                "NORMALIZATION 必须是 'instance_zscore' 或 'none'，"
                f"但收到: {self.normalization}"
            )

        self.use_transient_rejection = bool(
            getattr(self.config, "USE_TRANSIENT_REJECTION", False)
        )
        self.transient_ratio = float(
            getattr(self.config, "TRANSIENT_RATIO", 0.0)
        )
        if not self.use_transient_rejection:
            self.transient_ratio = 0.0
        if self.transient_ratio < 0.0 or self.transient_ratio >= 0.5:
            raise ValueError(
                f"TRANSIENT_RATIO 必须在 [0, 0.5) 内，但收到: {self.transient_ratio}"
            )

        self.filter_power_freq = bool(
            getattr(self.config, "FILTER_POWER_FREQ", False)
        )
        if self.filter_power_freq:
            power_freq = float(getattr(self.config, "POWER_FREQ", 50.0))
            if power_freq <= 0 or power_freq >= self.sample_rate / 2:
                raise ValueError(
                    f"POWER_FREQ={power_freq} 不合法，必须位于 (0, SAMPLE_RATE/2)。"
                )
            self.notch_b, self.notch_a = iirnotch(power_freq, 30, self.sample_rate)
        else:
            self.notch_b, self.notch_a = None, None

        # ------------------------------------------------------------
        # 坏文件处理
        # ------------------------------------------------------------
        self.allow_skip_bad_files = bool(
            getattr(self.config, "ALLOW_SKIP_BAD_FILES", True)
        )
        self.log_skipped_files = bool(
            getattr(self.config, "LOG_SKIPPED_FILES", True)
        )
        self.require_full_class_balance = bool(
            getattr(self.config, "REQUIRE_FULL_CLASS_BALANCE", False)
        )
        self.raise_if_insufficient_valid_files = bool(
            getattr(self.config, "RAISE_IF_INSUFFICIENT_VALID_FILES", True)
        )
        self.raise_if_insufficient_samples = bool(
            getattr(self.config, "RAISE_IF_INSUFFICIENT_SAMPLES", True)
        )

        self.skipped_files: List[Dict[str, Any]] = []
        self._skipped_file_keys = set()

        # ------------------------------------------------------------
        # 数据增强（全部关闭）
        # ------------------------------------------------------------
        self.train_noise_augment = False
        self.train_noise_snr_min = 0.0
        self.train_noise_snr_max = 20.0

        self.use_domain_augment = False
        self.domain_aug_train_only = True
        self.domain_aug_prob = 0.5
        self.aug_amp_scale_min = 0.85
        self.aug_amp_scale_max = 1.15
        self.aug_amp_scale_per_modality = True
        self.aug_time_shift_max = 64
        self.aug_time_shift_sync_modalities = True
        self.enable_domain_augment_for_this_dataset = False

        self.return_domain_label = bool(
            getattr(self.config, "RETURN_DOMAIN_LABEL", False)
        )
        self.return_sample_metadata = bool(
            getattr(self.config, "RETURN_SAMPLE_METADATA", False)
        )

        # ------------------------------------------------------------
        # 索引表与文件缓存
        # ------------------------------------------------------------
        self.samples: List[Dict[str, Any]] = []

        self.file_cache_max_files = int(
            getattr(self.config, "FILE_CACHE_MAX_FILES", 8)
        )
        if self.file_cache_max_files < 0:
            raise ValueError("FILE_CACHE_MAX_FILES 不能为负数。")
        self._file_cache: "OrderedDict[str, Tuple[np.ndarray, np.ndarray]]" = OrderedDict()

        self._build_dataset()

    # =====================================================================
    # 配置读取与协议检查
    # =====================================================================

    def _read_class_names(self) -> Dict[int, str]:
        raw = getattr(self.config, "CLASS_NAMES", None)
        if not isinstance(raw, dict) or not raw:
            return {idx: f"class_{idx}" for idx in range(self.num_classes)}
        return {int(k): str(v) for k, v in raw.items()}

    def _read_class_to_bearings(self) -> Dict[int, List[str]]:
        raw = getattr(self.config, "CLASS_TO_BEARINGS", None)
        if isinstance(raw, dict) and raw:
            return {
                int(class_id): [str(code).strip() for code in bearing_codes]
                for class_id, bearing_codes in raw.items()
            }
        bearing_map = getattr(self.config, "DATASET_CLASS_MAP", None)
        if not isinstance(bearing_map, dict) or not bearing_map:
            raise ValueError("必须配置 CLASS_TO_BEARINGS，或至少配置 DATASET_CLASS_MAP。")
        out = {class_id: [] for class_id in range(self.num_classes)}
        for bearing_code, class_id in bearing_map.items():
            out[int(class_id)].append(str(bearing_code).strip())
        return out

    def _read_bearing_to_class(self) -> Dict[str, int]:
        raw = getattr(self.config, "BEARING_TO_CLASS", None)
        if raw is None:
            raw = getattr(self.config, "DATASET_CLASS_MAP", None)
        if isinstance(raw, dict) and raw:
            return {
                str(bearing_code).strip(): int(class_id)
                for bearing_code, class_id in raw.items()
            }
        return {
            bearing_code: int(class_id)
            for class_id, bearing_codes in self.class_to_bearings.items()
            for bearing_code in bearing_codes
        }

    def _validate_class_mapping(self) -> None:
        expected_ids = list(range(self.num_classes))
        if sorted(self.class_names.keys()) != expected_ids:
            raise ValueError(
                f"CLASS_NAMES 的类别编号必须是 {expected_ids}，"
                f"但收到: {sorted(self.class_names.keys())}"
            )
        if sorted(self.class_to_bearings.keys()) != expected_ids:
            raise ValueError(
                f"CLASS_TO_BEARINGS 的类别编号必须是 {expected_ids}，"
                f"但收到: {sorted(self.class_to_bearings.keys())}"
            )
        all_bearings: List[str] = []
        for class_id in expected_ids:
            bearings = self.class_to_bearings[class_id]
            if not bearings:
                raise ValueError(f"类别 {class_id} 没有配置任何轴承。")
            if len(set(bearings)) != len(bearings):
                raise ValueError(f"类别 {class_id} 的轴承列表存在重复项: {bearings}")
            all_bearings.extend(bearings)
        if len(set(all_bearings)) != len(all_bearings):
            raise ValueError("同一个轴承不能同时属于多个类别。")
        generated = {
            bearing_code: class_id
            for class_id, bearing_codes in self.class_to_bearings.items()
            for bearing_code in bearing_codes
        }
        if generated != self.bearing_to_class:
            raise ValueError(
                "BEARING_TO_CLASS / DATASET_CLASS_MAP 与 CLASS_TO_BEARINGS 不一致。"
            )

    # =====================================================================
    # LOBO fold 解析（旧协议兼容）
    # =====================================================================

    def _resolve_lobo_fold(self, fold_index: int) -> Dict[str, Any]:
        raw_test_folds = getattr(self.config, "LOBO_FOLDS", None)
        raw_val_folds = getattr(self.config, "LOBO_VAL_FOLDS", None)
        if not isinstance(raw_test_folds, (list, tuple)) or not raw_test_folds:
            raise ValueError("LOBO_FOLDS 必须是非空 list/tuple。")
        if not isinstance(raw_val_folds, (list, tuple)) or len(raw_val_folds) != len(raw_test_folds):
            raise ValueError("LOBO_VAL_FOLDS 必须与 LOBO_FOLDS 等长。")
        if fold_index < 0 or fold_index >= len(raw_test_folds):
            raise ValueError(
                f"LOBO_FOLD_INDEX 必须在 [0, {len(raw_test_folds) - 1}] 内，但收到: {fold_index}"
            )
        raw_test = raw_test_folds[fold_index]
        raw_val = raw_val_folds[fold_index]
        if not isinstance(raw_test, dict) or not isinstance(raw_val, dict):
            raise ValueError("LOBO_FOLDS 与 LOBO_VAL_FOLDS 的每一折都必须是 dict。")
        test_bearings = {int(k): str(v).strip() for k, v in raw_test.items()}
        val_bearings = {int(k): str(v).strip() for k, v in raw_val.items()}
        expected_ids = list(range(self.num_classes))
        if sorted(test_bearings.keys()) != expected_ids or sorted(val_bearings.keys()) != expected_ids:
            raise ValueError(f"第 {fold_index + 1} 折必须为每个类别同时指定验证与测试轴承。")
        train_bearings: Dict[int, List[str]] = {}
        source_bearings: Dict[int, List[str]] = {}
        for class_id in expected_ids:
            test_code = test_bearings[class_id]
            val_code = val_bearings[class_id]
            all_codes = self.class_to_bearings[class_id]
            if test_code not in all_codes or val_code not in all_codes:
                raise ValueError(
                    f"第 {fold_index + 1} 折类别 {class_id} 的 val/test 轴承不属于 {all_codes}。"
                )
            if test_code == val_code:
                raise ValueError(f"第 {fold_index + 1} 折类别 {class_id} 的验证与测试轴承相同。")
            source_codes = [code for code in all_codes if code != test_code]
            train_codes = [code for code in all_codes if code not in {test_code, val_code}]
            if len(train_codes) != 3:
                raise ValueError(f"类别 {class_id} 应有 3 个训练轴承，但得到 {train_codes}。")
            train_bearings[class_id] = train_codes
            source_bearings[class_id] = source_codes
        return {
            "fold_index": int(fold_index),
            "test_bearings": test_bearings,
            "val_bearings": val_bearings,
            "train_bearings": train_bearings,
            "source_bearings": source_bearings,
        }

    # =====================================================================
    # 路径扫描与标签提取
    # =====================================================================

    @staticmethod
    def _natural_sort_key(text: str) -> List[Any]:
        return [
            int(piece) if piece.isdigit() else piece.lower()
            for piece in re.split(r"([0-9]+)", text)
        ]

    def _extract_condition(self, file_path: str) -> Optional[str]:
        """从文件路径中提取工况名称。"""
        normalized = file_path.replace("\\", "/")
        for condition in self.domain_conditions:
            if condition in normalized:
                return condition
        return None

    def _extract_label_code_and_condition(
        self,
        file_path: str,
    ) -> Tuple[int, Optional[str], Optional[str]]:
        """
        从路径中识别工况、类别和轴承代码。

        返回：
            (class_label, bearing_code, condition)
            未匹配时返回 (-1, None, None)
        """
        normalized_path = file_path.replace("\\", "/")
        basename = os.path.basename(file_path)

        # 提取工况
        condition = self._extract_condition(file_path)
        if condition is None:
            return -1, None, None

        # 匹配轴承代码
        codes = sorted(self.bearing_to_class.keys(), key=len, reverse=True)
        for bearing_code in codes:
            if bearing_code in basename:
                return int(self.bearing_to_class[bearing_code]), bearing_code, condition

        for bearing_code in codes:
            if bearing_code in normalized_path:
                return int(self.bearing_to_class[bearing_code]), bearing_code, condition

        return -1, None, None

    def _extract_label_and_code(
        self,
        file_path: str,
    ) -> Tuple[int, Optional[str]]:
        """
        旧接口兼容：仅返回 (label, bearing_code)。
        """
        label, code, _ = self._extract_label_code_and_condition(file_path)
        return label, code

    # =====================================================================
    # 文件扫描
    # =====================================================================

    def _scan_all_conditions(self) -> Dict[str, Dict[int, Dict[str, List[str]]]]:
        """
        扫描所有工况目录，返回嵌套字典。

        返回：
            {condition: {class_id: {bearing_code: [sorted_file_paths]}}}
        """
        if not os.path.isdir(self.root_dir):
            raise FileNotFoundError(
                f"root_dir 不存在或不是目录: {self.root_dir}\n请检查 config.DATA_DIR。"
            )

        # 初始化
        result: Dict[str, Dict[int, Dict[str, List[str]]]] = {}
        for condition in self.domain_conditions:
            result[condition] = {
                class_id: {bearing_code: [] for bearing_code in self.class_to_bearings[class_id]}
                for class_id in range(self.num_classes)
            }

        for root, _, files in os.walk(self.root_dir):
            for filename in files:
                if not filename.upper().endswith(".MAT"):
                    continue
                file_path = os.path.join(root, filename)
                label, bearing_code, condition = self._extract_label_code_and_condition(file_path)
                if label == -1 or bearing_code is None or condition is None:
                    continue
                if condition not in result:
                    continue
                if bearing_code not in result[condition].get(label, {}):
                    continue
                result[condition][label][bearing_code].append(file_path)

        # 自然排序
        for condition in self.domain_conditions:
            for class_id in range(self.num_classes):
                for bearing_code in self.class_to_bearings[class_id]:
                    result[condition][class_id][bearing_code] = sorted(
                        result[condition][class_id][bearing_code],
                        key=self._natural_sort_key,
                    )

        return result

    # =====================================================================
    # 坏文件记录
    # =====================================================================

    def _register_skipped_file(
        self,
        file_path: str,
        reason: str,
        error: Optional[Any] = None,
    ) -> None:
        label, bearing_code = self._extract_label_and_code(file_path)
        condition = self._extract_condition(file_path) or ""
        key = (file_path, reason, "" if error is None else str(error))
        if key in self._skipped_file_keys:
            return
        self._skipped_file_keys.add(key)
        row = {
            "condition": condition,
            "split": self.split,
            "label": int(label),
            "bearing_code": bearing_code or "UNKNOWN",
            "file_path": file_path,
            "reason": reason,
            "error": "" if error is None else str(error),
        }
        self.skipped_files.append(row)
        print(f"[SKIP] {file_path}")
        print(f"       Reason: {reason}")
        if error is not None:
            print(f"       Error: {error}")

    def _skip_or_raise(
        self,
        file_path: str,
        reason: str,
        error: Optional[Any] = None,
    ) -> Tuple[None, None]:
        if self.allow_skip_bad_files:
            self._register_skipped_file(file_path, reason, error)
            return None, None
        message = (
            f"文件读取失败且 ALLOW_SKIP_BAD_FILES=False: {file_path}\n原因: {reason}"
        )
        if error is not None:
            message += f"\n原始错误: {error}"
        raise RuntimeError(message)

    # =====================================================================
    # .mat 读取与信号处理
    # =====================================================================

    def _matlab_value_to_string(self, value: Any) -> str:
        if value is None:
            return ""
        try:
            arr = np.asarray(value).squeeze()
            if arr.size == 0:
                return ""
            if arr.dtype.kind in {"U", "S"}:
                return "".join(arr.reshape(-1).astype(str).tolist())
            if arr.dtype == object:
                parts = [self._matlab_value_to_string(item) for item in arr.reshape(-1)]
                return " ".join(part for part in parts if part)
            return str(arr.item() if arr.size == 1 else arr)
        except Exception:
            return str(value)

    @staticmethod
    def _safe_to_1d_float32(array_like: Any) -> np.ndarray:
        arr = np.asarray(array_like)
        if arr.dtype == object:
            pieces: List[np.ndarray] = []
            for item in arr.reshape(-1):
                item_arr = np.asarray(item).squeeze()
                if item_arr.size > 0:
                    pieces.append(item_arr.reshape(-1))
            if not pieces:
                return np.array([], dtype=np.float32)
            arr = np.concatenate(pieces, axis=0)
        else:
            arr = arr.squeeze()
        return np.ascontiguousarray(np.asarray(arr, dtype=np.float32).reshape(-1))

    def _load_mat(
        self,
        file_path: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """返回 vibration: (1, L), current: (IN_CHANNELS_CUR, L)"""
        try:
            data = sio.loadmat(file_path)
            struct_key = next(
                (key for key in data.keys() if not key.startswith("__")), None
            )
            if struct_key is None:
                return self._skip_or_raise(file_path, "未找到有效 struct_key")
            struct_arr = data[struct_key]
            if not isinstance(struct_arr, np.ndarray) or struct_arr.size == 0:
                return self._skip_or_raise(file_path, "struct 内容为空")
            struct_content = struct_arr[0, 0]
            if not (hasattr(struct_content, "dtype") and struct_content.dtype.names is not None):
                return self._skip_or_raise(file_path, "struct 格式异常")
            if "Y" not in struct_content.dtype.names:
                return self._skip_or_raise(file_path, "未找到 Y 字段")

            vibration: Optional[np.ndarray] = None
            current_channels: List[np.ndarray] = []

            for item in struct_content["Y"].flat:
                if not (hasattr(item, "dtype") and item.dtype.names is not None and "Data" in item.dtype.names):
                    continue
                channel_data = self._safe_to_1d_float32(item["Data"])
                if channel_data.size == 0:
                    continue
                name_str = ""
                if "Name" in item.dtype.names:
                    name_str = self._matlab_value_to_string(item["Name"]).lower()
                if "vibration" in name_str or "schwingung" in name_str:
                    vibration = channel_data
                elif "current" in name_str or "strom" in name_str:
                    current_channels.append(channel_data)

            in_channels_cur = int(getattr(self.config, "IN_CHANNELS_CUR", 2))
            if in_channels_cur <= 0:
                raise ValueError("IN_CHANNELS_CUR 必须大于 0。")
            if vibration is None:
                return self._skip_or_raise(file_path, "未找到 vibration/schwingung 通道")
            if len(current_channels) < in_channels_cur:
                return self._skip_or_raise(
                    file_path,
                    f"current/strom 通道不足；需要 {in_channels_cur} 个，但只找到 {len(current_channels)} 个。",
                )
            current_channels = current_channels[:in_channels_cur]
            min_len = min(int(vibration.shape[0]), *[int(channel.shape[0]) for channel in current_channels])
            if min_len < self.seq_len:
                return self._skip_or_raise(
                    file_path,
                    f"信号长度不足一个窗口: min_len={min_len}, SEQUENCE_LENGTH={self.seq_len}",
                )
            vibration_out = vibration[:min_len].reshape(1, -1).astype(np.float32)
            current_out = np.vstack(
                [channel[:min_len].reshape(1, -1) for channel in current_channels]
            ).astype(np.float32)
            return (
                np.ascontiguousarray(vibration_out),
                np.ascontiguousarray(current_out),
            )
        except Exception as exc:
            return self._skip_or_raise(file_path, "解析 .mat 文件异常", error=exc)

    def _process_channels(
        self,
        vibration: np.ndarray,
        current: np.ndarray,
        file_path: Optional[str] = None,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if vibration is None or current is None:
            return vibration, current
        try:
            if vibration.ndim != 2 or current.ndim != 2:
                raise ValueError(
                    f"vibration/current 必须是二维数组，但收到 {vibration.shape} 和 {current.shape}。"
                )
            if vibration.shape[1] != current.shape[1]:
                min_len = min(vibration.shape[1], current.shape[1])
                vibration = vibration[:, :min_len]
                current = current[:, :min_len]
            if self.filter_power_freq:
                current = filtfilt(self.notch_b, self.notch_a, current, axis=1).astype(np.float32)
            total_len = int(vibration.shape[1])
            if self.use_transient_rejection and self.transient_ratio > 0:
                transient_len = int(total_len * self.transient_ratio)
                remain_len = total_len - 2 * transient_len
                if remain_len < self.seq_len:
                    raise ValueError(
                        f"瞬态剔除后长度不足一个窗口: remain={remain_len}, seq_len={self.seq_len}"
                    )
                vibration = vibration[:, transient_len: total_len - transient_len]
                current = current[:, transient_len: total_len - transient_len]
            if vibration.shape[1] < self.seq_len or current.shape[1] < self.seq_len:
                raise ValueError(
                    f"预处理后信号长度不足: vib={vibration.shape[1]}, cur={current.shape[1]}, seq_len={self.seq_len}"
                )
            return (
                np.ascontiguousarray(vibration.astype(np.float32)),
                np.ascontiguousarray(current.astype(np.float32)),
            )
        except Exception as exc:
            if file_path is not None:
                return self._skip_or_raise(file_path, "信号预处理失败", error=exc)
            raise

    def _load_and_process_file(
        self,
        file_path: str,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        vibration, current = self._load_mat(file_path)
        if vibration is None or current is None:
            return None, None
        return self._process_channels(vibration, current, file_path=file_path)

    # =====================================================================
    # 窗口生成
    # =====================================================================

    def _get_window_starts(self, signal_length: int) -> np.ndarray:
        max_start = int(signal_length) - self.seq_len
        if max_start < 0:
            return np.array([], dtype=np.int64)
        return np.arange(0, max_start + 1, self.window_stride, dtype=np.int64)

    # =====================================================================
    # 文件验证（用于 file_level_fixed 模式）
    # =====================================================================

    def _validate_file_for_split(
        self,
        file_path: str,
        class_id: int,
        bearing_code: str,
        condition: str,
        original_file_idx: int,
    ) -> Optional[Dict[str, Any]]:
        """验证单个文件，返回窗口元数据或 None。"""
        vibration, current = self._load_and_process_file(file_path)
        if vibration is None or current is None:
            return None
        starts = self._get_window_starts(vibration.shape[1])
        if len(starts) == 0:
            self._register_skipped_file(
                file_path,
                f"无法生成窗口：signal_length={vibration.shape[1]}, SEQUENCE_LENGTH={self.seq_len}",
            )
            return None
        return {
            "class_id": int(class_id),
            "bearing_code": bearing_code,
            "condition": condition,
            "file_path": file_path,
            "original_file_idx": int(original_file_idx),
            "signal_length": int(vibration.shape[1]),
            "num_windows": int(len(starts)),
            "starts": starts,
        }

    # =====================================================================
    # file_level_fixed 模式：文件级固定划分 + 10% 随机采样
    # =====================================================================

    def _get_file_level_split_indices(self, total_files: int) -> Tuple[int, int, int]:
        """返回当前 split 对应的文件索引范围（0-based，左闭右开）。"""
        if self.split == "train":
            return 0, self.file_split_train
        elif self.split == "val":
            return self.file_split_train, self.file_split_train + self.file_split_val
        elif self.split == "test":
            start = self.file_split_train + self.file_split_val
            return start, start + self.file_split_test
        raise ValueError(f"未知 split: {self.split}")

    def _sample_windows_randomly(
        self,
        starts: np.ndarray,
        file_path: str,
        bearing_code: str,
        condition: str,
        file_seed: int,
    ) -> np.ndarray:
        """
        从窗口起始位置中固定随机种子无放回抽取指定比例。

        返回选中的 start 位置数组。
        """
        num_windows = len(starts)
        if num_windows == 0:
            return np.array([], dtype=np.int64)

        sample_count = max(1, int(round(num_windows * self.window_sampling_ratio)))
        if sample_count > num_windows:
            sample_count = num_windows

        rng = random.Random(file_seed)
        chosen_indices = sorted(rng.sample(range(num_windows), sample_count))
        return starts[chosen_indices]

    def _build_samples_file_level_fixed(self) -> None:
        """
        file_level_fixed 模式的主构建流程。

        1. 扫描所有工况的全部文件
        2. 对每个轴承—工况组合，按文件序号划分 train/val/test
        3. 对属于当前 split 的文件，验证并生成窗口元数据
        4. 按 10% 比例随机采样窗口
        5. 合并所有类别、轴承、工况的样本
        6. 固定随机打乱
        """
        # ---------- 扫描 ----------
        scanned = self._scan_all_conditions()

        # 打印扫描结果
        print("\n[SCAN] File scan results across all conditions:")
        for condition in self.domain_conditions:
            for class_id in range(self.num_classes):
                for bearing_code in self.class_to_bearings[class_id]:
                    count = len(scanned[condition][class_id][bearing_code])
                    print(
                        f"  {condition} | Class {class_id} | {bearing_code:>4s} | "
                        f"files={count}"
                    )

        # ---------- 文件级划分 ----------
        split_start, split_end = self._get_file_level_split_indices(20)
        print(f"\n[SPLIT] File-level split [{self.split.upper()}]: file indices [{split_start}, {split_end})")

        all_samples: List[Dict[str, Any]] = []
        total_windows_available = 0
        total_windows_sampled = 0

        for condition in self.domain_conditions:
            domain_label = int(self.domain_to_id.get(condition, 0))
            for class_id in range(self.num_classes):
                for bearing_code in self.class_to_bearings[class_id]:
                    file_paths = scanned[condition][class_id][bearing_code]

                    if len(file_paths) < split_end:
                        msg = (
                            f"{condition} / Class {class_id} / {bearing_code} "
                            f"仅有 {len(file_paths)} 个文件，但需要至少 {split_end} 个。"
                        )
                        if self.raise_if_insufficient_valid_files:
                            raise RuntimeError(msg)
                        print(f"[WARN] {msg}")
                        continue

                    # 当前 split 对应的文件
                    split_files = file_paths[split_start:split_end]

                    for local_idx, file_path in enumerate(split_files):
                        original_idx = split_start + local_idx

                        info = self._validate_file_for_split(
                            file_path=file_path,
                            class_id=class_id,
                            bearing_code=bearing_code,
                            condition=condition,
                            original_file_idx=original_idx,
                        )
                        if info is None:
                            continue

                        # 固定种子随机采样窗口
                        file_seed = (
                            self.window_sampling_seed
                            + hash(condition) % 1_000_007
                            + class_id * 10_007
                            + self.bearing_to_id.get(bearing_code, 0) * 1_009
                            + original_idx * 101
                            + {"train": 1, "val": 2, "test": 3}[self.split] * 1_000_009
                        )
                        chosen_starts = self._sample_windows_randomly(
                            starts=info["starts"],
                            file_path=file_path,
                            bearing_code=bearing_code,
                            condition=condition,
                            file_seed=file_seed,
                        )

                        total_windows_available += info["num_windows"]
                        total_windows_sampled += len(chosen_starts)

                        for start in chosen_starts:
                            all_samples.append({
                                "split": self.split,
                                "label": int(class_id),
                                "class_name": self.class_names[class_id],
                                "bearing_code": bearing_code,
                                "bearing_id": int(self.bearing_to_id.get(bearing_code, 0)),
                                "condition": condition,
                                "domain_label": int(domain_label),
                                "file_path": file_path,
                                "original_file_idx": int(original_idx),
                                "start": int(start),
                                "end": int(start) + self.seq_len,
                            })

        # ---------- 统计 ----------
        print(f"\n[STATS] Window stats: total_available={total_windows_available}, sampled={total_windows_sampled}")
        print(f"        Sampling ratio: {100.0 * total_windows_sampled / max(1, total_windows_available):.1f}%")

        # 按类别统计
        for class_id in range(self.num_classes):
            class_samples = [s for s in all_samples if s["label"] == class_id]
            bearings = sorted(set(s["bearing_code"] for s in class_samples), key=self._natural_sort_key)
            conditions = sorted(set(s["condition"] for s in class_samples))
            print(
                f"  Class {class_id} ({self.class_names[class_id]}): "
                f"samples={len(class_samples)}, bearings={bearings}, conditions={conditions}"
            )

        # ---------- 固定打乱 ----------
        rng_all = random.Random(
            self.seed
            + {"train": 1_000_009, "val": 2_000_011, "test": 3_000_017}[self.split]
        )
        rng_all.shuffle(all_samples)
        self.samples = all_samples

        print(f"\n[DONE] [{self.split.upper()}] Total samples: {len(self.samples)}")
        self._save_manifest()
        self._save_skipped_files_log()

    # =====================================================================
    # cross_condition_transfer 模式：单源 → 单目标跨工况迁移
    # =====================================================================

    def _print_cross_condition_header(self) -> None:
        print("\n" + "=" * 100)
        print(
            f"[{self.split.upper()}] Building PU Dataset | "
            f"Cross-Condition Transfer: {self.transfer_source} -> {self.transfer_target}"
        )
        print("-" * 100)
        print(f"Root dir:              {self.root_dir}")
        print(f"Source condition:      {self.transfer_source}")
        print(f"Target condition:      {self.transfer_target}")
        print(f"Split mode:            {self.split_mode}")
        print(f"Window length:         {self.seq_len}")
        print(f"Window stride:         {self.window_stride}")
        print(f"Sampling ratio:        {self.window_sampling_ratio}")
        print(f"Sampling seed:         {self.window_sampling_seed}")
        print(f"Normalization:         {self.normalization}")
        print("=" * 100)

    def _build_samples_cross_condition(self) -> None:
        """
        跨工况迁移主构建流程。

        1. 扫描所有工况文件
        2. 根据 split 选择数据来源：
           - train: 源工况，每个轴承前 15 个文件
           - val:   源工况，每个轴承后 5 个文件
           - test:  目标工况，每个轴承全部 20 个文件（严格隔离）
        3. 每个文件：窗口划分（1024/1024）+ 10% 随机采样
        4. 合并所有类别、轴承的样本
        5. 固定随机打乱
        """
        source_train_files = int(getattr(
            self.config, "CROSS_CONDITION_SOURCE_TRAIN_FILES", 15
        ))
        source_val_files = int(getattr(
            self.config, "CROSS_CONDITION_SOURCE_VAL_FILES", 5
        ))
        target_test_files = int(getattr(
            self.config, "CROSS_CONDITION_TARGET_TEST_FILES", 20
        ))

        # ---------- 扫描 ----------
        scanned = self._scan_all_conditions()

        # ---------- 按 split 确定数据来源 ----------
        if self.split == "train":
            active_condition = self.transfer_source
            file_start = 0
            file_end = source_train_files
        elif self.split == "val":
            active_condition = self.transfer_source
            file_start = source_train_files
            file_end = source_train_files + source_val_files
        elif self.split == "test":
            active_condition = self.transfer_target
            file_start = 0
            file_end = target_test_files
        else:
            raise ValueError(f"未知 split: {self.split}")

        print(f"\n[SPLIT] [{self.split.upper()}] Active condition: {active_condition}")
        print(f"        File range: [{file_start}, {file_end})")

        # ---------- 构建样本 ----------
        all_samples: List[Dict[str, Any]] = []
        total_windows_available = 0
        total_windows_sampled = 0

        for class_id in range(self.num_classes):
            for bearing_code in self.class_to_bearings[class_id]:
                file_paths = scanned[active_condition][class_id][bearing_code]

                if len(file_paths) < file_end:
                    msg = (
                        f"{active_condition} / Class {class_id} / {bearing_code} "
                        f"仅有 {len(file_paths)} 个文件，但需要至少 {file_end} 个。"
                    )
                    if self.raise_if_insufficient_valid_files:
                        raise RuntimeError(msg)
                    print(f"[WARN] {msg}")
                    continue

                # 当前 split 对应的文件
                split_files = file_paths[file_start:file_end]

                for local_idx, file_path in enumerate(split_files):
                    original_idx = file_start + local_idx

                    info = self._validate_file_for_split(
                        file_path=file_path,
                        class_id=class_id,
                        bearing_code=bearing_code,
                        condition=active_condition,
                        original_file_idx=original_idx,
                    )
                    if info is None:
                        continue

                    # 固定种子随机采样窗口
                    file_seed = (
                        self.window_sampling_seed
                        + hash(active_condition) % 1_000_007
                        + class_id * 10_007
                        + self.bearing_to_id.get(bearing_code, 0) * 1_009
                        + original_idx * 101
                        + {"train": 1, "val": 2, "test": 3}[self.split] * 1_000_009
                    )
                    chosen_starts = self._sample_windows_randomly(
                        starts=info["starts"],
                        file_path=file_path,
                        bearing_code=bearing_code,
                        condition=active_condition,
                        file_seed=file_seed,
                    )

                    total_windows_available += info["num_windows"]
                    total_windows_sampled += len(chosen_starts)

                    for start in chosen_starts:
                        all_samples.append({
                            "split": self.split,
                            "label": int(class_id),
                            "class_name": self.class_names[class_id],
                            "bearing_code": bearing_code,
                            "bearing_id": int(self.bearing_to_id.get(bearing_code, 0)),
                            "condition": active_condition,
                            "domain_label": int(self.domain_to_id.get(active_condition, 0)),
                            "file_path": file_path,
                            "original_file_idx": int(original_idx),
                            "start": int(start),
                            "end": int(start) + self.seq_len,
                        })

        # ---------- 统计 ----------
        print(f"\n[STATS] Window stats: total_available={total_windows_available}, sampled={total_windows_sampled}")
        print(f"        Sampling ratio: {100.0 * total_windows_sampled / max(1, total_windows_available):.1f}%")

        for class_id in range(self.num_classes):
            class_samples = [s for s in all_samples if s["label"] == class_id]
            bearings = sorted(set(s["bearing_code"] for s in class_samples), key=self._natural_sort_key)
            print(
                f"  Class {class_id} ({self.class_names[class_id]}): "
                f"samples={len(class_samples)}, bearings={bearings}"
            )

        # ---------- 固定打乱 ----------
        rng_all = random.Random(
            self.seed
            + {"train": 1_000_009, "val": 2_000_011, "test": 3_000_017}[self.split]
        )
        rng_all.shuffle(all_samples)
        self.samples = all_samples

        print(f"\n[DONE] [{self.split.upper()}] Total samples: {len(self.samples)}")
        self._save_manifest()
        self._save_skipped_files_log()

    # =====================================================================
    # leave_one_bearing_out 旧协议构建（兼容保留）
    # =====================================================================

    def _build_dataset_legacy(self) -> None:
        """旧 LOBO 协议构建流程（兼容保留）。"""
        # 此处仅作桩实现，完整旧逻辑请在需要时从 git 历史恢复。
        raise NotImplementedError(
            "leave_one_bearing_out 旧协议在当前版本中已移除。"
            "请使用 file_level_fixed 模式，或从 git 历史恢复旧代码。"
        )

    # =====================================================================
    # 主构建流程
    # =====================================================================

    def _build_dataset(self) -> None:
        if self.split_mode == "file_level_fixed":
            self._print_file_level_header()
            self._build_samples_file_level_fixed()
        elif self.split_mode == "cross_condition_transfer":
            self._print_cross_condition_header()
            self._build_samples_cross_condition()
        else:
            self._build_dataset_legacy()

    def _print_file_level_header(self) -> None:
        print("\n" + "=" * 100)
        print(f"[{self.split.upper()}] Building PU Dataset | File-level Fixed Split Protocol")
        print("-" * 100)
        print(f"Root dir:              {self.root_dir}")
        print(f"Conditions:            {self.domain_conditions}")
        print(f"Split mode:            {self.split_mode}")
        print(f"Sequence length:       {self.seq_len}")
        print(f"Window stride:         {self.window_stride}")
        print(f"File split:            train={self.file_split_train}, val={self.file_split_val}, test={self.file_split_test}")
        print(f"Window sampling ratio: {self.window_sampling_ratio}")
        print(f"Window sampling seed:  {self.window_sampling_seed}")
        print(f"Normalization:         {self.normalization}")
        print(f"Return domain label:   {self.return_domain_label}")
        print(f"Return metadata:       {self.return_sample_metadata}")
        print(f"Domain augmentation:   {self.enable_domain_augment_for_this_dataset}")
        print("=" * 100)

    # =====================================================================
    # Manifest / skipped files 保存
    # =====================================================================

    def _manifest_path(self) -> str:
        processed_dir = str(getattr(self.config, "PROCESSED_DATA_PATH", "data/processed/"))
        os.makedirs(processed_dir, exist_ok=True)
        protocol = str(getattr(self.config, "DATA_PROTOCOL", "pu_file_level_fixed"))
        filename = (
            f"{protocol}_{self.split}_"
            f"seed{self.seed}_len{self.seq_len}_stride{self.window_stride}_"
            f"ratio{self.window_sampling_ratio}_manifest.csv"
        )
        return os.path.join(processed_dir, filename)

    def _save_manifest(self) -> None:
        path = self._manifest_path()
        fieldnames = [
            "split", "condition", "domain_label", "label", "class_name",
            "bearing_code", "bearing_id", "file_path", "original_file_idx",
            "start", "end",
        ]
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for sample in self.samples:
                writer.writerow({key: sample.get(key, "") for key in fieldnames})
        print(f"[MANIFEST] Sample manifest saved: {path}")

    def _skipped_files_path(self) -> str:
        log_dir = str(getattr(self.config, "SKIPPED_FILES_LOG_DIR", "results/skipped_files"))
        os.makedirs(log_dir, exist_ok=True)
        base_name = str(getattr(self.config, "SKIPPED_FILES_LOG_NAME", "pu_skipped_files.csv"))
        stem, ext = os.path.splitext(base_name)
        ext = ext or ".csv"
        filename = f"{stem}_{self.split}_seed{self.seed}{ext}"
        return os.path.join(log_dir, filename)

    def _save_skipped_files_log(self) -> None:
        if not self.log_skipped_files:
            return
        path = self._skipped_files_path()
        fieldnames = ["condition", "split", "label", "bearing_code", "file_path", "reason", "error"]
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.skipped_files:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        print(f"[SKIPPED_LOG] Skipped files log saved: {path} | skipped={len(self.skipped_files)}")

    # =====================================================================
    # 归一化与增强（保留接口，增强均已关闭）
    # =====================================================================

    @staticmethod
    def _normalize_instance_zscore(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-8)

    def _apply_normalization(
        self,
        vibration: torch.Tensor,
        current: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.normalization == "none":
            return vibration, current
        if self.normalization == "instance_zscore":
            return (
                self._normalize_instance_zscore(vibration),
                self._normalize_instance_zscore(current),
            )
        raise ValueError(f"未知 NORMALIZATION: {self.normalization}")

    # =====================================================================
    # PyTorch Dataset API
    # =====================================================================

    def __len__(self) -> int:
        return len(self.samples)

    def _get_file_from_cache(
        self,
        file_path: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if file_path in self._file_cache:
            vibration, current = self._file_cache.pop(file_path)
            self._file_cache[file_path] = (vibration, current)
            return vibration, current
        vibration, current = self._load_and_process_file(file_path)
        if vibration is None or current is None:
            raise RuntimeError(f"读取样本文件失败: {file_path}")
        if self.file_cache_max_files > 0:
            self._file_cache[file_path] = (vibration, current)
            while len(self._file_cache) > self.file_cache_max_files:
                self._file_cache.popitem(last=False)
        return vibration, current

    def __getitem__(self, index: int):
        sample = self.samples[index]
        file_path = sample["file_path"]
        start = int(sample["start"])
        end = int(sample["end"])
        label = int(sample["label"])
        domain_label = int(sample.get("domain_label", 0))
        bearing_id = int(sample.get("bearing_id", 0))

        vibration, current = self._get_file_from_cache(file_path)
        if end > vibration.shape[1] or end > current.shape[1]:
            raise RuntimeError(
                f"窗口越界: {file_path}, start={start}, end={end}, "
                f"vib_len={vibration.shape[1]}, cur_len={current.shape[1]}"
            )

        vibration_crop = vibration[:, start:end].copy()
        current_crop = current[:, start:end].copy()
        if vibration_crop.shape[1] != self.seq_len or current_crop.shape[1] != self.seq_len:
            raise RuntimeError(
                f"窗口长度异常: {file_path}, "
                f"vibration={vibration_crop.shape}, current={current_crop.shape}, "
                f"expected={self.seq_len}"
            )

        vibration_tensor = torch.from_numpy(vibration_crop).float()
        current_tensor = torch.from_numpy(current_crop).float()
        label_tensor = torch.tensor(label, dtype=torch.long)
        domain_tensor = torch.tensor(domain_label, dtype=torch.long)
        bearing_tensor = torch.tensor(bearing_id, dtype=torch.long)

        vibration_tensor, current_tensor = self._apply_normalization(
            vibration_tensor, current_tensor,
        )

        if self.return_sample_metadata:
            return (
                vibration_tensor, current_tensor, label_tensor,
                domain_tensor, bearing_tensor, file_path,
            )
        if self.return_domain_label:
            return vibration_tensor, current_tensor, label_tensor, domain_tensor
        return vibration_tensor, current_tensor, label_tensor
