"""
Ottawa (UORED-VAFCLS) 数据集配置（统一协议：单条10秒记录内部时序划分）

协议：
    Train 5.4 s → 隔离区 0.5 s → Val 1.8 s → 隔离区 0.5 s → Test 1.8 s
    扣除两个 0.5 s 隔离区后，有效数据为 9 秒，按 6∶2∶2 分配。
    每条10秒记录固定生成：Train 60 / Val 20 / Test 20 个短样本。

模态：
    模态1：第1列振动
    模态2：第2列声音
    采样率：42000 Hz

五分类：
    0：健康
    1：内圈故障
    2：外圈故障
    3：滚动体故障
    4：保持架故障

每类5个轴承文件（只使用完全故障 _2），按 (class_id, bearing_id) 为键独立处理。
"""

import torch


class OttawaConfig:
    # ============================================================
    # 模态通道设置
    # ============================================================
    IN_CHANNELS_VIB = 1               # 模态1: 振动（第1列）
    IN_CHANNELS_ACOUSTIC = 1          # 模态2: 声音（第2列）
    IN_CHANNELS_MODALITY_1 = IN_CHANNELS_VIB
    IN_CHANNELS_MODALITY_2 = IN_CHANNELS_ACOUSTIC

    MODALITY_1_NAME = "Ottawa_Vibration"
    MODALITY_2_NAME = "Ottawa_Acoustic"

    # ============================================================
    # 采样与序列长度
    # ============================================================
    SAMPLE_RATE = 42000
    SEQUENCE_LENGTH = 1024

    # ============================================================
    # 统一划分协议参数
    # ============================================================
    SPLIT_TRAIN_RATIO = 0.6
    SPLIT_VAL_RATIO = 0.2
    SPLIT_TEST_RATIO = 0.2
    DEAD_ZONE_SECONDS = 0.5

    # 时间划分 (秒)
    RECORD_DURATION = 10.0
    TRAIN_DURATION = 5.4
    DEAD_ZONE_1_START = 5.4
    DEAD_ZONE_1_END = 5.9
    VAL_DURATION_START = 5.9
    VAL_DURATION_END = 7.7
    DEAD_ZONE_2_START = 7.7
    DEAD_ZONE_2_END = 8.2
    TEST_DURATION_START = 8.2
    TEST_DURATION_END = 10.0

    # 每条记录固定生成样本数
    SAMPLES_PER_RECORD = 100
    TRAIN_SAMPLES_PER_RECORD = 60
    VAL_SAMPLES_PER_RECORD = 20
    TEST_SAMPLES_PER_RECORD = 20

    # ============================================================
    # 五分类定义
    # ============================================================
    CLASS_NAMES = {
        0: "Healthy",
        1: "Inner_Race_Fault",
        2: "Outer_Race_Fault",
        3: "Ball_Fault",
        4: "Cage_Fault",
    }

    # 每类5个轴承文件（只使用完全故障 _2）
    CLASS_FILES = {
        0: ["H_1_0", "H_2_0", "H_3_0", "H_4_0", "H_5_0"],
        1: ["I_1_2", "I_2_2", "I_3_2", "I_4_2", "I_5_2"],
        2: ["O_6_2", "O_7_2", "O_8_2", "O_9_2", "O_10_2"],
        3: ["B_11_2", "B_12_2", "B_13_2", "B_14_2", "B_15_2"],
        4: ["C_16_2", "C_17_2", "C_18_2", "C_19_2", "C_20_2"],
    }

    # 文件名 → class_id 映射（用于扫描目录时快速匹配）
    DATASET_CLASS_MAP = {
        # 健康
        "H_1_0": 0, "H_2_0": 0, "H_3_0": 0, "H_4_0": 0, "H_5_0": 0,
        # 内圈故障
        "I_1_2": 1, "I_2_2": 1, "I_3_2": 1, "I_4_2": 1, "I_5_2": 1,
        # 外圈故障
        "O_6_2": 2, "O_7_2": 2, "O_8_2": 2, "O_9_2": 2, "O_10_2": 2,
        # 滚动体故障
        "B_11_2": 3, "B_12_2": 3, "B_13_2": 3, "B_14_2": 3, "B_15_2": 3,
        # 保持架故障
        "C_16_2": 4, "C_17_2": 4, "C_18_2": 4, "C_19_2": 4, "C_20_2": 4,
    }

    # 每个文件的 bearing_id（用于分组评价）
    FILE_BEARING_MAP = {
        "H_1_0": "H_1", "H_2_0": "H_2", "H_3_0": "H_3", "H_4_0": "H_4", "H_5_0": "H_5",
        "I_1_2": "I_1", "I_2_2": "I_2", "I_3_2": "I_3", "I_4_2": "I_4", "I_5_2": "I_5",
        "O_6_2": "O_6", "O_7_2": "O_7", "O_8_2": "O_8", "O_9_2": "O_9", "O_10_2": "O_10",
        "B_11_2": "B_11", "B_12_2": "B_12", "B_13_2": "B_13", "B_14_2": "B_14", "B_15_2": "B_15",
        "C_16_2": "C_16", "C_17_2": "C_17", "C_18_2": "C_18", "C_19_2": "C_19", "C_20_2": "C_20",
    }

    # 给每个 file_key 分配一个 bearing_id
    BEARING_TO_ID = {
        "H_1": 0, "H_2": 1, "H_3": 2, "H_4": 3, "H_5": 4,
        "I_1": 5, "I_2": 6, "I_3": 7, "I_4": 8, "I_5": 9,
        "O_6": 10, "O_7": 11, "O_8": 12, "O_9": 13, "O_10": 14,
        "B_11": 15, "B_12": 16, "B_13": 17, "B_14": 18, "B_15": 19,
        "C_16": 20, "C_17": 21, "C_18": 22, "C_19": 23, "C_20": 24,
    }

    NUM_CLASSES = len(CLASS_NAMES)
    NUM_FILES_PER_CLASS = 5

    # ============================================================
    # 归一化方案
    # ============================================================
    NORMALIZATION = "train_stats"
    NORM_MEAN_VIB = None
    NORM_STD_VIB = None
    NORM_MEAN_ACOUSTIC = None
    NORM_STD_ACOUSTIC = None

    # ============================================================
    # 数据增强 — 第一版关闭
    # ============================================================
    TRAIN_NOISE_AUGMENT = False
    TRAIN_NOISE_SNR_MIN = 0
    TRAIN_NOISE_SNR_MAX = 20
    TRANSIENT_RATIO = 0.0
    FILTER_POWER_FREQ = False

    # ============================================================
    # 训练配置
    # ============================================================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 64
    GRAD_ACCUMULATION_STEPS = 1
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    TOTAL_EPOCHS = 200
    PATIENCE = 15
    ETA_MIN = 1e-6
    MAX_GRAD_NORM = 1.0
    GRAD_CLIP_NORM = 1.0

    MODEL_SELECTION_METRIC = "val_macro_f1"
    MODEL_SELECTION_TIE_BREAKER = "val_loss"

    # ============================================================
    # DataLoader 设置
    # ============================================================
    NUM_WORKERS = 4
    PIN_MEMORY = True
    DROP_LAST_TRAIN = False

    # ============================================================
    # 路径
    # ============================================================
    DATA_DIR_OTTAWA = "data/raw/ottawa"
    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR = "results/ottawa"

    # ============================================================
    # 模型架构参数
    # ============================================================
    HIDDEN_DIM = 64
    CNN_DROPOUT = 0.15
    ATTENTION_HEADS = 4
    ATTENTION_DROPOUT = 0.1
    FUSION_TYPE = "gated"
    USE_GATED_FUSION = True
    FUSION_INIT_BIAS = 0.0
    USE_BIMAMBA = True
    MAMBA_D_STATE = 16
    MAMBA_D_CONV = 4
    MAMBA_EXPAND = 2
    MAMBA_DROPOUT = 0.15
    USE_MOE = True
    MOE_NUM_EXPERTS = 3
    MOE_TOP_K = 2
    MOE_DROPOUT = 0.15
    MOE_EXPERT_HIDDEN = None
    MOE_BALANCE_ALPHA = 0.01
    CLASSIFIER_HIDDEN_DIM = 128
    CLASSIFIER_DROPOUT = 0.50
    CLASSIFIER_POOLING = "mean"
    LABEL_SMOOTHING = 0.05
    ACTIVE_MODALITIES = "both"

    WINDOW_SAMPLING_SEED = 42
    DATA_SPLIT_SEED = 42
    MODEL_SEED = 42

    # ============================================================
    # 子目录映射（Ottawa 数据按故障类型分目录）
    # ============================================================
    CLASS_SUBDIRS = {
        0: "1_Healthy",
        1: "2_Inner_Race_Faults",
        2: "3_Outer_Race_Faults",
        3: "4_Ball_Faults",
        4: "5_Cage_Faults",
    }
