"""
BJTU-RAO 转向架数据集配置（统一协议：单条10秒记录内部时序划分）

协议：
    Train 5.4 s → 隔离区 0.5 s → Val 1.8 s → 隔离区 0.5 s → Test 1.8 s
    扣除两个 0.5 s 隔离区后，有效数据为 9 秒，按 6∶2∶2 分配。
    每条10秒记录固定生成：Train 60 / Val 20 / Test 20 个短样本。

模态：
    模态1：CH1、CH2、CH3，驱动电机三向振动
    模态2：CH7、CH8、CH9，三相电流
    采样率：64000 Hz

分类：
    0：M0 G0 LA0 RA0，正常
    1：M1 G0 LA0 RA0，短路
    2：M2 G0 LA0 RA0，断条
    3：M3 G0 LA0 RA0，电机轴承故障
    4：M4 G0 LA0 RA0，轴弯曲

工况：全部9种工况 (Sample_1 ~ Sample_9)，多工况混合实验。
"""

import torch


class BJTUConfig:
    # ============================================================
    # 模态通道设置
    # ============================================================
    IN_CHANNELS_VIB = 3               # 模态1: CH1+CH2+CH3 电机三向振动
    IN_CHANNELS_CUR = 3               # 模态2: CH7+CH8+CH9 三相电流
    IN_CHANNELS_MODALITY_1 = IN_CHANNELS_VIB
    IN_CHANNELS_MODALITY_2 = IN_CHANNELS_CUR

    MODALITY_1_NAME = "BJTU_Vibration"
    MODALITY_2_NAME = "BJTU_Current"

    # CSV 列名映射（按名称读取，不依赖列位置）
    VIB_CHANNEL_NAMES = ["CH1", "CH2", "CH3"]
    CUR_CHANNEL_NAMES = ["CH7", "CH8", "CH9"]

    # ============================================================
    # 采样与序列长度
    # ============================================================
    SAMPLE_RATE = 64000
    SEQUENCE_LENGTH = 1024

    # ============================================================
    # 统一划分协议参数
    # ============================================================
    SPLIT_TRAIN_RATIO = 0.6           # 有效数据中 Train 占比
    SPLIT_VAL_RATIO = 0.2             # 有效数据中 Val 占比
    SPLIT_TEST_RATIO = 0.2            # 有效数据中 Test 占比
    DEAD_ZONE_SECONDS = 0.5           # 隔离区时长（秒）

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
    # 全部9种工况（多工况混合实验，非跨工况迁移）
    # ============================================================
    DOMAIN_CONDITIONS = [
        "Sample_1", "Sample_2", "Sample_3",
        "Sample_4", "Sample_5", "Sample_6",
        "Sample_7", "Sample_8", "Sample_9",
    ]
    NUM_DOMAINS = len(DOMAIN_CONDITIONS)

    # 工况编号映射
    DOMAIN_TO_ID = {cond: idx for idx, cond in enumerate(DOMAIN_CONDITIONS)}
    ID_TO_DOMAIN = {idx: cond for idx, cond in enumerate(DOMAIN_CONDITIONS)}

    # ============================================================
    # 类别映射（电机子任务5分类）
    # ============================================================
    DATASET_CLASS_MAP = {
        "M0_G0_LA0_RA0": 0,
        "M1_G0_LA0_RA0": 1,
        "M2_G0_LA0_RA0": 2,
        "M3_G0_LA0_RA0": 3,
        "M4_G0_LA0_RA0": 4,
    }

    CLASS_NAMES = {
        0: "Normal",
        1: "Short_Circuit",
        2: "Broken_Bar",
        3: "Motor_Bearing_Fault",
        4: "Shaft_Bending",
    }

    NUM_CLASSES = len(DATASET_CLASS_MAP)

    # ============================================================
    # 归一化方案
    # ============================================================
    NORMALIZATION = "train_stats"     # 使用训练段统计量（不采用 instance_zscore）
    # 将保存到 checkpoint 的归一化统计量
    NORM_MEAN_VIB = None              # 训练时自动计算
    NORM_STD_VIB = None
    NORM_MEAN_CUR = None
    NORM_STD_CUR = None

    # ============================================================
    # 数据增强 — 第一版关闭
    # ============================================================
    TRAIN_NOISE_AUGMENT = False
    TRAIN_NOISE_SNR_MIN = 0
    TRAIN_NOISE_SNR_MAX = 20
    TRANSIENT_RATIO = 0.0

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

    # 模型选择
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
    DATA_DIR_BJTU = "data/raw/bjtu"
    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR = "results/bjtu"

    # ============================================================
    # 模型架构参数（传递给 core_model）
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

    # 杂项
    WINDOW_SAMPLING_SEED = 42
    DATA_SPLIT_SEED = 42
    MODEL_SEED = 42
