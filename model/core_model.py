# 文件路径：code/model/core_model.py

import torch
import torch.nn as nn

from code.model.feature_extraction import Dual_CNN_Extractor
from code.model.cross_modal import CrossModalAttention
from code.model.moe import BiMamba, LightMoE
from code.model.heads import ClassificationHead


class DualModalFaultDiagnosis(nn.Module):
    """
    双模态故障诊断网络。

    当前版本服务于 PU 四工况多工况 / 跨工况 / 消融实验：

    1. 支持双模态和单模态消融：
        - both
        - modality_1_only
        - modality_2_only

    2. 支持融合模块消融：
        - gated  : 可学习门控融合
        - average: 简单平均融合

    3. 支持结构消融：
        - USE_BIMAMBA=True/False
        - USE_MOE=True/False

    4. 支持 SupCon：
        - 默认 forward 仍返回 (logits, gate_probs)，兼容旧训练代码；
        - 当 return_features=True 时，额外返回分类头之前的 pooled feature：
              logits, gate_probs, pooled_features
        - pooled_features 才用于 SupervisedContrastiveLoss，不使用 logits 做 SupCon。
    """

    VALID_MODALITIES = {"both", "modality_1_only", "modality_2_only"}
    VALID_FUSION_TYPES = {"gated", "average"}

    def __init__(
        self,
        config,
        use_bimamba=None,
        use_moe=None,
        active_modalities=None,
        fusion_type=None,
    ):
        super().__init__()

        self.config = config

        self.use_bimamba = (
            bool(use_bimamba)
            if use_bimamba is not None
            else bool(getattr(config, "USE_BIMAMBA", True))
        )

        self.use_moe = (
            bool(use_moe)
            if use_moe is not None
            else bool(getattr(config, "USE_MOE", True))
        )

        self.active_modalities = (
            active_modalities
            if active_modalities is not None
            else getattr(config, "ACTIVE_MODALITIES", "both")
        )

        if self.active_modalities not in self.VALID_MODALITIES:
            raise ValueError(
                f"active_modalities 必须是 {sorted(self.VALID_MODALITIES)} 之一，"
                f"但收到: {self.active_modalities}"
            )

        # ------------------------------------------------------------
        # Fusion setting
        # ------------------------------------------------------------
        if fusion_type is None:
            fusion_type = getattr(config, "FUSION_TYPE", None)

        if fusion_type is None:
            # 兼容旧配置。
            fusion_type = "gated" if bool(getattr(config, "USE_GATED_FUSION", True)) else "average"

        self.fusion_type = str(fusion_type)

        if self.fusion_type not in self.VALID_FUSION_TYPES:
            raise ValueError(
                f"fusion_type 必须是 {sorted(self.VALID_FUSION_TYPES)} 之一，"
                f"但收到: {self.fusion_type}"
            )

        if self.active_modalities != "both" and self.fusion_type != "gated":
            # 单模态时 fusion_type 实际不会被使用，这里不报错，只保留配置值。
            pass

        # ------------------------------------------------------------
        # Dimensions
        # ------------------------------------------------------------
        self.feature_dim = int(getattr(config, "HIDDEN_DIM", 64))
        self.fused_dim = self.feature_dim

        if self.feature_dim <= 0:
            raise ValueError(
                f"HIDDEN_DIM 必须大于 0，但收到: {self.feature_dim}"
            )

        in_channels_m1 = int(getattr(config, "IN_CHANNELS_MODALITY_1", 1))
        in_channels_m2 = int(getattr(config, "IN_CHANNELS_MODALITY_2", 2))
        num_classes = int(getattr(config, "NUM_CLASSES", 9))
        attention_heads = int(getattr(config, "ATTENTION_HEADS", 4))

        if in_channels_m1 <= 0:
            raise ValueError(
                f"IN_CHANNELS_MODALITY_1 必须大于 0，但收到: {in_channels_m1}"
            )

        if in_channels_m2 <= 0:
            raise ValueError(
                f"IN_CHANNELS_MODALITY_2 必须大于 0，但收到: {in_channels_m2}"
            )

        if num_classes <= 1:
            raise ValueError(
                f"NUM_CLASSES 必须大于 1，但收到: {num_classes}"
            )

        if attention_heads <= 0:
            raise ValueError(
                f"ATTENTION_HEADS 必须大于 0，但收到: {attention_heads}"
            )

        if self.fused_dim % attention_heads != 0:
            raise ValueError(
                f"HIDDEN_DIM={self.fused_dim} 必须能被 ATTENTION_HEADS={attention_heads} 整除。"
            )

        # ------------------------------------------------------------
        # Stage 1: CNN feature extractor
        # ------------------------------------------------------------
        self.feature_extractor = Dual_CNN_Extractor(
            in_channels_mod1=in_channels_m1,
            in_channels_mod2=in_channels_m2,
            out_channels=self.feature_dim,
            dropout=float(getattr(config, "CNN_DROPOUT", 0.1)),
        )

        # ------------------------------------------------------------
        # Stage 2: fusion
        # ------------------------------------------------------------
        if self.active_modalities == "both" and self.fusion_type == "gated":
            self.cross_attention = CrossModalAttention(
                d_model=self.fused_dim,
                dropout=float(getattr(config, "ATTENTION_DROPOUT", 0.1)),
            )

            # 兼容 Config.FUSION_INIT_BIAS。
            init_bias = float(getattr(config, "FUSION_INIT_BIAS", 0.0))
            if hasattr(self.cross_attention, "gate_fc") and self.cross_attention.gate_fc.bias is not None:
                nn.init.constant_(self.cross_attention.gate_fc.bias, init_bias)
        else:
            self.cross_attention = None

        # ------------------------------------------------------------
        # Stage 3: temporal modeling
        # ------------------------------------------------------------
        if self.use_bimamba:
            self.bimamba = BiMamba(
                d_model=self.fused_dim,
                d_state=int(getattr(config, "MAMBA_D_STATE", 16)),
                d_conv=int(getattr(config, "MAMBA_D_CONV", 4)),
                expand=int(getattr(config, "MAMBA_EXPAND", 2)),
                dropout=float(getattr(config, "MAMBA_DROPOUT", 0.1)),
            )
        else:
            self.bimamba = nn.Identity()

        # ------------------------------------------------------------
        # Stage 4: MoE or static MLP
        # ------------------------------------------------------------
        if self.use_moe:
            self.moe = LightMoE(
                d_model=self.fused_dim,
                num_experts=int(getattr(config, "MOE_NUM_EXPERTS", 3)),
                top_k=int(getattr(config, "MOE_TOP_K", 2)),
                dropout=float(getattr(config, "MOE_DROPOUT", 0.1)),
                expert_hidden=getattr(config, "MOE_EXPERT_HIDDEN", None),
            )
            self.static_mlp = None
        else:
            self.moe = None
            static_dropout = float(getattr(config, "STATIC_MLP_DROPOUT", 0.3))
            self.static_mlp = nn.Sequential(
                nn.LayerNorm(self.fused_dim),
                nn.Linear(self.fused_dim, self.fused_dim * 2),
                nn.GELU(),
                nn.Dropout(static_dropout),
                nn.Linear(self.fused_dim * 2, self.fused_dim),
                nn.Dropout(static_dropout),
            )

        # ------------------------------------------------------------
        # Stage 5: classification head
        # ------------------------------------------------------------
        classifier_pooling = getattr(config, "CLASSIFIER_POOLING", "mean")

        self.classifier = ClassificationHead(
            in_features=self.fused_dim,
            hidden_features=int(getattr(config, "CLASSIFIER_HIDDEN_DIM", 128)),
            num_classes=num_classes,
            dropout_p=float(getattr(config, "CLASSIFIER_DROPOUT", 0.4)),
            pooling=classifier_pooling,
        )

    # ============================================================
    # Basic checks / reshaping
    # ============================================================
    def _check_sequence_feature(self, features: torch.Tensor, name: str) -> None:
        if features is None:
            raise ValueError(f"{name} 不能为 None。")

        if not torch.is_tensor(features):
            raise TypeError(
                f"{name} 必须是 torch.Tensor，但收到: {type(features)}"
            )

        if features.dim() != 3:
            raise ValueError(
                f"{name} 期望为 3D 张量 (B, C, L)，"
                f"但收到 shape={tuple(features.shape)}"
            )

        if features.size(0) <= 0 or features.size(1) <= 0 or features.size(2) <= 0:
            raise ValueError(
                f"{name} shape 非法: {tuple(features.shape)}"
            )

    def _to_sequence_features(self, features: torch.Tensor, name: str) -> torch.Tensor:
        """
        CNN 输出是 (B, C, L)，时序模块需要 (B, L, D)。
        """
        self._check_sequence_feature(features, name)

        if features.size(1) != self.fused_dim:
            raise ValueError(
                f"{name} 的通道维 C={features.size(1)} 与 fused_dim={self.fused_dim} 不一致。"
            )

        return features.permute(0, 2, 1).contiguous()

    def _check_sequence_model_input(self, x: torch.Tensor, name: str = "x") -> None:
        if x is None:
            raise ValueError(f"{name} 不能为 None。")

        if not torch.is_tensor(x):
            raise TypeError(
                f"{name} 必须是 torch.Tensor，但收到: {type(x)}"
            )

        if x.dim() != 3:
            raise ValueError(
                f"{name} 期望为 3D 张量 (B, L, D)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        if x.size(-1) != self.fused_dim:
            raise ValueError(
                f"{name} 最后一维 D={x.size(-1)} 与 fused_dim={self.fused_dim} 不一致。"
            )

        if x.size(0) <= 0 or x.size(1) <= 0:
            raise ValueError(f"{name} batch/sequence 长度非法: {tuple(x.shape)}")

    # ============================================================
    # Feature extraction / fusion
    # ============================================================
    def _average_fusion(self, f_mod1: torch.Tensor, f_mod2: torch.Tensor) -> torch.Tensor:
        """
        简单平均融合，用于融合模块消融。
        """
        if f_mod1 is None and f_mod2 is None:
            raise ValueError("_average_fusion: 两个模态特征都为 None。")

        if f_mod1 is None:
            return f_mod2

        if f_mod2 is None:
            return f_mod1

        if f_mod1.shape != f_mod2.shape:
            raise ValueError(
                f"平均融合要求两个模态特征 shape 一致，"
                f"但收到 f_mod1={tuple(f_mod1.shape)}, f_mod2={tuple(f_mod2.shape)}"
            )

        return 0.5 * (f_mod1 + f_mod2)

    def _fuse_features(self, f_mod1: torch.Tensor, f_mod2: torch.Tensor) -> torch.Tensor:
        """
        根据 fusion_type 融合两个模态的序列特征。
        """
        if self.fusion_type == "gated":
            if self.cross_attention is None:
                return self._average_fusion(f_mod1, f_mod2)
            return self.cross_attention(f_mod1, f_mod2)

        if self.fusion_type == "average":
            return self._average_fusion(f_mod1, f_mod2)

        raise RuntimeError(f"未知 fusion_type={self.fusion_type}")

    def _extract_features(self, modality_1, modality_2) -> torch.Tensor:
        """
        提取 CNN 特征并完成模态融合。

        返回：
            fused sequence feature，shape=(B, L, D)
        """
        if self.active_modalities == "both":
            f_mod1, f_mod2 = self.feature_extractor(modality_1, modality_2)
            f_mod1 = self._to_sequence_features(f_mod1, "f_mod1")
            f_mod2 = self._to_sequence_features(f_mod2, "f_mod2")
            x = self._fuse_features(f_mod1, f_mod2)
            self._check_sequence_model_input(x, name="fused_features")
            return x

        if self.active_modalities == "modality_1_only":
            f_mod1 = self.feature_extractor.forward_mod1(modality_1)
            x = self._to_sequence_features(f_mod1, "f_mod1")
            self._check_sequence_model_input(x, name="modality_1_features")
            return x

        if self.active_modalities == "modality_2_only":
            f_mod2 = self.feature_extractor.forward_mod2(modality_2)
            x = self._to_sequence_features(f_mod2, "f_mod2")
            self._check_sequence_model_input(x, name="modality_2_features")
            return x

        raise RuntimeError(f"未知 active_modalities={self.active_modalities}")

    # ============================================================
    # Backbone / head
    # ============================================================
    def encode_sequence(self, modality_1, modality_2):
        """
        输出分类头之前的序列特征。

        返回：
            sequence_features: (B, L, D)
            gate_probs:        None 或 (B, E)
        """
        x = self._extract_features(modality_1, modality_2)

        x = self.bimamba(x)
        self._check_sequence_model_input(x, name="after_bimamba")

        if self.moe is not None:
            x, gate_probs = self.moe(x)
        else:
            if self.static_mlp is None:
                raise RuntimeError("USE_MOE=False 时 static_mlp 不应为 None。")
            x = x + self.static_mlp(x)
            gate_probs = None

        self._check_sequence_model_input(x, name="after_moe_or_static_mlp")

        return x, gate_probs

    def pool_features(self, sequence_features: torch.Tensor) -> torch.Tensor:
        """
        将序列特征池化成分类头之前的 pooled feature。

        注意：
        - SupCon 使用这个 pooled feature；
        - 不使用 logits；
        - 这里返回的是 classifier.norm 之前的特征。
        """
        self.classifier._check_input(sequence_features)
        pooled = self.classifier._pool_sequence(sequence_features)

        if pooled.dim() != 2:
            raise ValueError(
                f"pooled feature 应为 2D Tensor (B, D)，但收到 shape={tuple(pooled.shape)}"
            )

        if pooled.size(-1) != self.fused_dim:
            raise ValueError(
                f"pooled feature 最后一维 D={pooled.size(-1)} 与 fused_dim={self.fused_dim} 不一致。"
            )

        return pooled

    def classify_from_pooled(self, pooled_features: torch.Tensor) -> torch.Tensor:
        """
        从 pooled feature 得到 logits。

        这等价于 ClassificationHead.forward(sequence_features) 中的：
            pooled -> LayerNorm -> classifier MLP
        """
        if pooled_features is None:
            raise ValueError("pooled_features 不能为 None。")

        if not torch.is_tensor(pooled_features):
            raise TypeError(
                f"pooled_features 必须是 torch.Tensor，但收到: {type(pooled_features)}"
            )

        if pooled_features.dim() != 2:
            raise ValueError(
                f"pooled_features 期望为 2D Tensor (B, D)，"
                f"但收到 shape={tuple(pooled_features.shape)}"
            )

        if pooled_features.size(-1) != self.fused_dim:
            raise ValueError(
                f"pooled_features 最后一维 D={pooled_features.size(-1)} 与 fused_dim={self.fused_dim} 不一致。"
            )

        x = self.classifier.norm(pooled_features)
        logits = self.classifier.classifier(x)

        return logits

    def _format_output(
        self,
        logits: torch.Tensor,
        gate_probs: torch.Tensor,
        pooled_features: torch.Tensor,
        sequence_features: torch.Tensor,
        return_features: bool,
        return_dict: bool,
    ):
        """
        统一 forward 输出格式。
        """
        if return_dict:
            output = {
                "logits": logits,
                "gate_probs": gate_probs,
                "pooled_features": pooled_features,
                "features": pooled_features,
                "sequence_features": sequence_features,
            }
            return output

        if return_features:
            return logits, gate_probs, pooled_features

        return logits, gate_probs

    def forward(
        self,
        modality_1,
        modality_2,
        return_features: bool = False,
        return_dict: bool = False,
    ):
        """
        前向传播。

        默认返回：
            logits, gate_probs

        当 return_features=True 时返回：
            logits, gate_probs, pooled_features

        当 return_dict=True 时返回：
            {
                "logits": logits,
                "gate_probs": gate_probs,
                "pooled_features": pooled_features,
                "features": pooled_features,
                "sequence_features": sequence_features,
            }
        """
        sequence_features, gate_probs = self.encode_sequence(modality_1, modality_2)
        pooled_features = self.pool_features(sequence_features)
        logits = self.classify_from_pooled(pooled_features)

        return self._format_output(
            logits=logits,
            gate_probs=gate_probs,
            pooled_features=pooled_features,
            sequence_features=sequence_features,
            return_features=bool(return_features),
            return_dict=bool(return_dict),
        )