# 文件路径：code/model/cross_modal.py

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    """
    双模态融合模块。

    当前版本用于 PU 四工况多工况 / 跨工况 / 消融实验。

    支持两种融合方式：
    1. gated
        可学习门控融合：
            gate = sigmoid(W [f_mod1; f_mod2] + b)
            fused = gate * f_mod1 + (1 - gate) * f_mod2

    2. average
        简单平均融合：
            fused = 0.5 * (f_mod1 + f_mod2)

    设计原则：
    - 双模态主方法默认使用 gated；
    - 结构消融中可使用 average 作为 simple fusion；
    - 单模态时，如果其中一个模态为 None，直接返回另一个模态；
    - 支持输入形状：
        (B, T, D)：序列特征
        (B, D)：已经池化后的特征
    """

    VALID_FUSION_TYPES = {"gated", "average"}

    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        fusion_type: str = "gated",
        init_bias: float = 0.0,
    ):
        super(CrossModalAttention, self).__init__()

        self.d_model = int(d_model)
        self.dropout_p = float(dropout)
        self.fusion_type = str(fusion_type)
        self.init_bias = float(init_bias)

        if self.d_model <= 0:
            raise ValueError(
                f"d_model 必须大于 0，但收到: {self.d_model}"
            )

        if self.dropout_p < 0 or self.dropout_p >= 1:
            raise ValueError(
                f"dropout 必须在 [0, 1) 范围内，但收到: {self.dropout_p}"
            )

        if self.fusion_type not in self.VALID_FUSION_TYPES:
            raise ValueError(
                f"fusion_type 必须是 {sorted(self.VALID_FUSION_TYPES)} 之一，"
                f"但收到: {self.fusion_type}"
            )

        # 对融合后的 feature 做 dropout，而不是对 gate 本身做 dropout。
        # 直接 dropout gate 会让 gate 被随机置 0，融合权重不再稳定，
        # 对跨工况泛化和消融解释都不够干净。
        self.dropout = nn.Dropout(self.dropout_p)

        # gated fusion 参数。
        # 即使 fusion_type='average'，仍保留 gate_fc，方便 checkpoint 兼容和切换消融。
        self.gate_fc = nn.Linear(self.d_model * 2, 1)
        nn.init.constant_(self.gate_fc.bias, self.init_bias)

        # 便于可视化或调试门控权重。
        self.last_gate = None

    # ============================================================
    # Input checks
    # ============================================================
    def _check_tensor(self, x: torch.Tensor, name: str) -> None:
        if x is None:
            raise ValueError(f"{name} 不能为 None。")

        if not torch.is_tensor(x):
            raise TypeError(
                f"{name} 必须是 torch.Tensor，但收到: {type(x)}"
            )

        if x.dim() not in {2, 3}:
            raise ValueError(
                f"{name} 期望为 2D 或 3D Tensor，即 (B, D) 或 (B, T, D)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"{name} 最后一维 D={x.size(-1)} 与 d_model={self.d_model} 不一致。"
            )

        if x.size(0) <= 0:
            raise ValueError(f"{name} batch 维为空: shape={tuple(x.shape)}")

        if x.dim() == 3 and x.size(1) <= 0:
            raise ValueError(f"{name} 序列长度为空: shape={tuple(x.shape)}")

        if not torch.is_floating_point(x):
            raise TypeError(
                f"{name} 必须是浮点 Tensor，但收到 dtype={x.dtype}"
            )

        if not torch.isfinite(x).all():
            raise FloatingPointError(f"{name} 中存在 NaN 或 Inf。")

    def _prepare_inputs(
        self,
        f_mod1: torch.Tensor,
        f_mod2: torch.Tensor,
    ):
        """
        将输入统一整理为 3D:
            (B, D)    -> (B, 1, D)
            (B, T, D) -> (B, T, D)

        返回：
            f_mod1, f_mod2, squeeze_output
        """
        self._check_tensor(f_mod1, "f_mod1")
        self._check_tensor(f_mod2, "f_mod2")

        if f_mod1.dim() != f_mod2.dim():
            raise ValueError(
                "两个模态特征维度数必须一致，"
                f"但收到 f_mod1.dim={f_mod1.dim()}, f_mod2.dim={f_mod2.dim()}。"
            )

        squeeze_output = False

        if f_mod1.dim() == 2:
            f_mod1 = f_mod1.unsqueeze(1)
            f_mod2 = f_mod2.unsqueeze(1)
            squeeze_output = True

        if f_mod1.shape != f_mod2.shape:
            raise ValueError(
                "两个模态特征 shape 必须一致，"
                f"但收到 f_mod1={tuple(f_mod1.shape)}, f_mod2={tuple(f_mod2.shape)}。"
            )

        return f_mod1, f_mod2, squeeze_output

    # ============================================================
    # Fusion implementations
    # ============================================================
    def _average_fusion(
        self,
        f_mod1: torch.Tensor,
        f_mod2: torch.Tensor,
    ):
        fused = 0.5 * (f_mod1 + f_mod2)

        # 为了 return_gate=True 时也有可解释输出，average 的 gate 固定为 0.5。
        gate = torch.full(
            size=(*fused.shape[:-1], 1),
            fill_value=0.5,
            dtype=fused.dtype,
            device=fused.device,
        )

        self.last_gate = gate.detach()
        return self.dropout(fused), gate

    def _gated_fusion(
        self,
        f_mod1: torch.Tensor,
        f_mod2: torch.Tensor,
    ):
        fused_input = torch.cat([f_mod1, f_mod2], dim=-1)

        # gate shape: (B, T, 1)，取值 [0, 1]
        gate = torch.sigmoid(self.gate_fc(fused_input))

        fused = gate * f_mod1 + (1.0 - gate) * f_mod2
        fused = self.dropout(fused)

        self.last_gate = gate.detach()
        return fused, gate

    # ============================================================
    # Forward
    # ============================================================
    def forward(
        self,
        f_mod1: torch.Tensor = None,
        f_mod2: torch.Tensor = None,
        return_gate: bool = False,
    ):
        """
        参数：
            f_mod1:
                模态 1 特征，shape=(B, T, D) 或 (B, D)。
            f_mod2:
                模态 2 特征，shape=(B, T, D) 或 (B, D)。
            return_gate:
                是否同时返回 gate。

        返回：
            默认：
                fused

            return_gate=True：
                fused, gate

        单模态兼容：
            如果 f_mod1 或 f_mod2 其中一个为 None，则直接返回另一个模态；
            此时 gate 返回 None。
        """
        # 单模态直接返回。
        if f_mod1 is None and f_mod2 is None:
            raise ValueError("CrossModalAttention: 两个模态都为 None。")

        if f_mod1 is None:
            self._check_tensor(f_mod2, "f_mod2")
            self.last_gate = None
            if return_gate:
                return f_mod2, None
            return f_mod2

        if f_mod2 is None:
            self._check_tensor(f_mod1, "f_mod1")
            self.last_gate = None
            if return_gate:
                return f_mod1, None
            return f_mod1

        f_mod1, f_mod2, squeeze_output = self._prepare_inputs(f_mod1, f_mod2)

        if self.fusion_type == "gated":
            fused, gate = self._gated_fusion(f_mod1, f_mod2)
        elif self.fusion_type == "average":
            fused, gate = self._average_fusion(f_mod1, f_mod2)
        else:
            raise RuntimeError(f"未知 fusion_type={self.fusion_type}")

        if squeeze_output:
            fused = fused.squeeze(1)
            gate = gate.squeeze(1)

        if return_gate:
            return fused, gate

        return fused


# 兼容更直观的命名。
CrossModalFusion = CrossModalAttention