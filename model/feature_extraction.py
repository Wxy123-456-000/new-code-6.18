# 文件路径：code/model/feature_extraction.py

import torch
import torch.nn as nn


class CNNBlock(nn.Module):
    """
    基础一维卷积模块。

    输入:
        x: (B, C_in, L)

    输出:
        x: (B, C_out, L_out)
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        dropout=0.1,
    ):
        super(CNNBlock, self).__init__()

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, C_in, L)
        """
        if x is None:
            raise ValueError("CNNBlock 输入不能为 None。")

        if x.dim() != 3:
            raise ValueError(
                f"CNNBlock 期望输入为 3D 张量 (B, C, L)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)

        return x


class Dual_CNN_Extractor(nn.Module):
    """
    双模态 CNN 特征提取器。

    支持：
    1. 双模态前向:
        forward(x_mod1, x_mod2)

    2. 单独提取模态 1:
        forward_mod1(x_mod1)

    3. 单独提取模态 2:
        forward_mod2(x_mod2)

    这样 core_model.py 在做单模态消融时，不需要构造假的占位输入，
    可以直接调用对应 CNN 分支，避免通道数不匹配问题。
    """

    def __init__(
        self,
        in_channels_mod1=1,
        in_channels_mod2=2,
        out_channels=64,
        dropout=0.1,
    ):
        super(Dual_CNN_Extractor, self).__init__()

        if in_channels_mod1 <= 0:
            raise ValueError(
                f"in_channels_mod1 必须大于 0，但收到: {in_channels_mod1}"
            )

        if in_channels_mod2 <= 0:
            raise ValueError(
                f"in_channels_mod2 必须大于 0，但收到: {in_channels_mod2}"
            )

        if out_channels <= 0:
            raise ValueError(
                f"out_channels 必须大于 0，但收到: {out_channels}"
            )

        self.in_channels_mod1 = int(in_channels_mod1)
        self.in_channels_mod2 = int(in_channels_mod2)
        self.out_channels = int(out_channels)

        self.cnn_mod1 = nn.Sequential(
            CNNBlock(
                in_channels=self.in_channels_mod1,
                out_channels=self.out_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                dropout=dropout,
            ),
            CNNBlock(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=5,
                stride=2,
                padding=2,
                dropout=dropout,
            ),
            CNNBlock(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                dropout=dropout,
            ),
        )

        self.cnn_mod2 = nn.Sequential(
            CNNBlock(
                in_channels=self.in_channels_mod2,
                out_channels=self.out_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                dropout=dropout,
            ),
            CNNBlock(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=5,
                stride=2,
                padding=2,
                dropout=dropout,
            ),
            CNNBlock(
                in_channels=self.out_channels,
                out_channels=self.out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                dropout=dropout,
            ),
        )

    def _check_input(self, x, expected_channels, name):
        """
        检查输入张量格式。

        输入应为:
            x: (B, C, L)
        """
        if x is None:
            raise ValueError(f"{name} 不能为 None。")

        if not torch.is_tensor(x):
            raise TypeError(
                f"{name} 必须是 torch.Tensor，"
                f"但收到: {type(x)}"
            )

        if x.dim() != 3:
            raise ValueError(
                f"{name} 期望输入为 3D 张量 (B, C, L)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        if x.size(1) != expected_channels:
            raise ValueError(
                f"{name} 的通道数不匹配："
                f"期望 C={expected_channels}，"
                f"但收到 C={x.size(1)}，shape={tuple(x.shape)}"
            )

        if x.size(-1) < 8:
            raise ValueError(
                f"{name} 的序列长度过短。"
                f"当前 CNN 总 stride=8，输入长度至少建议 >= 8，"
                f"但收到 L={x.size(-1)}"
            )

    def forward_mod1(self, x_mod1):
        """
        单独提取模态 1 特征。

        输入:
            x_mod1: (B, C1, L)

        输出:
            f_mod1: (B, C_out, L_out)
        """
        self._check_input(
            x=x_mod1,
            expected_channels=self.in_channels_mod1,
            name="x_mod1",
        )

        return self.cnn_mod1(x_mod1)

    def forward_mod2(self, x_mod2):
        """
        单独提取模态 2 特征。

        输入:
            x_mod2: (B, C2, L)

        输出:
            f_mod2: (B, C_out, L_out)
        """
        self._check_input(
            x=x_mod2,
            expected_channels=self.in_channels_mod2,
            name="x_mod2",
        )

        return self.cnn_mod2(x_mod2)

    def forward(self, x_mod1, x_mod2):
        """
        双模态前向。

        输入:
            x_mod1: (B, C1, L)
            x_mod2: (B, C2, L)

        返回:
            f_mod1, f_mod2: (B, C_out, L_out)
        """
        f_mod1 = self.forward_mod1(x_mod1)
        f_mod2 = self.forward_mod2(x_mod2)

        if f_mod1.shape[-1] != f_mod2.shape[-1]:
            min_len = min(f_mod1.shape[-1], f_mod2.shape[-1])
            f_mod1 = f_mod1[..., :min_len].contiguous()
            f_mod2 = f_mod2[..., :min_len].contiguous()

        return f_mod1, f_mod2