# 文件路径：code/model/heads.py

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """
    分类头。

    输入：
        x:
            - (B, L, D)：序列特征
            - (B, D)：已经池化后的特征

    输出：
        logits:
            - (B, num_classes)

    支持两种池化方式：
        1. mean：对序列长度维度做平均池化
        2. attention：使用可学习注意力池化

    默认使用 mean pooling，保持和原始代码行为一致。
    """

    VALID_POOLING = {"mean", "attention"}

    def __init__(
        self,
        in_features,
        hidden_features=128,
        num_classes=9,
        dropout_p=0.4,
        pooling="mean",
    ):
        super(ClassificationHead, self).__init__()

        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.num_classes = int(num_classes)
        self.dropout_p = float(dropout_p)
        self.pooling = pooling

        if self.in_features <= 0:
            raise ValueError(
                f"in_features 必须大于 0，但收到: {self.in_features}"
            )

        if self.hidden_features <= 0:
            raise ValueError(
                f"hidden_features 必须大于 0，但收到: {self.hidden_features}"
            )

        if self.num_classes <= 1:
            raise ValueError(
                f"num_classes 必须大于 1，但收到: {self.num_classes}"
            )

        if self.dropout_p < 0 or self.dropout_p >= 1:
            raise ValueError(
                f"dropout_p 必须在 [0, 1) 范围内，但收到: {self.dropout_p}"
            )

        if self.pooling not in self.VALID_POOLING:
            raise ValueError(
                f"pooling 必须是 {sorted(self.VALID_POOLING)} 之一，"
                f"但收到: {self.pooling}"
            )

        # attention pooling 只在输入为 (B, L, D) 时使用
        if self.pooling == "attention":
            self.attn_pool = nn.Sequential(
                nn.LayerNorm(self.in_features),
                nn.Linear(self.in_features, self.in_features // 2 if self.in_features >= 2 else 1),
                nn.Tanh(),
                nn.Linear(self.in_features // 2 if self.in_features >= 2 else 1, 1),
            )
        else:
            self.attn_pool = None

        self.norm = nn.LayerNorm(self.in_features)

        self.classifier = nn.Sequential(
            nn.Linear(self.in_features, self.hidden_features),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(self.hidden_features, self.num_classes),
        )

    def _check_input(self, x: torch.Tensor) -> None:
        """
        检查输入格式。
        """
        if x is None:
            raise ValueError("ClassificationHead 输入不能为 None。")

        if not torch.is_tensor(x):
            raise TypeError(
                f"ClassificationHead 输入必须是 torch.Tensor，"
                f"但收到: {type(x)}"
            )

        if x.dim() not in {2, 3}:
            raise ValueError(
                f"ClassificationHead 期望输入为 2D 或 3D 张量，"
                f"即 (B, D) 或 (B, L, D)，但收到 shape={tuple(x.shape)}"
            )

        if x.size(-1) != self.in_features:
            raise ValueError(
                f"输入最后一维 D={x.size(-1)} 与 "
                f"in_features={self.in_features} 不一致。"
            )

        if x.size(0) <= 0:
            raise ValueError(
                f"batch size 必须大于 0，但收到 shape={tuple(x.shape)}"
            )

        if x.dim() == 3 and x.size(1) <= 0:
            raise ValueError(
                f"序列长度 L 必须大于 0，但收到 shape={tuple(x.shape)}"
            )

    def _mean_pooling(self, x: torch.Tensor) -> torch.Tensor:
        """
        平均池化。

        输入：
            x: (B, L, D)

        输出：
            pooled: (B, D)
        """
        return x.mean(dim=1)

    def _attention_pooling(self, x: torch.Tensor) -> torch.Tensor:
        """
        注意力池化。

        输入：
            x: (B, L, D)

        输出：
            pooled: (B, D)
        """
        scores = self.attn_pool(x)          # (B, L, 1)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(x * weights, dim=1)

        return pooled

    def _pool_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """
        将序列特征 (B, L, D) 池化为 (B, D)。
        """
        if x.dim() == 2:
            return x

        if self.pooling == "mean":
            return self._mean_pooling(x)

        if self.pooling == "attention":
            return self._attention_pooling(x)

        raise RuntimeError(f"未知 pooling={self.pooling}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        输入：
            x: (B, L, D) 或 (B, D)

        输出：
            logits: (B, num_classes)
        """
        self._check_input(x)

        x = self._pool_sequence(x)

        x = self.norm(x)
        logits = self.classifier(x)

        return logits