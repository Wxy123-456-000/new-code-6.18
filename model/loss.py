# 文件路径：code/model/loss.py

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointLoss(nn.Module):
    """
    分类 + MoE balance 的联合损失。

    当前职责：
    1. CrossEntropy 分类损失；
    2. 可选 label smoothing；
    3. 可选 MoE 专家负载均衡损失。

    注意：
    - SupCon 不直接塞进 JointLoss；
    - SupCon 单独由 SupervisedContrastiveLoss 计算；
    - train_domain_transfer.py 后续负责组合：
        total = ce + alpha_moe * balance + lambda_supcon * supcon

    这样做的好处：
    - 保持 train.py / 旧训练代码兼容；
    - 消融实验可以单独开关 SupCon；
    - 避免把 logits 当作 SupCon feature。

    兼容 gate_probs 形状：
    - None：非 MoE 模式，或不计算辅助损失；
    - (B, E)：batch 级专家概率；
    - (B, L, E)：token 级专家概率；
    - (B * L, E)：flatten 后 token 级专家概率。

    返回：
        total_loss, loss_ce, loss_bal
    """

    def __init__(
        self,
        num_experts: int = 3,
        alpha: float = 0.01,
        alpha_balance: Optional[float] = None,
        label_smoothing: float = 0.0,
        enable_balance_loss: bool = True,
    ):
        super(JointLoss, self).__init__()

        self.num_experts = int(num_experts)

        if self.num_experts <= 0:
            raise ValueError(
                f"num_experts 必须大于 0，但收到: {self.num_experts}"
            )

        if alpha_balance is not None:
            alpha = alpha_balance

        self.alpha = float(alpha)
        self.label_smoothing = float(label_smoothing)
        self.enable_balance_loss = bool(enable_balance_loss)

        if self.alpha < 0:
            raise ValueError(
                f"alpha 必须大于等于 0，但收到: {self.alpha}"
            )

        if self.label_smoothing < 0 or self.label_smoothing >= 1:
            raise ValueError(
                f"label_smoothing 必须在 [0, 1) 范围内，"
                f"但收到: {self.label_smoothing}"
            )

        self.ce_loss = nn.CrossEntropyLoss(
            label_smoothing=self.label_smoothing
        )

    def _check_logits_and_targets(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """
        检查分类输出和标签格式。
        """
        if logits is None:
            raise ValueError("logits 不能为 None。")

        if targets is None:
            raise ValueError("targets 不能为 None。")

        if not torch.is_tensor(logits):
            raise TypeError(
                f"logits 必须是 torch.Tensor，但收到: {type(logits)}"
            )

        if not torch.is_tensor(targets):
            raise TypeError(
                f"targets 必须是 torch.Tensor，但收到: {type(targets)}"
            )

        if logits.dim() != 2:
            raise ValueError(
                f"logits 期望为 2D 张量 (B, num_classes)，"
                f"但收到 shape={tuple(logits.shape)}"
            )

        if targets.dim() != 1:
            raise ValueError(
                f"targets 期望为 1D 张量 (B,)，"
                f"但收到 shape={tuple(targets.shape)}"
            )

        if logits.size(0) != targets.size(0):
            raise ValueError(
                f"logits batch size={logits.size(0)} 与 "
                f"targets batch size={targets.size(0)} 不一致。"
            )

        if logits.size(1) <= 1:
            raise ValueError(
                f"logits 的类别数必须大于 1，"
                f"但收到 num_classes={logits.size(1)}"
            )

        if targets.dtype != torch.long:
            raise TypeError(
                f"targets dtype 必须是 torch.long，"
                f"但收到: {targets.dtype}"
            )

        if targets.numel() > 0:
            min_label = int(targets.min().item())
            max_label = int(targets.max().item())
            num_classes = logits.size(1)

            if min_label < 0 or max_label >= num_classes:
                raise ValueError(
                    f"targets 标签越界：min={min_label}, max={max_label}, "
                    f"但 num_classes={num_classes}"
                )

    def _prepare_gate_probs(
        self,
        gate_probs: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        将 gate_probs 统一整理为 2D: (N, E)。
        """
        if gate_probs is None:
            return None

        if not torch.is_tensor(gate_probs):
            raise TypeError(
                f"gate_probs 必须是 torch.Tensor 或 None，"
                f"但收到: {type(gate_probs)}"
            )

        if gate_probs.dim() == 3:
            gate_probs = gate_probs.reshape(-1, gate_probs.size(-1))
        elif gate_probs.dim() == 2:
            pass
        else:
            raise ValueError(
                f"gate_probs 维度不支持，期望 (B, E)、(B, L, E) 或 (B*L, E)，"
                f"但收到 shape={tuple(gate_probs.shape)}"
            )

        if gate_probs.size(-1) != self.num_experts:
            raise ValueError(
                f"gate_probs 最后一维={gate_probs.size(-1)}，"
                f"但 num_experts={self.num_experts}，二者不一致。"
            )

        if gate_probs.size(0) <= 0:
            raise ValueError(
                f"gate_probs 第一维为空，shape={tuple(gate_probs.shape)}"
            )

        if not torch.is_floating_point(gate_probs):
            raise TypeError(
                f"gate_probs 必须是浮点 Tensor，"
                f"但收到 dtype={gate_probs.dtype}"
            )

        if not torch.isfinite(gate_probs).all():
            raise FloatingPointError("gate_probs 中存在 NaN 或 Inf。")

        return gate_probs

    def _compute_balance_loss(
        self,
        gate_probs: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        计算 MoE 负载均衡损失。

        目标：
            每个专家的平均激活概率尽量接近均匀分布 1 / num_experts。
        """
        gate_probs = self._prepare_gate_probs(gate_probs)

        if gate_probs is None:
            return None

        # 防止极端情况下 gate_probs 不是严格概率分布。
        gate_probs = gate_probs.clamp(min=1e-12)
        gate_probs = gate_probs / gate_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        expert_mean = gate_probs.mean(dim=0)

        target = torch.full_like(
            expert_mean,
            fill_value=1.0 / self.num_experts,
        )

        balance_loss = torch.mean((expert_mean - target) ** 2)
        balance_loss = balance_loss * self.num_experts

        return balance_loss

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        moe_gate_probs: Optional[torch.Tensor] = None,
        gate_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        参数：
            logits:
                分类输出，shape = (B, num_classes)。
            targets:
                类别标签，shape = (B,)。
            moe_gate_probs:
                兼容旧版 train.py 的参数名。
            gate_probs:
                新版 MoE 路由概率。

        返回：
            total_loss, loss_ce, loss_bal
        """
        self._check_logits_and_targets(logits, targets)

        if not torch.isfinite(logits).all():
            raise FloatingPointError("logits 中存在 NaN 或 Inf。")

        loss_ce = self.ce_loss(logits, targets)

        if not torch.isfinite(loss_ce):
            raise FloatingPointError(
                f"CrossEntropy loss 非有限: {loss_ce.item()}"
            )

        # 兼容旧参数名。
        if gate_probs is None and moe_gate_probs is not None:
            gate_probs = moe_gate_probs

        loss_bal = None

        if (
            self.enable_balance_loss
            and self.alpha > 0
            and gate_probs is not None
        ):
            loss_bal = self._compute_balance_loss(gate_probs)

            if loss_bal is not None and not torch.isfinite(loss_bal):
                raise FloatingPointError(
                    f"MoE balance loss 非有限: {loss_bal.item()}"
                )

        if loss_bal is not None:
            total_loss = loss_ce + self.alpha * loss_bal
        else:
            total_loss = loss_ce

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"total_loss 非有限: {total_loss.item()}"
            )

        return total_loss, loss_ce, loss_bal


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss，用于跨工况泛化约束。

    当前用途：
    - 在多源域训练中，把同一故障类别的样本拉近；
    - 降低模型只记住工况背景、噪声纹理、幅值分布的风险；
    - 特征输入必须来自分类头之前的 pooled feature，而不是 logits。

    支持输入形状：
    1. features: (B, D)
       单视角特征，最适合当前训练流程。

    2. features: (B, V, D)
       多视角特征，兼容标准 SupCon 写法。
       V 可以理解为同一条样本的多个增强视角。

    3. features: (B, L, D) 且 labels.shape=(B,)
       如果误传序列特征，本类会自动做 mean pooling 得到 (B, D)。
       但正式实验建议在 core_model.py 中显式返回 pooled feature。

    正样本定义：
    - 默认：同一个 batch 内 class label 相同，且不是自己；
    - cross_bearing_only=True：同类别且不同轴承才是正样本；
      同类别且同轴承的样本对从正样本和分母中同时忽略；
    - cross_domain_only=True 保留为跨工况实验兼容选项。

    如果某个 batch 内没有任何有效正样本：
    - 返回 0 loss；
    - 保持计算图连接，避免训练代码报错。
    """

    def __init__(
        self,
        temperature: float = 0.1,
        base_temperature: float = 0.1,
        normalize_features: bool = True,
        cross_domain_only: bool = False,
        cross_bearing_only: bool = False,
        eps: float = 1e-12,
    ):
        super(SupervisedContrastiveLoss, self).__init__()

        self.temperature = float(temperature)
        self.base_temperature = float(base_temperature)
        self.normalize_features = bool(normalize_features)
        self.cross_domain_only = bool(cross_domain_only)
        self.cross_bearing_only = bool(cross_bearing_only)
        self.eps = float(eps)

        if self.temperature <= 0:
            raise ValueError(
                f"temperature 必须大于 0，但收到: {self.temperature}"
            )

        if self.base_temperature <= 0:
            raise ValueError(
                f"base_temperature 必须大于 0，但收到: {self.base_temperature}"
            )

        if self.eps <= 0:
            raise ValueError(f"eps 必须大于 0，但收到: {self.eps}")

    def _check_labels(
        self,
        labels: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if labels is None:
            raise ValueError("SupervisedContrastiveLoss 需要 labels，不能为 None。")

        if not torch.is_tensor(labels):
            raise TypeError(
                f"labels 必须是 torch.Tensor，但收到: {type(labels)}"
            )

        if labels.dim() != 1:
            raise ValueError(
                f"labels 期望为 1D Tensor，shape=(B,)，"
                f"但收到 shape={tuple(labels.shape)}"
            )

        if labels.size(0) != batch_size:
            raise ValueError(
                f"labels batch size={labels.size(0)} 与 features batch size={batch_size} 不一致。"
            )

        if labels.dtype != torch.long:
            labels = labels.long()

        return labels

    def _check_domain_labels(
        self,
        domain_labels: Optional[torch.Tensor],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        if domain_labels is None:
            return None

        if not torch.is_tensor(domain_labels):
            raise TypeError(
                f"domain_labels 必须是 torch.Tensor 或 None，但收到: {type(domain_labels)}"
            )

        if domain_labels.dim() != 1:
            raise ValueError(
                f"domain_labels 期望为 1D Tensor，shape=(B,)，"
                f"但收到 shape={tuple(domain_labels.shape)}"
            )

        if domain_labels.size(0) != batch_size:
            raise ValueError(
                f"domain_labels batch size={domain_labels.size(0)} 与 features batch size={batch_size} 不一致。"
            )

        if domain_labels.dtype != torch.long:
            domain_labels = domain_labels.long()

        return domain_labels

    def _check_bearing_ids(
        self,
        bearing_ids: Optional[torch.Tensor],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        if bearing_ids is None:
            return None
        if not torch.is_tensor(bearing_ids):
            raise TypeError(f"bearing_ids 必须是 torch.Tensor 或 None，但收到: {type(bearing_ids)}")
        if bearing_ids.dim() != 1 or bearing_ids.size(0) != batch_size:
            raise ValueError(
                f"bearing_ids 期望 shape=(B,)，但收到 {tuple(bearing_ids.shape)}，batch_size={batch_size}"
            )
        return bearing_ids.long()

    def _prepare_features(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, int, int]:
        """
        将输入特征整理为 (B, V, D)。

        返回：
            features: (B, V, D)
            batch_size: B
            n_views: V
        """
        if features is None:
            raise ValueError("features 不能为 None。")

        if not torch.is_tensor(features):
            raise TypeError(
                f"features 必须是 torch.Tensor，但收到: {type(features)}"
            )

        if not torch.is_floating_point(features):
            raise TypeError(
                f"features 必须是浮点 Tensor，但收到 dtype={features.dtype}"
            )

        if not torch.isfinite(features).all():
            raise FloatingPointError("features 中存在 NaN 或 Inf。")

        if features.dim() == 2:
            # (B, D) -> (B, 1, D)
            features = features.unsqueeze(1)

        elif features.dim() == 3:
            # 两种可能：
            # 1. (B, V, D)：标准 SupCon 多视角；
            # 2. (B, L, D)：误传序列特征。
            # 当前训练中 labels.shape=(B,)，且一般不会真的构造 V>1，
            # 所以如果中间维很大，按序列特征处理，mean pooling。
            if features.size(1) > 8 and labels is not None and labels.dim() == 1:
                features = features.mean(dim=1).unsqueeze(1)
        else:
            raise ValueError(
                f"features 期望为 (B, D)、(B, V, D) 或 (B, L, D)，"
                f"但收到 shape={tuple(features.shape)}"
            )

        batch_size = int(features.size(0))
        n_views = int(features.size(1))
        feature_dim = int(features.size(2))

        if batch_size <= 1:
            raise ValueError(
                f"SupCon 至少需要 batch_size > 1，但收到: {batch_size}"
            )

        if n_views <= 0:
            raise ValueError(f"n_views 必须大于 0，但收到: {n_views}")

        if feature_dim <= 0:
            raise ValueError(f"feature_dim 必须大于 0，但收到: {feature_dim}")

        if self.normalize_features:
            features = F.normalize(features, dim=-1, eps=self.eps)

        return features, batch_size, n_views

    def _zero_loss_like(self, features: torch.Tensor) -> torch.Tensor:
        """
        返回与 features 保持计算图连接的 0 loss。
        """
        return features.sum() * 0.0

    def forward(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
        bearing_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        参数：
            features:
                pooled feature，优先使用 shape=(B, D)。
            labels:
                类别标签，shape=(B,)。
            domain_labels:
                工况标签，shape=(B,)，供跨工况兼容模式使用。
            bearing_ids:
                轴承身份，shape=(B,)。cross_bearing_only=True 时必需。

        返回：
            supcon_loss: 标量 Tensor。
        """
        # labels 先粗检查一次，保证 _prepare_features 能判断 batch 维。
        if labels is None:
            raise ValueError("labels 不能为 None。")

        if not torch.is_tensor(labels):
            raise TypeError(
                f"labels 必须是 torch.Tensor，但收到: {type(labels)}"
            )

        features, batch_size, n_views = self._prepare_features(features, labels)
        labels = self._check_labels(labels, batch_size=batch_size).to(features.device)
        domain_labels = self._check_domain_labels(domain_labels, batch_size=batch_size)
        bearing_ids = self._check_bearing_ids(bearing_ids, batch_size=batch_size)

        if domain_labels is not None:
            domain_labels = domain_labels.to(features.device)
        if bearing_ids is not None:
            bearing_ids = bearing_ids.to(features.device)

        # 正样本基于类别构造；cross-bearing 模式额外要求不同轴承。
        labels_view = labels.contiguous().view(-1, 1)
        same_class = torch.eq(labels_view, labels_view.T)
        positive_base = same_class.clone()
        ignore_base = torch.zeros_like(same_class, dtype=torch.bool)

        if self.cross_bearing_only:
            if bearing_ids is None:
                raise ValueError("cross_bearing_only=True 时必须传入 bearing_ids。")
            bearing_view = bearing_ids.contiguous().view(-1, 1)
            same_bearing = torch.eq(bearing_view, bearing_view.T)
            positive_base = same_class & (~same_bearing)
            # 同类同轴承不作为负样本，彻底从对比集合中忽略。
            ignore_base = same_class & same_bearing

        if self.cross_domain_only:
            if domain_labels is None:
                raise ValueError("cross_domain_only=True 时必须传入 domain_labels。")
            domain_view = domain_labels.contiguous().view(-1, 1)
            positive_base = positive_base & torch.ne(domain_view, domain_view.T)

        eye = torch.eye(batch_size, dtype=torch.bool, device=features.device)
        positive_base = positive_base & (~eye)
        ignore_base = ignore_base & (~eye)
        mask_base = positive_base.float()

        if mask_base.sum().item() <= 0:
            return self._zero_loss_like(features)

        # (B, V, D) -> (B*V, D)
        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_features = contrast_features

        contrast_count = n_views
        anchor_count = n_views

        # 将 (B, B) mask 扩展到 (B*V, B*V)。
        mask = mask_base.repeat(anchor_count, contrast_count)

        logits = torch.div(
            torch.matmul(anchor_features, contrast_features.T),
            self.temperature,
        )

        # 数值稳定。
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # 去掉自身，并在跨轴承模式下排除“同类 + 同轴承”样本对。
        logits_mask = torch.ones_like(mask)
        diag_indices = torch.arange(batch_size * anchor_count, device=features.device)
        logits_mask.scatter_(1, diag_indices.view(-1, 1), 0.0)
        if self.cross_bearing_only:
            ignore_mask = ignore_base.float().repeat(anchor_count, contrast_count)
            logits_mask = logits_mask * (1.0 - ignore_mask)

        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=self.eps))

        pos_counts = mask.sum(dim=1)
        valid_anchor_mask = pos_counts > 0

        if valid_anchor_mask.sum().item() <= 0:
            return self._zero_loss_like(features)

        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / pos_counts.clamp(min=self.eps)

        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss[valid_anchor_mask].mean()

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"SupervisedContrastiveLoss 非有限: {loss.item()}"
            )

        return loss


# 兼容常见命名。
SupConLoss = SupervisedContrastiveLoss