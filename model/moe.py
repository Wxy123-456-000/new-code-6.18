# 文件路径：code/model/moe.py

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


# ==========================================
# [Stage 3] 双向 Mamba (BiMamba) 封装
# ==========================================
class BiMamba(nn.Module):
    """
    双向 Mamba 时序建模模块。

    输入:
        x: shape = (B, L, D)

    输出:
        out: shape = (B, L, D)

    说明:
    - 正向 Mamba 建模原始序列；
    - 反向 Mamba 建模 flip 后的序列，再 flip 回来；
    - 最终使用残差连接：x + forward + backward。
    """

    def __init__(
        self,
        d_model=128,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
    ):
        super(BiMamba, self).__init__()

        self.d_model = int(d_model)

        if self.d_model <= 0:
            raise ValueError(f"d_model 必须大于 0，但收到: {self.d_model}")

        if Mamba is None:
            raise ImportError(
                "尚未安装 mamba_ssm，请先执行：\n"
                "pip install mamba-ssm causal-conv1d\n"
                "如果你的环境不方便安装 Mamba，可以在 config.py 中设置 USE_BIMAMBA = False。"
            )

        self.mamba_fwd = Mamba(
            d_model=self.d_model,
            d_state=int(d_state),
            d_conv=int(d_conv),
            expand=int(expand),
        )

        self.mamba_bwd = Mamba(
            d_model=self.d_model,
            d_state=int(d_state),
            d_conv=int(d_conv),
            expand=int(expand),
        )

        self.norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))

    def forward(self, x):
        """
        输入:
            x: (B, L, D)
        """
        if x is None:
            raise ValueError("BiMamba 输入不能为 None。")

        if x.dim() != 3:
            raise ValueError(
                f"BiMamba 期望输入为 3D 张量 (B, L, D)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"BiMamba 输入最后一维 D={x.size(-1)} 与 "
                f"d_model={self.d_model} 不一致。"
            )

        x_norm = self.norm(x)

        fwd_out = self.mamba_fwd(x_norm)
        fwd_out = self.dropout(fwd_out)

        x_bwd_in = torch.flip(x_norm, dims=[1])
        bwd_out = self.mamba_bwd(x_bwd_in)
        bwd_out = torch.flip(bwd_out, dims=[1])
        bwd_out = self.dropout(bwd_out)

        return x + fwd_out + bwd_out


# ==========================================
# [Stage 4] 轻量级专家网络
# ==========================================
class LightExpert(nn.Module):
    """
    单个轻量专家 MLP。

    输入:
        x: shape = (N, D)

    输出:
        out: shape = (N, D)
    """

    def __init__(
        self,
        d_model=128,
        d_hidden=512,
        dropout=0.1,
    ):
        super(LightExpert, self).__init__()

        d_model = int(d_model)
        d_hidden = int(d_hidden)

        if d_model <= 0:
            raise ValueError(f"d_model 必须大于 0，但收到: {d_model}")

        if d_hidden <= 0:
            raise ValueError(f"d_hidden 必须大于 0，但收到: {d_hidden}")

        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_hidden),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_hidden, d_model),
        )

    def forward(self, x):
        if x.dim() != 2:
            raise ValueError(
                f"LightExpert 期望输入为 2D 张量 (N, D)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        return self.net(x)


class LightMoE(nn.Module):
    """
    轻量级 MoE 路由模块。

    输入:
        x: shape = (B, L, D)

    输出:
        output:     shape = (B, L, D)
        gate_probs: shape = (B, num_experts)

    说明:
    - token 级 top-k 路由；
    - gate_probs 返回 batch 级专家概率均值，方便 JointLoss 做负载均衡；
    - 负载均衡使用完整 softmax 概率，而不是 top-k 截断概率；
    - 使用残差连接保持训练稳定。
    """

    def __init__(
        self,
        d_model=128,
        num_experts=3,
        top_k=2,
        dropout=0.1,
        expert_hidden=None,
    ):
        super(LightMoE, self).__init__()

        self.d_model = int(d_model)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)

        if self.d_model <= 0:
            raise ValueError(f"d_model 必须大于 0，但收到: {self.d_model}")

        if self.num_experts <= 0:
            raise ValueError(
                f"num_experts 必须大于 0，但收到: {self.num_experts}"
            )

        if self.top_k <= 0:
            raise ValueError(f"top_k 必须大于 0，但收到: {self.top_k}")

        if self.top_k > self.num_experts:
            raise ValueError(
                f"top_k={self.top_k} 不能大于 num_experts={self.num_experts}"
            )

        if expert_hidden is None:
            expert_hidden = self.d_model * 8

        expert_hidden = int(expert_hidden)

        if expert_hidden <= 0:
            raise ValueError(
                f"expert_hidden 必须大于 0，但收到: {expert_hidden}"
            )

        self.experts = nn.ModuleList(
            [
                LightExpert(
                    d_model=self.d_model,
                    d_hidden=expert_hidden,
                    dropout=dropout,
                )
                for _ in range(self.num_experts)
            ]
        )

        self.gate_norm = nn.LayerNorm(self.d_model)
        self.gate = nn.Linear(self.d_model, self.num_experts)

        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_dropout = nn.Dropout(float(dropout))

    def _check_input(self, x):
        if x is None:
            raise ValueError("LightMoE 输入不能为 None。")

        if not torch.is_tensor(x):
            raise TypeError(
                f"LightMoE 输入必须是 torch.Tensor，但收到: {type(x)}"
            )

        if x.dim() != 3:
            raise ValueError(
                f"LightMoE 期望输入为 3D 张量 (B, L, D)，"
                f"但收到 shape={tuple(x.shape)}"
            )

        if x.size(-1) != self.d_model:
            raise ValueError(
                f"LightMoE 输入最后一维 D={x.size(-1)} "
                f"与 d_model={self.d_model} 不一致。"
            )

        if x.size(0) <= 0 or x.size(1) <= 0:
            raise ValueError(
                f"LightMoE 输入 batch 或 sequence 长度非法，"
                f"shape={tuple(x.shape)}"
            )

    def forward(self, x):
        """
        输入:
            x: shape = (B, L, D)

        返回:
            output: shape = (B, L, D)
            gate_probs_batch: shape = (B, num_experts)
        """
        self._check_input(x)

        B, L, D = x.shape

        # ------------------------------------------------------------
        # 1. 路由器
        # ------------------------------------------------------------
        x_gate = self.gate_norm(x)
        x_flat = x_gate.reshape(B * L, D)

        gate_logits = self.gate(x_flat)

        # 完整 softmax 概率：
        # 1. 用于返回给 JointLoss 做负载均衡；
        # 2. 不参与 top-k 截断，避免 balance loss 只看到局部专家。
        gate_probs_token = F.softmax(gate_logits, dim=-1)

        gate_probs_batch = gate_probs_token.reshape(
            B,
            L,
            self.num_experts,
        ).mean(dim=1)

        # ------------------------------------------------------------
        # 2. Top-k 路由
        # ------------------------------------------------------------
        topk_probs, topk_indices = torch.topk(
            gate_probs_token,
            k=self.top_k,
            dim=-1,
        )

        # top-k 内重新归一化。
        # 这样每个 token 的 top-k 专家权重和为 1，输出尺度稳定。
        topk_weights = topk_probs / (
            topk_probs.sum(dim=-1, keepdim=True) + 1e-12
        )

        # 专家输入使用 out_norm 后的特征，和 gate_norm 分开，避免路由器与专家共用同一个归一化状态。
        x_expert = self.out_norm(x)
        x_expert_flat = x_expert.reshape(B * L, D)

        final_output_flat = torch.zeros_like(x_expert_flat)

        # ------------------------------------------------------------
        # 3. 分发给专家
        # ------------------------------------------------------------
        for expert_idx, expert in enumerate(self.experts):
            # token 是否在自己的 top-k 专家集合中
            token_mask = topk_indices.eq(expert_idx)

            if not token_mask.any():
                continue

            # 一个 token 在 top-k 里只会出现一次，因此 any(dim=-1) 可定位 token。
            selected_token_mask = token_mask.any(dim=-1)

            expert_input = x_expert_flat[selected_token_mask]
            expert_output = expert(expert_input)

            # 找到该专家对应的 top-k 权重
            selected_weights = topk_weights[selected_token_mask]
            selected_positions = token_mask[selected_token_mask].float()

            expert_weight = (selected_weights * selected_positions).sum(
                dim=-1,
                keepdim=True,
            )

            final_output_flat[selected_token_mask] += expert_output * expert_weight

        # ------------------------------------------------------------
        # 4. 残差输出
        # ------------------------------------------------------------
        moe_out = final_output_flat.reshape(B, L, D)
        moe_out = self.out_dropout(moe_out)

        output = x + moe_out

        return output, gate_probs_batch