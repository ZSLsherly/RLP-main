from __future__ import annotations

from typing import Optional

import torch


def _build_group_index(batch_size: int, group_index: Optional[torch.Tensor], group_size: Optional[int], device):
    # 输入语义：
    # - batch_size: 展平后的样本数 N（通常是 B*G 或 N 本身）
    # - group_index: 可选，分组 id，形状建议为 [N]
    # - group_size: 可选，每组样本数 G（用于自动构建 [N] 的分组 id）
    # - device: 目标设备，保证返回索引与计算张量同设备
    if group_index is not None:
        return group_index.to(device=device)

        # 优先使用外部传入的分组索引（例如按 prompt/uid 预先分组）
    if group_size is not None:
        assert group_size > 0, f"group_size must be positive, got {group_size}"
        assert batch_size % group_size == 0, (
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size}) when group_index is not provided"
        )
        return torch.arange(batch_size, device=device) // group_size

        # 既没有 group_index 也没有 group_size：退化为每条样本单独成组
    return torch.arange(batch_size, device=device)


def _broadcast_ema_log_probs(
    reasoned_log_probs: torch.Tensor,
    ema_log_probs: torch.Tensor,
    group_size: Optional[int],
) -> torch.Tensor:
    # 输入约定：
    # - reasoned_log_probs: [N, T] 或 [B, G, T]
    # - ema_log_probs: 可为 [T] / [1, T] / [N, T] / [B, T]
    # 输出目标：让 EMA 形状与 reasoned_log_probs 一致，便于逐 token 相减
    # 将 [T] 统一为 [1, T]，便于后续按 batch/group 广播
    if ema_log_probs.ndim == 1:
        ema_log_probs = ema_log_probs.unsqueeze(0)

    # 3D 路径：reasoned 为 [B, G, T]
    if reasoned_log_probs.ndim == 3:
        batch_size, num_groups, seq_len = reasoned_log_probs.shape  # [B], [G], [T]
        assert seq_len == ema_log_probs.shape[-1], (
            f"Sequence length mismatch: reasoned_log_probs has {seq_len}, ema_log_probs has {ema_log_probs.shape[-1]}"
        )

        # 支持 [1, T] 或 [B, T] 两种 EMA 输入，再扩展到 [B, G, T]
        if ema_log_probs.ndim == 2:
            assert ema_log_probs.shape[0] in (1, batch_size), (
                f"EMA batch size must be 1 or {batch_size}, got {ema_log_probs.shape[0]}"
            )
            if ema_log_probs.shape[0] == 1:
                ema_log_probs = ema_log_probs.expand(batch_size, -1)  # [1, T] -> [B, T]
            ema_log_probs = ema_log_probs.unsqueeze(1).expand(batch_size, num_groups, seq_len)  # [B, T] -> [B, G, T]

        return ema_log_probs

        # 除 2D 之外都不接受（1D 已在上面提升为 2D）
    if reasoned_log_probs.ndim != 2:
        raise ValueError(
            f"reasoned_log_probs must be 2D or 3D, got shape {tuple(reasoned_log_probs.shape)}"
        )

    batch_size, seq_len = reasoned_log_probs.shape  # [N], [T]
    assert seq_len == ema_log_probs.shape[-1], (
        f"Sequence length mismatch: reasoned_log_probs has {seq_len}, ema_log_probs has {ema_log_probs.shape[-1]}"
    )

    if ema_log_probs.ndim == 2:
        if ema_log_probs.shape[0] == 1:
            ema_log_probs = ema_log_probs.expand(batch_size, -1)  # [1, T] -> [N, T]
        elif ema_log_probs.shape[0] == batch_size:
            pass
        elif group_size is not None and batch_size % group_size == 0 and ema_log_probs.shape[0] == batch_size // group_size:
            ema_log_probs = ema_log_probs.repeat_interleave(group_size, dim=0)  # [N/G, T] -> [N, T]
        else:
            raise ValueError(
                f"EMA batch size {ema_log_probs.shape[0]} is not compatible with reasoned batch size {batch_size}"
            )
    else:
        raise ValueError(f"ema_log_probs must be 1D or 2D, got shape {tuple(ema_log_probs.shape)}")

    return ema_log_probs


def compute_rlp_reward(
    reasoned_log_probs: torch.Tensor,
    ema_log_probs: torch.Tensor,
    *,
    group_index: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    response_mask: Optional[torch.Tensor] = None,
    current_log_probs: Optional[torch.Tensor] = None,
    behavior_log_probs: Optional[torch.Tensor] = None,
    clip_low: float = 0.0,
    clip_high: float = 0.0,
    normalize_adv_by_std: bool = True,
    reduction: str = "none",
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Compute RLP information-gain rewards and the clipped surrogate objective.

    Parameters
    ----------
    reasoned_log_probs:
        Log-probabilities from the reasoned predictor p_theta.
        Supported shapes: [N, T] or [B, G, T].
    ema_log_probs:
        EMA baseline log-probabilities p_bar_phi.
        Supported shapes: [T], [1, T], [N, T], [B, T], or [B, G, T].
    group_index:
        Group id per trajectory. Use this when the first dimension is flattened
        across multiple prompts and each prompt has G thoughts.
    group_size:
        Number of thoughts per prompt. Used to infer group ids when
        `group_index` is not provided.
    response_mask:
        Mask over valid tokens. If omitted, all tokens are treated as valid.
    current_log_probs:
        Log-probabilities of the current thought policy pi_theta.
    behavior_log_probs:
        Log-probabilities of the behavior snapshot pi_theta_old.
    clip_low / clip_high:
        Lower and upper clipping margins for the importance ratio.
        The ratio is clipped to [1 - clip_low, 1 + clip_high].
    normalize_adv_by_std:
        Whether to divide the group-centered advantage by the group std.
        This mirrors the normalization style used by GRPO.
    reduction:
        How to reduce token-level rewards into scalar rewards.
        One of: "none", "mean", "sum".
    epsilon:
        Numerical stability constant.

    Returns
    -------
    rewards:
        Token-level information-gain rewards when reduction == "none".
        Otherwise a scalar reward per trajectory.
    stats:
        A dictionary containing intermediate tensors such as scalar scores,
        group baselines, advantages, and optional clipped surrogate loss.
    """

    # 统一说明（便于对照伪代码 Algorithm 1）：
    # - B: prompt 数（batch of prompts）
    # - G: 每个 prompt 采样的 thought 数（group size）
    # - T: token 长度（thought token 序列长度）
    # - N: 展平后样本数，N=B*G（3D 输入）或 N 本身（2D 输入）
    # - 输入 reasoned_log_probs:
    #   1) [B, G, T]：显式分组
    #   2) [N, T]：展平形式，需要 group_index/group_size 辅助恢复组信息
    # - 输出 rewards_out:
    #   reduction="none" -> token 级 [B,G,T] 或 [N,T]
    #   reduction!="none" -> 标量级 [N]

    # 将 EMA 基线扩展到与 reasoned_log_probs 对齐的形状
    broadcast_ema = _broadcast_ema_log_probs(reasoned_log_probs, ema_log_probs, group_size)  # [B,G,T] 或 [N,T]

    if reasoned_log_probs.ndim == 3:
        batch_size, num_groups, seq_len = reasoned_log_probs.shape  # [B], [G], [T]
        rewards_token = reasoned_log_probs - broadcast_ema  # 信息增益 token 奖励: [B, G, T]
        flat_rewards = rewards_token.reshape(batch_size * num_groups, seq_len)  # [B*G, T] = [N, T]
        flat_mask = None if response_mask is None else response_mask.reshape(batch_size * num_groups, seq_len)  # [N, T]
        if group_index is not None:
            flat_group_index = group_index.to(device=reasoned_log_probs.device)  # [N]
        else:
            flat_group_index = torch.arange(batch_size, device=reasoned_log_probs.device).repeat_interleave(num_groups)  # [N]
    else:
        batch_size, seq_len = reasoned_log_probs.shape  # [N], [T]
        rewards_token = reasoned_log_probs - broadcast_ema  # [N, T]
        flat_rewards = rewards_token  # [N, T]
        flat_mask = response_mask  # [N, T] 或 None
        flat_group_index = _build_group_index(batch_size, group_index, group_size, reasoned_log_probs.device)  # [N]

    if flat_mask is None:
        flat_mask = torch.ones_like(flat_rewards, dtype=flat_rewards.dtype)  # [N, T]
    else:
        flat_mask = flat_mask.to(dtype=flat_rewards.dtype)  # [N, T]

    valid_counts = flat_mask.sum(dim=-1).clamp_min(1.0)  # 每条样本有效 token 数: [N]
    scalar_scores = (flat_rewards * flat_mask).sum(dim=-1)  # 每条样本标量分数 S_pred - S_ema: [N]
    if reduction == "mean":
        scalar_scores = scalar_scores / valid_counts  # [N]

    group_ids = torch.unique(flat_group_index, sorted=True)  # 唯一组 id: [num_groups_unique]
    group_means = torch.zeros_like(scalar_scores)  # 每条样本所属组的均值 baseline: [N]
    group_stds = torch.ones_like(scalar_scores)  # 每条样本所属组的 std: [N]

    with torch.no_grad():
        for gid in group_ids:
            group_mask = flat_group_index == gid  # 当前组布尔掩码: [N]
            group_scores = scalar_scores[group_mask]  # 当前组分数: [K]
            if group_scores.numel() == 1:
                group_mean = torch.zeros((), device=scalar_scores.device, dtype=scalar_scores.dtype)
                group_std = torch.ones((), device=scalar_scores.device, dtype=scalar_scores.dtype)
            else:
                group_mean = group_scores.mean()
                    # std 下界为 epsilon，防止极小方差导致优势爆炸
                group_std = group_scores.std(unbiased=False).clamp_min(epsilon)  # 标量
            group_means[group_mask] = group_mean  # [N]
            group_stds[group_mask] = group_std  # [N]

    if normalize_adv_by_std:
        advantages = (scalar_scores - group_means) / (group_stds + epsilon)  # A: [N]
    else:
        advantages = scalar_scores - group_means  # A: [N]

    advantages = advantages.detach()  # stop-grad，匹配 sg(A): [N]
    advantages_token = advantages.unsqueeze(-1) * flat_mask  # 扩展为 token 级优势: [N, T]

    clipped_surrogate_loss = None
    clip_fraction = None
    if current_log_probs is not None and behavior_log_probs is not None:
        if reasoned_log_probs.ndim == 3:
            current_log_probs = current_log_probs.reshape(batch_size * num_groups, seq_len)  # [N, T]
            behavior_log_probs = behavior_log_probs.reshape(batch_size * num_groups, seq_len)  # [N, T]

        if current_log_probs.shape != behavior_log_probs.shape:
            raise ValueError(
                f"current_log_probs and behavior_log_probs must match, got {tuple(current_log_probs.shape)} vs {tuple(behavior_log_probs.shape)}"
            )

            # 重要性采样比率 rho = exp(log pi_theta - log pi_theta_old)
        log_ratio = current_log_probs - behavior_log_probs  # [N, T]
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)  # [N, T]
        ratio = torch.exp(log_ratio)  # rho: [N, T]
            # 非对称上下界裁剪：clip(rho; 1-eps_l, 1+eps_h)
        ratio_clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)  # [N, T]

            # L_clip = -mean_u min(rho*A, clip(rho)*A)
        surrogate = torch.minimum(ratio * advantages_token, ratio_clipped * advantages_token)  # [N, T]
        token_loss = -(surrogate * flat_mask)  # [N, T]
        clipped_surrogate_loss = token_loss.sum(dim=-1) / valid_counts  # 每条样本的 clip loss: [N]
            # 统计有多少 token 发生了裁剪
        clip_fraction = (ratio != ratio_clipped).to(dtype=flat_rewards.dtype) * flat_mask  # [N, T]
        clip_fraction = clip_fraction.sum(dim=-1) / valid_counts  # 每条样本 clip 比例: [N]

    if reduction == "none":
        rewards_out = rewards_token if reasoned_log_probs.ndim == 3 else flat_rewards  # [B,G,T] 或 [N,T]
    else:
        rewards_out = scalar_scores  # [N]

        # 将中间量全部回传，便于训练日志和调试
    stats: dict[str, torch.Tensor] = {
        "rlp/token_rewards": flat_rewards if reasoned_log_probs.ndim == 2 else rewards_token,  # [N,T] 或 [B,G,T]
        "rlp/scalar_scores": scalar_scores,  # [N]
        "rlp/group_mean": group_means,  # [N]
        "rlp/group_std": group_stds,  # [N]
        "rlp/advantages": advantages,  # [N]
    }
    if clipped_surrogate_loss is not None:
        stats["rlp/clipped_surrogate_loss"] = clipped_surrogate_loss  # [N]
    if clip_fraction is not None:
        stats["rlp/clip_fraction"] = clip_fraction  # [N]

    return rewards_out, stats