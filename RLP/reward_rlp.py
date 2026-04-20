from __future__ import annotations

from typing import Optional

import torch


def _build_group_index(batch_size: int, group_index: Optional[torch.Tensor], group_size: Optional[int], device):
    if group_index is not None:
        return group_index.to(device=device)

    if group_size is not None:
        assert group_size > 0, f"group_size must be positive, got {group_size}"
        assert batch_size % group_size == 0, (
            f"batch_size ({batch_size}) must be divisible by group_size ({group_size}) when group_index is not provided"
        )
        return torch.arange(batch_size, device=device) // group_size

    return torch.arange(batch_size, device=device)


def _broadcast_ema_log_probs(
    reasoned_log_probs: torch.Tensor,
    ema_log_probs: torch.Tensor,
    group_size: Optional[int],
) -> torch.Tensor:
    if ema_log_probs.ndim == 1:
        ema_log_probs = ema_log_probs.unsqueeze(0)

    if reasoned_log_probs.ndim == 3:
        batch_size, num_groups, seq_len = reasoned_log_probs.shape
        assert seq_len == ema_log_probs.shape[-1], (
            f"Sequence length mismatch: reasoned_log_probs has {seq_len}, ema_log_probs has {ema_log_probs.shape[-1]}"
        )

        if ema_log_probs.ndim == 2:
            assert ema_log_probs.shape[0] in (1, batch_size), (
                f"EMA batch size must be 1 or {batch_size}, got {ema_log_probs.shape[0]}"
            )
            if ema_log_probs.shape[0] == 1:
                ema_log_probs = ema_log_probs.expand(batch_size, -1)
            ema_log_probs = ema_log_probs.unsqueeze(1).expand(batch_size, num_groups, seq_len)

        return ema_log_probs

    if reasoned_log_probs.ndim != 2:
        raise ValueError(
            f"reasoned_log_probs must be 2D or 3D, got shape {tuple(reasoned_log_probs.shape)}"
        )

    batch_size, seq_len = reasoned_log_probs.shape
    assert seq_len == ema_log_probs.shape[-1], (
        f"Sequence length mismatch: reasoned_log_probs has {seq_len}, ema_log_probs has {ema_log_probs.shape[-1]}"
    )

    if ema_log_probs.ndim == 2:
        if ema_log_probs.shape[0] == 1:
            ema_log_probs = ema_log_probs.expand(batch_size, -1)
        elif ema_log_probs.shape[0] == batch_size:
            pass
        elif group_size is not None and batch_size % group_size == 0 and ema_log_probs.shape[0] == batch_size // group_size:
            ema_log_probs = ema_log_probs.repeat_interleave(group_size, dim=0)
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
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError(f"Unsupported reduction: {reduction}")

    if reasoned_log_probs.ndim not in {2, 3}:
        raise ValueError(
            f"reasoned_log_probs must be 2D or 3D, got shape {tuple(reasoned_log_probs.shape)}"
        )

    if ema_log_probs.ndim not in {1, 2, 3}:
        raise ValueError(f"ema_log_probs must be 1D/2D/3D, got shape {tuple(ema_log_probs.shape)}")

    broadcast_ema = _broadcast_ema_log_probs(reasoned_log_probs, ema_log_probs, group_size)

    if reasoned_log_probs.ndim == 3:
        batch_size, num_groups, seq_len = reasoned_log_probs.shape
        rewards_token = reasoned_log_probs - broadcast_ema
        flat_rewards = rewards_token.reshape(batch_size * num_groups, seq_len)
        flat_mask = None if response_mask is None else response_mask.reshape(batch_size * num_groups, seq_len)
        if group_index is not None:
            flat_group_index = group_index.to(device=reasoned_log_probs.device)
        else:
            flat_group_index = torch.arange(batch_size, device=reasoned_log_probs.device).repeat_interleave(num_groups)
    else:
        batch_size, seq_len = reasoned_log_probs.shape
        rewards_token = reasoned_log_probs - broadcast_ema
        flat_rewards = rewards_token
        flat_mask = response_mask
        flat_group_index = _build_group_index(batch_size, group_index, group_size, reasoned_log_probs.device)

    if flat_mask is None:
        flat_mask = torch.ones_like(flat_rewards, dtype=flat_rewards.dtype)
    else:
        flat_mask = flat_mask.to(dtype=flat_rewards.dtype)

    valid_counts = flat_mask.sum(dim=-1).clamp_min(1.0)
    scalar_scores = (flat_rewards * flat_mask).sum(dim=-1)
    if reduction == "mean":
        scalar_scores = scalar_scores / valid_counts

    group_ids = torch.unique(flat_group_index, sorted=True)
    group_means = torch.zeros_like(scalar_scores)
    group_stds = torch.ones_like(scalar_scores)

    with torch.no_grad():
        for gid in group_ids:
            group_mask = flat_group_index == gid
            group_scores = scalar_scores[group_mask]
            if group_scores.numel() == 1:
                group_mean = torch.zeros((), device=scalar_scores.device, dtype=scalar_scores.dtype)
                group_std = torch.ones((), device=scalar_scores.device, dtype=scalar_scores.dtype)
            else:
                group_mean = group_scores.mean()
                group_std = group_scores.std(unbiased=False).clamp_min(epsilon)
            group_means[group_mask] = group_mean
            group_stds[group_mask] = group_std

    if normalize_adv_by_std:
        advantages = (scalar_scores - group_means) / (group_stds + epsilon)
    else:
        advantages = scalar_scores - group_means

    advantages = advantages.detach()
    advantages_token = advantages.unsqueeze(-1) * flat_mask

    clipped_surrogate_loss = None
    clip_fraction = None
    if current_log_probs is not None and behavior_log_probs is not None:
        if reasoned_log_probs.ndim == 3:
            current_log_probs = current_log_probs.reshape(batch_size * num_groups, seq_len)
            behavior_log_probs = behavior_log_probs.reshape(batch_size * num_groups, seq_len)

        if current_log_probs.shape != behavior_log_probs.shape:
            raise ValueError(
                f"current_log_probs and behavior_log_probs must match, got {tuple(current_log_probs.shape)} vs {tuple(behavior_log_probs.shape)}"
            )

        log_ratio = current_log_probs - behavior_log_probs
        log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio)
        ratio_clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

        surrogate = torch.minimum(ratio * advantages_token, ratio_clipped * advantages_token)
        token_loss = -(surrogate * flat_mask)
        clipped_surrogate_loss = token_loss.sum(dim=-1) / valid_counts
        clip_fraction = (ratio != ratio_clipped).to(dtype=flat_rewards.dtype) * flat_mask
        clip_fraction = clip_fraction.sum(dim=-1) / valid_counts

    if reduction == "none":
        rewards_out = rewards_token if reasoned_log_probs.ndim == 3 else flat_rewards
    else:
        rewards_out = scalar_scores

    stats: dict[str, torch.Tensor] = {
        "rlp/token_rewards": flat_rewards if reasoned_log_probs.ndim == 2 else rewards_token,
        "rlp/scalar_scores": scalar_scores,
        "rlp/group_mean": group_means,
        "rlp/group_std": group_stds,
        "rlp/advantages": advantages,
    }
    if clipped_surrogate_loss is not None:
        stats["rlp/clipped_surrogate_loss"] = clipped_surrogate_loss
    if clip_fraction is not None:
        stats["rlp/clip_fraction"] = clip_fraction

    return rewards_out, stats