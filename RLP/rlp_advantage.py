# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
RLP (Reinforcement Learning with Predictability) advantage estimator.

Registers an "rlp" advantage estimator in verl's ADV_ESTIMATOR_REGISTRY.
The advantage is computed as group-centred outcome rewards following
Equation 7 of arXiv:2510.01265:

    A(i) = (r(i) - mean(r_group))          [default]
    A(i) = (r(i) - mean(r_group)) / std    [if normalize_adv_by_std]

An optional G/(G-1) correction factor can be applied.
"""

from collections import defaultdict

import numpy as np
import torch

from verl.trainer.ppo.core_algos import register_adv_est


@register_adv_est("rlp")
def compute_rlp_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray | None = None,
    epsilon: float = 1e-6,
    config=None,
    **kwargs,
):
    """Compute RLP group-normalised advantages.

    Args:
        token_level_rewards: [B, response_len] token-level rewards.
            For RLP the outcome reward is placed on the last valid token.
        response_mask: [B, response_len] binary mask over valid response tokens.
        index: [B] array of group ids (uid). Samples sharing the same id
            belong to the same prompt group.
        epsilon: numerical stability constant.
        config: OmegaConf / dict with optional ``rlp`` sub-key containing
            ``normalize_adv_by_std`` (bool, default False) and
            ``correction_factor`` (bool, default True).

    Returns:
        advantages: [B, response_len] token-level advantages.
        returns:    same as advantages (no value baseline in RLP).
    """
    # Collapse to outcome-level scalar reward per sample
    scores = (token_level_rewards * response_mask).sum(dim=-1)  # [B]

    # --- group normalisation ---
    rlp_cfg = {}
    if config is not None:
        rlp_cfg = config.get("rlp", {}) if hasattr(config, "get") else {}
    normalize_by_std = rlp_cfg.get("normalize_adv_by_std", False)
    use_correction = rlp_cfg.get("correction_factor", True)

    # Build per-group statistics
    if index is not None:
        id2indices = defaultdict(list)
        for i, gid in enumerate(index):
            id2indices[gid].append(i)
    else:
        # Fallback: treat every sample as its own group (no normalisation)
        id2indices = {i: [i] for i in range(scores.shape[0])}

    advantages = torch.zeros_like(scores)
    with torch.no_grad():
        for gid, member_indices in id2indices.items():
            idx = torch.tensor(member_indices, device=scores.device, dtype=torch.long)
            group_scores = scores[idx]
            G = len(member_indices)

            group_mean = group_scores.mean()
            centred = group_scores - group_mean

            if normalize_by_std and G > 1:
                group_std = group_scores.std(unbiased=False).clamp(min=epsilon)
                centred = centred / group_std

            if use_correction and G > 1:
                centred = centred * (G / (G - 1))

            advantages[idx] = centred

    # Broadcast outcome-level advantage to token-level
    advantages_token = advantages.unsqueeze(-1) * response_mask  # [B, response_len]
    return advantages_token, advantages_token
