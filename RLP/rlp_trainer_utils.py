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
Trainer-level helper utilities for RLP (Reinforcement Learning with Predictability).

Provides functions to:
  - Build an extended batch (append target token x_t) for S_pred computation.
  - Build an EMA evaluation batch (prompt + empty CoT + x_t) for S_EMA computation.
  - Extract the last response-position log-prob from compute_log_prob output.
"""

import torch
from tensordict import TensorDict

from verl.utils.model import compute_position_id_with_mask


# ---------------------------------------------------------------------------
# S_pred batch: [prompt + response + x_t]
# ---------------------------------------------------------------------------

def build_s_pred_batch(batch_dict: dict, target_token_ids: torch.Tensor) -> dict:
    """Extend an existing batch by appending ``target_token_ids`` to each sequence.

    After ``generate_sequences`` and ``batch.repeat(n).union(gen_output)``, the
    batch contains:
        - ``input_ids``      [B, prompt_len + response_len]   (left-padded)
        - ``prompts``        [B, prompt_len]
        - ``responses``      [B, response_len]
        - ``attention_mask``  [B, prompt_len + response_len]
        - ``response_mask``   [B, response_len]  (may be cot_mask)
        - ``position_ids``    [B, prompt_len + response_len]

    When ``response_mask`` is a CoT-only mask (from ``compute_cot_response_mask``),
    this function zeroes out answer tokens beyond the CoT boundary in both
    ``responses`` and the response portion of ``input_ids`` / ``attention_mask``,
    then appends ``x_t`` at the position right after the last CoT token.
    This ensures the model only attends to ``prompt + CoT + x_t``.

    Args:
        batch_dict: ``batch.batch`` (a dict-like of tensors).
        target_token_ids: [B] int64 tensor – the target token x_t per sample.

    Returns:
        A **new** dict with the same keys, but sequences truncated to CoT
        and extended by 1 token (x_t).
    """
    B = target_token_ids.shape[0]
    device = target_token_ids.device

    input_ids = batch_dict["input_ids"].clone()          # [B, total_len]
    prompts = batch_dict["prompts"]                      # [B, prompt_len]
    responses = batch_dict["responses"].clone()           # [B, resp_len]
    attention_mask = batch_dict["attention_mask"].clone()  # [B, total_len]
    response_mask = batch_dict["response_mask"]           # [B, resp_len] (cot_mask)

    prompt_len = prompts.shape[1]
    resp_len = responses.shape[1]

    # Per-sample CoT lengths
    cot_lens = response_mask.sum(dim=-1).long()  # [B]

    # Vectorised: place x_t at position cot_len (right after last CoT token),
    # zero out everything beyond, and build a contiguous mask.
    pos_idx = torch.arange(resp_len, device=device).unsqueeze(0)  # [1, resp_len]

    # Case 1 (normal): cot_len < resp_len — place x_t at cot_len, mask = [1]*(cot_len+1)
    # Case 2 (full):   cot_len == resp_len — replace last token with x_t, mask = [1]*cot_len
    full = cot_lens >= resp_len  # [B]
    # Target placement position: cot_len for normal, cot_len-1 for full
    place_pos = torch.where(full, cot_lens - 1, cot_lens)  # [B]
    # Scatter x_t into responses at place_pos
    responses.scatter_(1, place_pos.unsqueeze(1), target_token_ids.unsqueeze(1))
    # Zero out everything after x_t (positions > place_pos for normal, >= cot_len for full)
    # For normal case: zero positions > cot_len; for full case: nothing extra to zero
    zero_start = torch.where(full, cot_lens, cot_lens + 1)  # [B]
    zero_mask = pos_idx >= zero_start.unsqueeze(1)  # [B, resp_len]
    responses[zero_mask] = 0

    # Build ext_response_mask: 1 for positions < end, 0 otherwise
    # end = cot_len + 1 for normal, cot_len for full
    mask_end = torch.where(full, cot_lens, cot_lens + 1)  # [B]
    ext_response_mask = (pos_idx < mask_end.unsqueeze(1)).to(response_mask.dtype)

    # Rebuild input_ids response portion and attention_mask to match
    input_ids[:, prompt_len:prompt_len + resp_len] = responses
    # Prompt attention stays; response attention mirrors ext_response_mask
    attention_mask[:, prompt_len:prompt_len + resp_len] = ext_response_mask

    ext_position_ids = compute_position_id_with_mask(attention_mask)

    out = {
        "input_ids": input_ids,
        "prompts": prompts,
        "responses": responses,
        "attention_mask": attention_mask,
        "response_mask": ext_response_mask,
        "position_ids": ext_position_ids,
    }
    return out


# ---------------------------------------------------------------------------
# S_EMA batch: [prompt + empty_cot + x_t]
# ---------------------------------------------------------------------------

def build_s_ema_batch(
    batch_dict: dict,
    target_token_ids: torch.Tensor,
    empty_cot_ids: list[int],
) -> dict:
    """Build a batch for EMA baseline evaluation.

    The EMA model evaluates ``log p_ϕ(x_t | prompt + empty_cot)`` where
    ``empty_cot`` is a fixed token sequence (e.g. ``<think>\\n\\n</think>\\n\\n``).

    Args:
        batch_dict: ``batch.batch`` (dict-like of tensors).
        target_token_ids: [B] int64 tensor.
        empty_cot_ids: List of token ids for the empty CoT prefix.

    Returns:
        A new dict suitable for ``compute_ref_log_prob`` / ``compute_log_prob``.
    """
    B = target_token_ids.shape[0]
    device = target_token_ids.device

    prompts = batch_dict["prompts"]               # [B, prompt_len]
    prompt_attn = batch_dict["attention_mask"][:, :prompts.shape[1]]  # [B, prompt_len]

    # Build the "response" part: empty_cot_ids + target_token_id
    cot_tensor = torch.tensor(empty_cot_ids, dtype=torch.long, device=device)  # [C]
    cot_expanded = cot_tensor.unsqueeze(0).expand(B, -1)  # [B, C]
    xt = target_token_ids.unsqueeze(1)                     # [B, 1]
    ema_response = torch.cat([cot_expanded, xt], dim=1)    # [B, C+1]
    ema_resp_len = ema_response.shape[1]

    ema_input_ids = torch.cat([prompts, ema_response], dim=1)  # [B, prompt_len + C + 1]
    ones_resp = torch.ones(B, ema_resp_len, dtype=prompt_attn.dtype, device=device)
    ema_attn = torch.cat([prompt_attn, ones_resp], dim=1)
    ema_position_ids = compute_position_id_with_mask(ema_attn)
    ema_response_mask = ones_resp.clone()

    out = {
        "input_ids": ema_input_ids,
        "prompts": prompts,
        "responses": ema_response,
        "attention_mask": ema_attn,
        "response_mask": ema_response_mask,
        "position_ids": ema_position_ids,
    }
    return out


# ---------------------------------------------------------------------------
# CoT-only response mask
# ---------------------------------------------------------------------------

def compute_cot_response_mask(
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    end_think_ids: list[int],
) -> torch.Tensor:
    """Build a mask that covers only the CoT (thought) portion of the response.

    RLP's policy loss is computed only over thought tokens c_t, i.e. tokens
    before and including the ``</think>\\n\\n`` delimiter.  Tokens after that
    delimiter (the "answer") must be excluded from the surrogate loss.

    Algorithm:
        For each sample, scan the response tokens for the first occurrence of
        ``end_think_ids`` (e.g. the token ids of ``</think>\\n\\n``).  The
        returned mask is 1 for all positions up to and including the last token
        of that marker, and 0 afterwards.  If the marker is not found the
        original ``response_mask`` is kept (the model did not produce an answer
        section, so all tokens are CoT).

    Args:
        responses: [B, response_len] int token ids of the response.
        response_mask: [B, response_len] original binary mask.
        end_think_ids: Token ids of the end-of-thought delimiter
            (e.g. tokenizer.encode("</think>\\n\\n", add_special_tokens=False)).

    Returns:
        [B, response_len] binary mask covering only CoT tokens.
    """
    B, T = responses.shape
    marker_len = len(end_think_ids)
    if marker_len == 0:
        return response_mask.clone()

    # Vectorised subsequence search using equality counting.
    # For each position t we check whether responses[:, t:t+marker_len]
    # matches the marker exactly.  This is equivalent to counting how many
    # of the marker_len tokens match and checking count == marker_len.
    marker = torch.tensor(end_think_ids, dtype=responses.dtype, device=responses.device)

    if T < marker_len:
        return response_mask.clone()

    # match_counts[b, t] = number of matching tokens at position t
    # We use a sliding window with unfold.
    windows = responses.unfold(dimension=1, size=marker_len, step=1)  # [B, T-M+1, M]
    match_counts = (windows == marker.unsqueeze(0).unsqueeze(0)).sum(dim=-1)  # [B, T-M+1]
    full_match = match_counts == marker_len  # [B, T-M+1]

    # Find the first match position per sample.
    # For samples without a match, first_pos stays at T (no truncation).
    # argmax on a bool tensor returns the index of the first True; when no
    # True exists (all False) it returns 0, so we need the has_match guard.
    has_match = full_match.any(dim=1)  # [B]
    first_match_pos = full_match.to(torch.int32).argmax(dim=1)  # [B]

    # end_pos = first_match_pos + marker_len (first position AFTER the marker)
    # For samples without a match, use T so nothing is zeroed out.
    end_pos = torch.where(has_match, first_match_pos + marker_len, torch.tensor(T, device=responses.device))  # [B]

    # Build the mask: keep positions < end_pos, zero out the rest.
    pos_idx = torch.arange(T, device=responses.device).unsqueeze(0)  # [1, T]
    cot_mask = response_mask.clone()
    cot_mask[pos_idx >= end_pos.unsqueeze(1)] = 0

    return cot_mask


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

def extract_last_response_logprob(log_probs: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """Extract the log-prob at the last valid response position for each sample.

    Args:
        log_probs: [B, response_len] – padded log-probs returned by
            ``no_padding_2_padding``.
        response_mask: [B, response_len] – binary mask (1 = valid).

    Returns:
        [B] tensor of scalar log-probs (one per sample).  Samples with
        zero-length responses receive 0.0 (no valid position to read).
    """
    resp_lens = response_mask.sum(dim=-1).long()   # [B]
    has_response = resp_lens > 0                    # [B] bool
    last_idx = (resp_lens - 1).clamp(min=0)         # safe index (0 when empty)
    raw = log_probs[torch.arange(log_probs.shape[0], device=log_probs.device), last_idx]
    # Zero out samples with no valid response to avoid reading garbage at index 0
    return raw * has_response.to(raw.dtype)


def place_outcome_reward_on_last_token(
    outcome_rewards: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Place a per-sample outcome reward on the last valid response token.

    Args:
        outcome_rewards: [B] scalar rewards.
        response_mask: [B, response_len] binary mask.

    Returns:
        [B, response_len] token-level reward tensor (reward on last valid
        token, zero elsewhere).  Samples with zero-length responses get
        an all-zero row (reward is silently dropped).
    """
    B, T = response_mask.shape
    token_rewards = torch.zeros(B, T, dtype=outcome_rewards.dtype, device=outcome_rewards.device)
    resp_lens = response_mask.sum(dim=-1).long()  # [B]
    has_response = resp_lens > 0                   # [B] bool
    last_idx = (resp_lens - 1).clamp(min=0)        # safe index
    # Only write for samples that actually have a response
    valid_rows = torch.where(has_response)[0]
    token_rewards[valid_rows, last_idx[valid_rows]] = outcome_rewards[valid_rows]
    return token_rewards
