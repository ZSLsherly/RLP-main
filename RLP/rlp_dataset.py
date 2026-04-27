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

import copy
import logging
import os
import re
import traceback
from collections import defaultdict
from typing import Optional, List, Union
import random

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizer, ProcessorMixin

import verl.utils.torch_functional as verl_F
from verl.utils.torch_functional import pad_sequence_to_length
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


def collate_fn(data_list: list[dict]) -> dict:
    tensors = {}
    non_tensors = {}

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                if key not in tensors:
                    tensors[key] = []
                tensors[key].append(val)
            else:
                if key not in non_tensors:
                    non_tensors[key] = []
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    output = {}
    output.update(tensors)
    output.update(non_tensors)
    return output

from verl.utils.dataset.rl_dataset import RLHFDataset

class RLHFDatasetWithTarget(RLHFDataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        super().__init__(
            data_files, tokenizer, config, processor, max_samples
        )

        self.max_target_length = 8196  # target 字段 的最长长度，超过该长度的会被截断，不足该长度的会被 padding
        self.max_response_length = config.get("max_response_length", 3072)
        self.target_key = "target"
        self.sample_target_ratio = 1.0  # 从 target 字段 中采样的比例，默认采样所有 target
        self.system_prompt = (
            "You are a continuation-and-reasoning assistant. "
            "You receive the prefix of a context, problem, solution, or derivation. "
            "First, briefly think between <think> and </think> about what should come next. "
            "Then, after </think>, continue the text in the SAME style as the prefix "
            "(notation, LaTeX, tone), focusing on the next few steps rather than jumping to a final boxed answer. "
            "Do not restate the question or add meta commentary; simply continue the content."
        )
    
    ###################重构了prompt##################### add by ahsly
    def _normalize_question(self, example: dict) -> tuple[str, int | None, list[int]]:
        question = str(example["text"]).strip()
        question_ids = self.tokenizer.encode(question, add_special_tokens=False)
        if not question_ids:
            return "", None, question_ids
        sample_token_len = min(random.randint(1024, 2048), len(question_ids))
        full_question_ids = question_ids[:sample_token_len]
        if len(full_question_ids) < 2:
            truncated_question = self.tokenizer.decode(
                full_question_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            return truncated_question, None, full_question_ids

        target_token_id = torch.tensor(int(full_question_ids[-1]), dtype=torch.long)
        truncated_question = self.tokenizer.decode(
            full_question_ids[:-1],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        return truncated_question, target_token_id, full_question_ids

    def _build_messages(self, example: dict):###跳过了
        question, _, _ = self._normalize_question(example)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        return messages
    ###################重构了prompt##################### add by ahsly


    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = dict(self.dataframe[item])
        truncated_question, target_token_id, full_question_ids = self._normalize_question(row_dict)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": truncated_question},
        ]
        model_inputs = {}

        if self.apply_chat_template_kwargs.get("chat_template") is None:
            assert hasattr(self.tokenizer, "chat_template"), (
                "chat_template should be provided in apply_chat_template_kwargs or tokenizer config, "
                "models like GLM can copy chat_template.jinja from instruct models"
            )
        raw_prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
        )
        model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        
        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]
        ###################添加了################## add by ahsly
        # NOTE: question_ids removed from row_dict to save CPU memory.
        # It was never used in the trainer and costs ~56KB per sample as
        # a Python list in non_tensor_batch, amplified 16x by rollout.n.
        if target_token_id is not None:###这里target_id必定存在，不然RLP无法训练
            target_tensor = target_token_id.to(dtype=torch.long)
        else:
            # Fallback: use a dummy token id when target is unavailable (very short text).
            # Prefer pad_token_id, fall back to eos_token_id, then 0.
            # The corresponding has_valid_target=False ensures this dummy is
            # masked out in the trainer regardless of the sentinel value chosen.
            _fallback_id = self.tokenizer.pad_token_id
            if _fallback_id is None:
                _fallback_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
            target_tensor = torch.tensor(_fallback_id, dtype=torch.long)
        target_ids = target_tensor.view(1)
        row_dict["target"] = target_tensor
        row_dict["target_ids"] = target_ids
        row_dict["has_valid_target"] = target_token_id is not None
        # Satisfy AgentLoop -> RewardLoop non_tensor_batch contract.
        # reward_manager.naive expects:
        #   - data_source
        #   - reward_model.ground_truth
        # For next-token RLP data, ground_truth uses the target token text.
        metadata = row_dict.get("metadata", {})
        if "data_source" not in row_dict or row_dict.get("data_source") is None:
            inferred_source = None
            if isinstance(metadata, dict):
                inferred_source = (
                    metadata.get("data_source")
                    or metadata.get("source")
                    or metadata.get("dataset")
                    or metadata.get("task")
                )
            row_dict["data_source"] = inferred_source or self.config.get("data_source", "unknown")

        target_text = self.tokenizer.decode(
            [int(target_tensor.item())],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if "reward_model" not in row_dict or row_dict.get("reward_model") is None:
            row_dict["reward_model"] = {"ground_truth": target_text}
        ###################添加了################## add by ahsly
        

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # get prompts with chat template
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt  # array of strings
            

        # add index for each prompt
        if "extra_info" not in row_dict or row_dict["extra_info"] is None:
            row_dict["extra_info"] = dict()
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        interaction_kwargs = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning(
                "tools_kwargs is empty for index {}, data source: {}",
                index,
                row_dict.get("data_source", "unknown"),
            )
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs

        # Clean up bulky fields that are no longer needed after prompt
        # construction.  These survive into non_tensor_batch and get
        # repeated rollout.n times (e.g. 16x), causing severe CPU OOM.
        for _drop_key in ("text",):
            row_dict.pop(_drop_key, None)

        return row_dict

    def random_get(self, num):
        """
        Randomly select and process num data samples, with processing identical to __getitem__ function
        
        Args:
            num (int): Number of data samples to randomly select
            
        Returns:
            dict: Batch data containing num samples, where each key's value is a list or stacked tensor of all samples' values for that key
        """
        if num <= 0:
            raise ValueError("num must be positive")
        
        # 确保不超过数据集大小
        num = min(num, len(self.dataframe))
        
        # 随机选择num个不重复的索引
        indices = np.random.choice(len(self.dataframe), size=num, replace=False)
        
        # 收集所有样本的数据
        batch_data = []
        for idx in indices:
            sample_data = self.__getitem__(idx)
            batch_data.append(sample_data)
        
        # 使用collate_fn整理数据
        return collate_fn(batch_data)

    def remove_data(self, remove_item_list):
        """
        Remove data corresponding to all items in remove_item_list (all values are of type int)
        
        Args:
            remove_item_list (List[int]): List of data indices to be removed
        """
        if not remove_item_list:
            return
        
        # 确保索引在有效范围内
        valid_indices = [idx for idx in remove_item_list if 0 <= idx < len(self.dataframe)]
        
        if not valid_indices:
            return
            
        # 从dataframe中删除指定索引的行
        self.dataframe = self.dataframe.drop(self.dataframe.index[valid_indices]).reset_index(drop=True)
        
        logger.info(f"Removed {len(valid_indices)} items from dataset. New dataset size: {len(self.dataframe)}")

    def _process_target(self, tgt: str, prompt: str, add_eos=False) -> torch.Tensor:
        if prompt.endswith('<think>\n') and tgt.startswith('<think>\n'):
            tgt = tgt[len('<think>\n'):]
        tgt_input_ids = self.tokenizer(tgt, add_special_tokens=False, return_tensors='pt')['input_ids'].reshape(-1) # [1, l]
        if add_eos:
            tgt_input_ids = torch.cat([tgt_input_ids, torch.tensor([self.tokenizer.eos_token_id], device=tgt_input_ids.device, dtype=tgt_input_ids.dtype).reshape(-1)])

        tgt_input_ids = tgt_input_ids.reshape(1, -1)
        # padding or truncate
        sequence_length = tgt_input_ids.shape[-1]
        if sequence_length < self.max_target_length:
            # right pad for tgt_input_ids
            tgt_input_ids = pad_sequence_to_length(tgt_input_ids,
                                            max_seq_len=self.max_target_length,
                                            pad_token_id=self.tokenizer.pad_token_id,
                                            left_pad=False)
        else:
            assert self.truncation in ('right', 'error')
            tgt_input_ids = tgt_input_ids[:, :self.max_target_length]
        
        tgt_input_ids = tgt_input_ids.squeeze(0)

        return tgt_input_ids

from verl import DataProto
class BufferedDataLoader:
    def __init__(self, dataloader):
        self.dataloader = dataloader
        self.batch_size = dataloader.batch_size
        self.buffer = []
        self.dataloader_iter = None

    def start_new_epoch(self):
        """Reset for new epoch"""
        self.dataloader_iter = iter(self.dataloader)

    def get_next_batch(self):
        try:
            return next(self.dataloader_iter)
        except StopIteration:
            raise StopIteration

    def __len__(self):
        return len(self.dataloader)

    def add_to_buffer(self, samples):
        if len(self.buffer) == 0:
            self.buffer = samples
        else:
            self.buffer = DataProto.concat([self.buffer, samples])

    def get_from_buffer(self, count, dp_size):
        if count > self.buffer_size():
            count = (self.buffer_size() // dp_size) * dp_size
        samples = self.buffer.slice(range(0, count))
        self.buffer = self.buffer.slice(range(count, self.buffer_size()))
        return samples

    def buffer_size(self):
        return len(self.buffer)

import torch

class ResumableRandomSampler(torch.utils.data.Sampler):
    r"""Samples elements randomly. If without replacement, then sample from a shuffled dataset.
    If with replacement, then user can specify :attr:`num_samples` to draw.
    Arguments:
        data_source (Dataset): dataset to sample from
        replacement (bool): samples are drawn on-demand with replacement if ``True``, default=``False``
        num_samples (int): number of samples to draw, default=`len(dataset)`. This argument
            is supposed to be specified only when `replacement` is ``True``.
        generator (Generator): Generator used in sampling.
    """
    #data_source: Sized
    #replacement: bool

    def __init__(self, data_source):
        self.data_source = data_source
        self.generator = torch.Generator()
        self.generator.manual_seed(47)
        
        self.perm_index = 0
        self.perm = torch.randperm(self.num_samples, generator=self.generator)
        
    @property
    def num_samples(self) -> int:
        return len(self.data_source)

    def __iter__(self):
        if self.perm_index >= len(self.perm):
            self.perm_index = 0
            self.perm = torch.randperm(self.num_samples, generator=self.generator)
            
        while self.perm_index < len(self.perm):
            self.perm_index += 1
            yield self.perm[self.perm_index-1].item() # the output index should be int

    def __len__(self):
        return self.num_samples
    
    def get_state(self):
        return {"perm": self.perm, "perm_index": self.perm_index, "generator_state": self.generator.get_state()}
    
    def set_state(self, state):
        self.perm = state["perm"]
        self.perm_index = state["perm_index"]
        self.generator.set_state(state["generator_state"])

def _pre_process_inputs_right_pad(pad_token_id, prompt_token_ids: torch.Tensor) -> List[int]:
    # remove the left padding in the prompt token_id
    # pad_token_id = self.llm_engine.tokenizer.pad_token_id if self.llm_engine.tokenizer.pad_token_id is not None else self.llm_engine.tokenizer.eos_token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)
    token_ids = prompt_token_ids[:non_pad_index[-1][0]].tolist()
    return token_ids
