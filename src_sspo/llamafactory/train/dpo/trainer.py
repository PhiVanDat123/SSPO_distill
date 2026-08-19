"""
Train SSPO.

This code is created based on the official code of LLaMA-Factory and the alignment handbook.
(https://github.com/hiyouga/LLaMA-Factory)
(https://github.com/huggingface/alignment-handbook)

(Zheng, Y., Zhang, R., Zhang, J., Ye, Y., & Luo, Z. (2024). 
Llamafactory: Unified efficient fine-tuning of 100+ language models. 
arXiv preprint arXiv:2403.13372.)

"""

# Copyright 2024 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's TRL library.
# https://github.com/huggingface/trl/blob/v0.8.0/trl/trainer/dpo_trainer.py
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


import warnings
import math
import os
import time
from collections import defaultdict
from contextlib import nullcontext
from types import MethodType
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Tuple, Union, Any

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import Trainer
from trl import DPOTrainer
from trl.models.utils import unwrap_model_for_generation
from trl.trainer import disable_dropout_in_model
from typing_extensions import override

from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ...extras import logging
from ..callbacks import SaveProcessorCallback
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler, get_batch_logps, nested_detach

logger = logging.get_logger(__name__)

if TYPE_CHECKING:
    from transformers import PreTrainedModel, ProcessorMixin

    from ...hparams import FinetuningArguments


class CustomDPOTrainer(DPOTrainer):
    def __init__(
        self,
        model: Union["PreTrainedModel", torch.nn.Module],
        ref_model: Optional[Union["PreTrainedModel", torch.nn.Module]],
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        sspo_reward_model: Optional[Union["PreTrainedModel", torch.nn.Module]] = None,
        disable_dropout: bool = True,
        **kwargs,
    ):
        #! EDIT : remove processing_class for SSPO
        # if is_transformers_version_greater_than("4.46"):
        #     kwargs["processing_class"] = kwargs.pop("tokenizer")

        if disable_dropout:
            disable_dropout_in_model(model)
            if ref_model is not None:
                disable_dropout_in_model(ref_model)
            if sspo_reward_model is not None:
                disable_dropout_in_model(sspo_reward_model)

        self.finetuning_args = finetuning_args
        self.f_divergence_type = "reverse_kl"
        self.reference_free = False
        self.use_dpo_data_collator = True  # hack to avoid warning
        self.generate_during_eval = False  # disable at evaluation
        self.label_pad_token_id = IGNORE_INDEX
        self.padding_value = 0
        self.is_encoder_decoder = model.config.is_encoder_decoder
        self.precompute_ref_log_probs = False
        self._precomputed_train_ref_log_probs = False
        self._precomputed_eval_ref_log_probs = False
        self._peft_has_been_casted_to_bf16 = False

        self.ref_model = ref_model
        self.sspo_reward_model = sspo_reward_model
        self.tokenizer = kwargs.get("tokenizer")
        self._stored_metrics = defaultdict(lambda: defaultdict(list))

        # dpo hyperparams
        self.beta = finetuning_args.pref_beta
        self.loss_type = finetuning_args.pref_loss
        self.ftx_gamma = finetuning_args.pref_ftx
        self.label_smoothing = finetuning_args.dpo_label_smoothing
        self.simpo_gamma = finetuning_args.simpo_gamma

        #! EDIT : SSPO hyperparams
        self.sspo_gamma_min = finetuning_args.sspo_gamma_min
        self.sspo_gamma_0 = finetuning_args.sspo_gamma_0
        self.sspo_gamma_decay = finetuning_args.sspo_gamma_decay
        self.sspo_prior = finetuning_args.sspo_prior
        self.sspo_srkl_coef = finetuning_args.sspo_srkl_coef
        self.sspo_srkl_alpha = finetuning_args.sspo_srkl_alpha
        self.sspo_kl_direction = getattr(finetuning_args, "sspo_kl_direction", "reverse")
        self.sspo_nll_coef = getattr(finetuning_args, "sspo_nll_coef", 0.0)
        self.sspo_gamma_auto = getattr(finetuning_args, "sspo_gamma_auto", True)
        # Colocated per-rank vLLM engine for SSPO online generation (lazy; see _ensure_vllm).
        self.sspo_use_vllm = getattr(finetuning_args, "sspo_use_vllm", False)
        self._vllm = None
        self._vllm_synced_step = -1
        self._last_gen_seconds = 0.0

        #! EDIT : Add moving average params for reward normalization
        self.reward_norm_momentum = 0.95  # moving average momentum value
        self.running_mean = None  # moving average value
        self.running_var = None  # moving variance value
        # Student-scale EMA over labeled policy logps: the u-loss margin must live on the
        # student's own likelihood scale, not the fixed scorer's.
        self.policy_running_mean = None
        self.policy_running_var = None
        self.reward_clip_range = 5.0  # reward clipping range
        
        Trainer.__init__(self, model=model, **kwargs)
        # super().__init__(model=model, ref_model=ref_model, **kwargs)
        self.model_accepts_loss_kwargs = False  # overwrite trainer's default behavior
        if not hasattr(self, "accelerator"):
            raise AttributeError("Please update `transformers`.")

        warnings.simplefilter("ignore")  # remove gc warnings on ref model

        if ref_model is not None:
            if self.is_deepspeed_enabled:
                if not (
                    getattr(ref_model, "is_loaded_in_8bit", False) or getattr(ref_model, "is_loaded_in_4bit", False)
                ):  # quantized models are already set on the correct device
                    self.ref_model = self._prepare_deepspeed(self.ref_model)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
                self.ref_model.eval()

        if sspo_reward_model is not None:
            if self.is_deepspeed_enabled:
                if not (
                    getattr(sspo_reward_model, "is_loaded_in_8bit", False)
                    or getattr(sspo_reward_model, "is_loaded_in_4bit", False)
                ):
                    self.sspo_reward_model = self._prepare_deepspeed(self.sspo_reward_model)
            else:
                self.sspo_reward_model = self.accelerator.prepare_model(self.sspo_reward_model, evaluation_mode=True)
                self.sspo_reward_model.eval()

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler()

    @override
    def get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs):
        r"""
        Replaces the method of KTO Trainer with the one of the standard Trainer.
        """
        return Trainer.get_batch_samples(self, epoch_iterator, num_batches, *args, **kwargs)

    def odds_ratio_loss(self, chosen_logps: "torch.Tensor", rejected_logps: "torch.Tensor") -> "torch.Tensor":
        r"""
        Computes ORPO's odds ratio (OR) loss for batched log probabilities of the policy model.
        """
        log_odds = (chosen_logps - rejected_logps) - (
            torch.log1p(-torch.exp(chosen_logps)) - torch.log1p(-torch.exp(rejected_logps))
        )
        sft_loss = -chosen_logps
        odds_ratio_loss = -F.logsigmoid(log_odds)
        orpo_loss = sft_loss + self.beta * odds_ratio_loss
        return orpo_loss

    def simpo_loss(self, chosen_logps: "torch.Tensor", rejected_logps: "torch.Tensor") -> "torch.Tensor":
        r"""
        Computes SimPO loss for batched log probabilities of the policy model.
        """
        pi_logratios = chosen_logps - rejected_logps
        gamma_logratios = self.simpo_gamma / self.beta
        logits = pi_logratios - gamma_logratios
        simpo_loss = -F.logsigmoid(self.beta * logits)
        return simpo_loss

    def _score_labeled_with_fixed_model(
        self, batch: Dict[str, "torch.Tensor"]
    ) -> Tuple[Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        """
        Scores only labeled chosen/rejected responses with the fixed SSPO scorer.
        """
        if self.sspo_reward_model is None:
            return None, None

        with torch.no_grad():
            reward_outputs = self.concatenated_forward(self.sspo_reward_model, nested_detach(batch, clone=True))
            reward_chosen_logps, reward_rejected_logps = reward_outputs[:2]

        return reward_chosen_logps.detach(), reward_rejected_logps.detach()

    def _get_labeled_batch(self, batch: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        """
        Keeps only chosen/rejected rows so SSPO reward and preference forwards do not score dataset unlabeled responses.
        """
        num_chosen = batch["num_chosen"].item() if "num_chosen" in batch else 0
        num_rejected = batch["num_rejected"].item() if "num_rejected" in batch else 0
        labeled_size = num_chosen + num_rejected
        labeled_batch = {}

        for key, value in batch.items():
            if key in {"num_chosen", "num_rejected", "num_unlabeled"}:
                continue

            if torch.is_tensor(value) and value.dim() > 0 and value.size(0) >= labeled_size:
                labeled_batch[key] = value[:labeled_size]
            else:
                labeled_batch[key] = value

        labeled_batch["num_chosen"] = torch.tensor([num_chosen], dtype=torch.int32, device=batch["input_ids"].device)
        labeled_batch["num_rejected"] = torch.tensor([num_rejected], dtype=torch.int32, device=batch["input_ids"].device)
        labeled_batch["num_unlabeled"] = torch.tensor([0], dtype=torch.int32, device=batch["input_ids"].device)
        return labeled_batch

    def _teacher_scores_on_generated(
        self,
        generated_logits: "torch.Tensor",
        generated_input_ids: "torch.Tensor",
        generated_attention_mask: "torch.Tensor",
        generated_labels: "torch.Tensor",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """
        One fixed-scorer forward over student generations, reused for two outputs:
        the skewed KL distillation loss (reverse or forward, per sspo_kl_direction)
        and the scorer's length-normalized log-prob of each
        generation, which is the SSPO pseudo-label decision variable (the u-loss must be
        gated by the fixed scorer's judgment, not the student's self-likelihood).
        """
        device = generated_logits.device
        if self.sspo_reward_model is None or generated_input_ids.size(0) == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)

        with torch.no_grad():
            teacher_logits = self.sspo_reward_model(
                input_ids=generated_input_ids,
                attention_mask=generated_attention_mask,
                return_dict=True,
                use_cache=False,
            ).logits.to(torch.float32)

        if teacher_logits.shape != generated_logits.shape:
            raise ValueError(
                "SSPO SRKL requires the fixed scorer and student to have matching logits shapes. "
                f"Got scorer={tuple(teacher_logits.shape)} and student={tuple(generated_logits.shape)}."
            )

        labels = generated_labels[:, 1:]
        loss_mask = labels != IGNORE_INDEX
        student_vocab_logps = generated_logits[:, :-1, :].log_softmax(-1)
        teacher_vocab_logps = teacher_logits[:, :-1, :].log_softmax(-1)

        safe_labels = labels.clamp(min=0)
        teacher_token_logps = teacher_vocab_logps.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        fixed_generated_logps = ((teacher_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)).detach()

        if self.sspo_srkl_coef <= 0:
            return torch.tensor([], device=device), fixed_generated_logps

        alpha = max(min(float(self.sspo_srkl_alpha), 1.0 - 1e-6), 1e-6)
        if self.sspo_kl_direction == "forward":
            # Skewed forward KL (DistiLLM): KL(p || alpha*p + (1-alpha)*q), teacher as the
            # expectation distribution. Gradient reaches the student only through the
            # mixture, so the student term must stay live (not detached).
            mix_vocab_logps = torch.logsumexp(
                torch.stack(
                    [
                        math.log(alpha) + teacher_vocab_logps,
                        math.log(1 - alpha) + student_vocab_logps,
                    ],
                    dim=0,
                ),
                dim=0,
            )
            srkl_per_token = (teacher_vocab_logps.exp() * (teacher_vocab_logps - mix_vocab_logps)).sum(-1)
        else:
            # Skewed reverse KL (DistiLLM): KL(q || alpha*q + (1-alpha)*p), student as the
            # expectation distribution with its mixture component detached.
            mix_vocab_logps = torch.logsumexp(
                torch.stack(
                    [
                        math.log(1 - alpha) + teacher_vocab_logps,
                        math.log(alpha) + student_vocab_logps.detach(),
                    ],
                    dim=0,
                ),
                dim=0,
            )
            srkl_per_token = (student_vocab_logps.exp() * (student_vocab_logps - mix_vocab_logps)).sum(-1)
        srkl_losses = (srkl_per_token * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)

        return srkl_losses, fixed_generated_logps

    def _ensure_vllm(self, model: "PreTrainedModel") -> None:
        """
        Creates the colocated per-rank vLLM engine (TRL-style: tensor_parallel_size=1 under
        the existing torchrun launch via external_launcher, sharing each training GPU).
        Engine init is collective across ranks, so every rank must reach this at the same
        call site (get_batch_loss_metrics) rather than only on ranks that hold unlabeled rows.
        """
        if self._vllm is not None:
            return
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # weight sync needs the in-process engine
        from vllm import LLM

        # vLLM's startup check reads device-level free memory, which counts torch's
        # cached-but-unused reservations as used; release them first.
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            print(
                f"[sspo-vllm] rank {self.accelerator.process_index} pre-init: "
                f"allocated={torch.cuda.memory_allocated()/2**30:.1f}G "
                f"reserved={torch.cuda.memory_reserved()/2**30:.1f}G "
                f"device_free={free_b/2**30:.1f}G/{total_b/2**30:.1f}G",
                flush=True,
            )
            torch.cuda.empty_cache()

        unwrapped = self.accelerator.unwrap_model(model)
        self._vllm = LLM(
            model=unwrapped.config._name_or_path,
            dtype="bfloat16",
            gpu_memory_utilization=self.finetuning_args.sspo_vllm_gpu_util,
            max_model_len=self.finetuning_args.sspo_vllm_max_model_len,
            distributed_executor_backend="external_launcher",
            enable_prefix_caching=False,
            seed=int(self.args.seed) + int(self.accelerator.process_index),
        )
        self._sync_vllm_weights(model)

    def _vllm_model_handle(self):
        """The engine's underlying nn.Module; the attribute path differs across vLLM versions."""
        for path in (
            "llm_engine.model_executor.driver_worker.model_runner.model",
            "llm_engine.model_executor.driver_worker.worker.model_runner.model",
            "llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model",
        ):
            obj = self._vllm
            try:
                for attr in path.split("."):
                    obj = getattr(obj, attr)
                return obj
            except AttributeError:
                continue
        raise RuntimeError(
            "Unsupported vLLM version: cannot reach the engine's model for weight sync; set `sspo_use_vllm: false`."
        )

    def _sync_vllm_weights(self, model: "PreTrainedModel") -> None:
        """Copies the live policy weights into the colocated engine (same-GPU tensor copies)."""
        unwrapped = self.accelerator.unwrap_model(model)
        handle = self._vllm_model_handle()
        handle.load_weights((name, param.data) for name, param in unwrapped.named_parameters())
        self._vllm_synced_step = int(self.state.global_step)

    def _vllm_generate(
        self, model: "PreTrainedModel", prompt_ids_list: List["torch.Tensor"], eos_token_id: Optional[int], device
    ) -> List["torch.Tensor"]:
        """Greedy completions (token ids) per prompt, matching the HF generate() settings."""
        from vllm import SamplingParams

        self._ensure_vllm(model)
        if int(self.state.global_step) != self._vllm_synced_step:
            self._sync_vllm_weights(model)

        max_new = int(self.finetuning_args.sspo_generation_max_new_tokens)
        max_len = int(self.finetuning_args.sspo_vllm_max_model_len)
        prompts, params = [], []
        for row in prompt_ids_list:
            ids = [int(t) for t in row.tolist()]
            if len(ids) > max_len - 1:  # defensive: keep the prompt tail, leave room to generate
                ids = ids[-(max(max_len - max_new, 1) - 1):]
            prompts.append({"prompt_token_ids": ids})
            params.append(SamplingParams(temperature=0.0, max_tokens=max(min(max_new, max_len - len(ids)), 1)))
        outputs = self._vllm.generate(prompts, params, use_tqdm=False)

        completions = []
        for out in outputs:
            gen = out.outputs[0]
            token_ids = list(gen.token_ids)
            if gen.finish_reason == "stop" and eos_token_id is not None:
                # HF generate() keeps the eos token in the sequence; normalize to that
                # regardless of whether this vLLM version includes the stop token.
                while token_ids and token_ids[-1] == eos_token_id:
                    token_ids = token_ids[:-1]
                token_ids.append(eos_token_id)
            if not token_ids:
                token_ids = [eos_token_id if eos_token_id is not None else 0]
            completions.append(torch.tensor(token_ids, dtype=torch.long, device=device))
        return completions

    def _generate_student_unlabeled_logps(
        self, model: "PreTrainedModel", batch: Dict[str, "torch.Tensor"]
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """
        Generates student responses from unlabeled prompts and returns policy log-probs and SRKL losses.
        """
        num_chosen = batch["num_chosen"].item() if "num_chosen" in batch else 0
        num_rejected = batch["num_rejected"].item() if "num_rejected" in batch else 0
        num_unlabeled = batch["num_unlabeled"].item() if "num_unlabeled" in batch else 0
        if num_unlabeled == 0:
            self._last_gen_seconds = 0.0
            device = next(model.parameters()).device
            empty = torch.tensor([], device=device)
            return empty, empty.clone(), empty.clone()

        start_idx = num_chosen + num_rejected
        end_idx = start_idx + num_unlabeled
        input_ids = batch["input_ids"][start_idx:end_idx]
        labels = batch["labels"][start_idx:end_idx]
        attention_mask = batch["attention_mask"][start_idx:end_idx]
        device = input_ids.device
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer is not None else self.padding_value
        eos_token_id = self.tokenizer.eos_token_id if self.tokenizer is not None else None

        prompt_ids_list = []
        prompt_lengths = []
        for row_input_ids, row_labels, row_attention_mask in zip(input_ids, labels, attention_mask):
            non_label_positions = torch.nonzero(row_labels != IGNORE_INDEX, as_tuple=False)
            if non_label_positions.numel() > 0:
                prompt_len = int(non_label_positions[0].item())
            else:
                prompt_len = int(row_attention_mask.sum().item())

            prompt_len = max(prompt_len, 1)
            prompt_lengths.append(prompt_len)
            prompt_ids_list.append(row_input_ids[:prompt_len])

        gen_start = time.perf_counter()
        if self.sspo_use_vllm:
            completions = self._vllm_generate(model, prompt_ids_list, eos_token_id, device)
        else:
            # Left-pad prompts: generate() appends at the sequence end, so right padding would
            # start every completion at the padded column and condition its first token on PAD.
            prompt_input_ids = (
                pad_sequence([ids.flip(0) for ids in prompt_ids_list], batch_first=True, padding_value=pad_token_id)
                .flip(1)
                .to(device)
            )
            prompt_attention_mask = prompt_input_ids.ne(pad_token_id).long()

            was_training = model.training
            model.eval()
            with torch.no_grad():
                with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                    generated_input_ids = unwrapped_model.generate(
                        input_ids=prompt_input_ids,
                        attention_mask=prompt_attention_mask,
                        max_new_tokens=self.finetuning_args.sspo_generation_max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_token_id,
                        eos_token_id=eos_token_id,
                    )

            if was_training:
                model.train()

            prompt_width = prompt_input_ids.size(1)
            completion_ids = generated_input_ids[:, prompt_width:]
            completions = []
            for row_idx in range(len(prompt_ids_list)):
                completion = completion_ids[row_idx]
                pad_positions = (completion == pad_token_id).nonzero(as_tuple=False)
                if pad_positions.numel() > 0:  # generate() fills finished rows with pad
                    completion = completion[: int(pad_positions[0].item())]
                completions.append(completion)
        self._last_gen_seconds = time.perf_counter() - gen_start

        # Re-pack each row contiguously (prompt + completion, no interior/left pads) so the
        # student and fixed-scorer forwards score the completion tokens at the positions
        # they were generated at.
        packed_rows = []
        packed_label_rows = []
        for row_idx, prompt_len in enumerate(prompt_lengths):
            row = torch.cat([prompt_ids_list[row_idx].to(device), completions[row_idx]], dim=0)
            row_labels = row.clone()
            row_labels[:prompt_len] = IGNORE_INDEX
            packed_rows.append(row)
            packed_label_rows.append(row_labels)

        generated_input_ids = pad_sequence(packed_rows, batch_first=True, padding_value=pad_token_id).to(device)
        generated_labels = pad_sequence(packed_label_rows, batch_first=True, padding_value=IGNORE_INDEX).to(device)
        generated_attention_mask = torch.zeros_like(generated_input_ids)
        for row_idx, row in enumerate(packed_rows):
            generated_attention_mask[row_idx, : row.size(0)] = 1
        generated_logits = model(
            input_ids=generated_input_ids,
            attention_mask=generated_attention_mask,
            return_dict=True,
            use_cache=False,
        ).logits.to(torch.float32)
        generated_logps, generated_lengths = get_batch_logps(logits=generated_logits, labels=generated_labels)
        generated_logps = generated_logps / generated_lengths.clamp(min=1)
        generated_srkl_losses, fixed_generated_logps = self._teacher_scores_on_generated(
            generated_logits=generated_logits,
            generated_input_ids=generated_input_ids,
            generated_attention_mask=generated_attention_mask,
            generated_labels=generated_labels,
        )
        return generated_logps, generated_srkl_losses, fixed_generated_logps
    
    def _current_gamma(self) -> float:
        """
        Labeled/unlabeled mixing weight. With sspo_gamma_auto, the decay rate is derived
        from the run length so gamma reaches sspo_gamma_min at ~70% of training; a fixed
        rate never reaches the floor on short runs (746 steps at 0.001 ends at 0.47).
        """
        t = self.state.global_step
        gamma_decay = self.sspo_gamma_decay
        max_steps = int(getattr(self.state, "max_steps", 0) or 0)
        if self.sspo_gamma_auto and max_steps > 0 and 0.0 < self.sspo_gamma_min < self.sspo_gamma_0:
            gamma_decay = math.log(self.sspo_gamma_0 / self.sspo_gamma_min) / (0.7 * max_steps)
        return max(self.sspo_gamma_min, self.sspo_gamma_0 * math.exp(-gamma_decay * t))

    #! EDIT : add unlabeled data for SSPO training
    def sspo_loss(
            self,
            policy_chosen_logps: "torch.Tensor",
            policy_rejected_logps: "torch.Tensor",
            policy_unlabeled_logps: "torch.Tensor",
            fixed_reward_chosen_logps: Optional["torch.Tensor"] = None,
            fixed_reward_rejected_logps: Optional["torch.Tensor"] = None,
            reference_chosen_logps: Optional["torch.Tensor"] = None,
            reference_rejected_logps: Optional["torch.Tensor"] = None,
            reference_unlabeled_logps: Optional["torch.Tensor"] = None,
            fixed_generated_logps: Optional["torch.Tensor"] = None
        ) -> "torch.Tensor":

        device = self.accelerator.device
        current_gamma = self._current_gamma()
        
        def update_labeled_reward_stats(rewards: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
            """Updates EMA stats from fixed-model labeled rewards only."""
            if rewards.numel() == 0:
                if self.running_mean is not None and self.running_var is not None:
                    return self.running_mean, torch.sqrt(self.running_var)
                mean = torch.tensor(0.0, device=device)
                std = torch.tensor(1.0, device=device)
                return mean, std

            batch_mean = rewards.mean().detach()
            batch_var = rewards.var(unbiased=False).detach() + eps

            if self.running_mean is None or self.running_var is None:
                self.running_mean = batch_mean.clone()
                self.running_var = batch_var.clone()
            else:
                a = self.reward_norm_momentum
                self.running_mean = a * self.running_mean + (1 - a) * batch_mean
                self.running_var = a * self.running_var + (1 - a) * batch_var

            return self.running_mean, torch.sqrt(self.running_var)

        fixed_reward_chosen_logps = fixed_reward_chosen_logps if fixed_reward_chosen_logps is not None else policy_chosen_logps.detach()
        fixed_reward_rejected_logps = (
            fixed_reward_rejected_logps if fixed_reward_rejected_logps is not None else policy_rejected_logps.detach()
        )
        labeled_reward_parts = [
            rewards for rewards in [fixed_reward_chosen_logps, fixed_reward_rejected_logps] if rewards.numel() > 0
        ]
        fixed_labeled_rewards = torch.cat(labeled_reward_parts) if len(labeled_reward_parts) > 0 else torch.tensor([], device=device)
        reward_mean, reward_std = update_labeled_reward_stats(fixed_labeled_rewards)
        normalized_fixed_chosen_rewards = torch.clamp(
            (fixed_reward_chosen_logps - reward_mean) / reward_std,
            -self.reward_clip_range,
            self.reward_clip_range,
        )
        # Decision variable: fixed scorer's z-scored judgment of each generation (no grad).
        # Comparing the student's self-logp against fixed-scorer statistics conflates two
        # likelihood scales (greedy self-logps sit ~1 nat/token above the scorer's scores),
        # which saturates the threshold test into a constant "positive" answer.
        if fixed_generated_logps is not None and fixed_generated_logps.numel() > 0:
            normalized_fixed_generated = torch.clamp(
                (fixed_generated_logps - reward_mean) / reward_std,
                -self.reward_clip_range,
                self.reward_clip_range,
            )
        else:
            normalized_fixed_generated = None

        # Margin variable: student logps z-scored by an EMA over the student's own labeled
        # logps (grad flows through policy_unlabeled_logps only).
        def update_policy_labeled_stats(scores: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
            if scores.numel() == 0:
                if self.policy_running_mean is None or self.policy_running_var is None:
                    return torch.tensor(0.0, device=device), torch.tensor(1.0, device=device)
                return self.policy_running_mean, torch.sqrt(self.policy_running_var)

            batch_mean = scores.mean().detach()
            batch_var = scores.var(unbiased=False).detach() + eps
            if self.policy_running_mean is None or self.policy_running_var is None:
                self.policy_running_mean = batch_mean.clone()
                self.policy_running_var = batch_var.clone()
            else:
                a = self.reward_norm_momentum
                self.policy_running_mean = a * self.policy_running_mean + (1 - a) * batch_mean
                self.policy_running_var = a * self.policy_running_var + (1 - a) * batch_var
            return self.policy_running_mean, torch.sqrt(self.policy_running_var)

        policy_labeled_parts = [
            scores.detach() for scores in [policy_chosen_logps, policy_rejected_logps] if scores.numel() > 0
        ]
        policy_labeled_scores = (
            torch.cat(policy_labeled_parts) if len(policy_labeled_parts) > 0 else torch.tensor([], device=device)
        )
        policy_mean, policy_std = update_policy_labeled_stats(policy_labeled_scores)
        normalized_policy_chosen = (
            torch.clamp(
                (policy_chosen_logps.detach() - policy_mean) / policy_std,
                -self.reward_clip_range,
                self.reward_clip_range,
            )
            if policy_chosen_logps.numel() > 0
            else torch.tensor([], device=device)
        )
        normalized_generated_logps = torch.clamp(
            (policy_unlabeled_logps - policy_mean) / policy_std,
            -self.reward_clip_range,
            self.reward_clip_range,
        )

        if reference_chosen_logps is not None and reference_rejected_logps is not None:
            policy_chosen_logps_adjusted = policy_chosen_logps - reference_chosen_logps
            policy_rejected_logps_adjusted = policy_rejected_logps - reference_rejected_logps

            logits = self.beta * (policy_chosen_logps_adjusted - policy_rejected_logps_adjusted)
            pn_loss = -F.logsigmoid(logits)
        else:
            pn_loss = self.simpo_loss(policy_chosen_logps, policy_rejected_logps) if policy_chosen_logps.numel() > 0 or policy_rejected_logps.numel() > 0 else torch.tensor(0.0, device=device, requires_grad=True)

        # Decision threshold on the fixed scorer's scale (as in the original design).
        if normalized_fixed_chosen_rewards.numel() > 0:
            threshold = torch.min(normalized_fixed_chosen_rewards).detach()
        elif fixed_labeled_rewards.numel() > 0:
            threshold = torch.tensor(0.0, device=device)
        elif normalized_fixed_generated is not None:
            threshold = normalized_fixed_generated.mean().detach()
        else:
            threshold = torch.tensor(0.0, device=device)

        # Margin center on the student's scale: the least-likely labeled chosen response.
        if normalized_policy_chosen.numel() > 0:
            policy_threshold = torch.min(normalized_policy_chosen).detach()
        else:
            policy_threshold = torch.tensor(0.0, device=device)

        if normalized_generated_logps.numel() > 0:
            if normalized_fixed_generated is not None and normalized_fixed_generated.numel() == normalized_generated_logps.numel():
                decision_scores = normalized_fixed_generated
            else:  # fixed scorer unavailable: fall back to detached self-scores (no self-reinforcing grad)
                decision_scores = normalized_generated_logps.detach()
            is_positive = (decision_scores - threshold) > 0

            diff = self.beta * (normalized_generated_logps - policy_threshold)
            u_loss_greater = self.sspo_prior * (-F.logsigmoid(diff))
            u_loss_less_equal = (1 - self.sspo_prior) * (-F.logsigmoid(-diff))

            u_losses_tensor = torch.where(is_positive, u_loss_greater, u_loss_less_equal)
            final_u_loss = u_losses_tensor.mean()
        else:
            u_losses_tensor = torch.tensor([], device=device)
            final_u_loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        pn_loss_mean = pn_loss.mean() if pn_loss.numel() > 0 else torch.tensor(0.0, device=device, requires_grad=True)
        sspo_loss = current_gamma * pn_loss_mean + (1-current_gamma) * final_u_loss
        
        if reference_chosen_logps is not None and reference_rejected_logps is not None:
            orpo_loss = -F.logsigmoid(self.beta * (policy_chosen_logps_adjusted - policy_rejected_logps_adjusted))
        else:
            log_odds = (policy_chosen_logps - policy_rejected_logps) - (
                torch.log1p(-torch.exp(policy_chosen_logps)) - torch.log1p(-torch.exp(policy_rejected_logps))
            ) if policy_chosen_logps.numel() > 0 or policy_rejected_logps.numel() > 0 else torch.tensor(0.0, device=device, requires_grad=False)
            sft_loss = -policy_chosen_logps if policy_chosen_logps.numel() > 0 else torch.tensor(0.0, device=device, requires_grad=False)
            odds_ratio_loss = -F.logsigmoid(log_odds) if log_odds.numel() > 0 else torch.tensor(0.0, device=device, requires_grad=False)
            orpo_loss = sft_loss + self.beta * odds_ratio_loss
        
        # logger.info(f"Loss in GPU {torch.cuda.current_device()} = pn_loss: {pn_loss_mean:.4f}, final_u_loss: {final_u_loss:.4f}, sspo_loss: {sspo_loss:.4f}, current_gamma: {current_gamma:.4f}")
        return sspo_loss, pn_loss, orpo_loss, u_losses_tensor

    def compute_preference_loss(
        self,
        policy_chosen_logps: "torch.Tensor",
        policy_rejected_logps: "torch.Tensor",
        policy_unlabeled_logps: "torch.Tensor",
        fixed_reward_chosen_logps: Optional["torch.Tensor"],
        fixed_reward_rejected_logps: Optional["torch.Tensor"],
        reference_chosen_logps: Optional["torch.Tensor"],
        reference_rejected_logps: Optional["torch.Tensor"],
        reference_unlabeled_logps: Optional["torch.Tensor"] = None,
        fixed_generated_logps: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """
        Computes loss for preference learning.
        """
        device = self.accelerator.device

        if self.loss_type == "sspo":
            losses, simpo_losses, orpo_losses, unlabeled_losses = self.sspo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                policy_unlabeled_logps,
                fixed_reward_chosen_logps,
                fixed_reward_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                reference_unlabeled_logps,
                fixed_generated_logps
            )
            chosen_rewards = self.beta * policy_chosen_logps.to(device)
            rejected_rewards = self.beta * policy_rejected_logps.to(device)
            unlabeled_rewards = self.beta * policy_unlabeled_logps.to(device)
            
            return losses, simpo_losses, orpo_losses, unlabeled_losses, chosen_rewards, rejected_rewards, unlabeled_rewards
        elif not self.finetuning_args.use_ref_model:
            if self.loss_type == "orpo":
                losses = self.odds_ratio_loss(policy_chosen_logps, policy_rejected_logps)
            elif self.loss_type == "simpo":
                losses = self.simpo_loss(policy_chosen_logps, policy_rejected_logps)
            else:
                return losses, self.beta * chosen_rewards, self.beta * rejected_rewards
        else:
            losses, chosen_rewards, rejected_rewards = self.dpo_loss(
                policy_chosen_logps, policy_rejected_logps, reference_chosen_logps, reference_rejected_logps
            )
            
            return losses, chosen_rewards, rejected_rewards


    @override
    def concatenated_forward(
        self, model: "PreTrainedModel", batch: Dict[str, "torch.Tensor"]
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """
        Data distribution logic for SSPO training
        """
            
        if self.finetuning_args.use_ref_model:
            batch = nested_detach(batch, clone=True)
        
        num_chosen = batch['num_chosen'].item() if 'num_chosen' in batch else 0
        num_rejected = batch['num_rejected'].item() if 'num_rejected' in batch else 0
        num_unlabeled = batch['num_unlabeled'].item() if 'num_unlabeled' in batch else 0
        
        all_logits: "torch.Tensor" = model(**batch, return_dict=True, use_cache=False).logits.to(torch.float32)
        all_logps, valid_length = get_batch_logps(logits=all_logits, labels=batch["labels"])
        
        if self.loss_type in ["ipo", "orpo", "simpo", "sspo"]:
            all_logps = all_logps / valid_length
        
        device = all_logps.device
        split_sizes = [num_chosen, num_rejected, num_unlabeled]
        
        logps_list = torch.split(all_logps, split_sizes)
        logits_list = torch.split(all_logits, split_sizes)
        length_list = torch.split(valid_length, split_sizes)
        
        chosen_logps = logps_list[0].to(device) if num_chosen > 0 else torch.tensor([], device=device)
        rejected_logps = logps_list[1].to(device) if num_rejected > 0 else torch.tensor([], device=device)
        unlabeled_logps = logps_list[2].to(device) if num_unlabeled > 0 else torch.tensor([], device=device)

        chosen_logits = logits_list[0].to(device) if num_chosen > 0 else torch.tensor([], device=device)
        rejected_logits = logits_list[1].to(device) if num_rejected > 0 else torch.tensor([], device=device)
        unlabeled_logits = logits_list[2].to(device) if num_unlabeled > 0 else torch.tensor([], device=device)

        chosen_length = length_list[0].to(device) if num_chosen > 0 else torch.tensor([], device=device)

        if self.loss_type == "sspo":
            return (
                chosen_logps, rejected_logps, unlabeled_logps,
                chosen_logits, rejected_logits, unlabeled_logits,
                chosen_logps / chosen_length if num_chosen > 0 else torch.tensor([], device=device),
                rejected_logps / length_list[1].to(device) if num_rejected > 0 else torch.tensor([], device=device),
                unlabeled_logps / length_list[2].to(device) if num_unlabeled > 0 else torch.tensor([], device=device)
            )
        elif self.loss_type in ["ipo", "orpo", "simpo"]:
            return chosen_logps, rejected_logps, chosen_logits, rejected_logits, chosen_logps
        else:
            return (
                chosen_logps, rejected_logps, chosen_logits, rejected_logits,
                chosen_logps / chosen_length if num_chosen > 0 else torch.tensor([], device=device)
            )

    @override
    def compute_reference_log_probs(
        self, model: "PreTrainedModel", batch: Dict[str, "torch.Tensor"]
    ) -> Tuple[Optional["torch.Tensor"], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        """
        Computes log probabilities of the reference model.
        """
        if not self.finetuning_args.use_ref_model:
            return None, None, None

        if self.ref_model is None:
            ref_model = model
            ref_context = self.accelerator.unwrap_model(model).disable_adapter()
        else:
            ref_model = self.ref_model
            ref_context = nullcontext()

        with torch.no_grad(), ref_context:
            if self.loss_type == "sspo":
                reference_outputs = self.concatenated_forward(ref_model, batch)
                if len(reference_outputs) >= 9:
                    reference_chosen_logps, reference_rejected_logps, reference_unlabeled_logps = reference_outputs[:3]
                    return (reference_chosen_logps.to(model.device), 
                            reference_rejected_logps.to(model.device), 
                            reference_unlabeled_logps.to(model.device))
                else:
                    reference_chosen_logps, reference_rejected_logps = reference_outputs[:2]
                    return reference_chosen_logps.to(model.device), reference_rejected_logps.to(model.device), None
            else:
                reference_chosen_logps, reference_rejected_logps = self.concatenated_forward(ref_model, batch)[:2]
                return reference_chosen_logps.to(model.device), reference_rejected_logps.to(model.device), None

    @override
    def get_batch_loss_metrics(
        self,
        model: "PreTrainedModel",
        batch: Dict[str, "torch.Tensor"],
        train_eval: Literal["train", "eval"] = "train",
    ) -> Tuple["torch.Tensor", Dict[str, "torch.Tensor"]]:
        """
        Computes the DPO loss and other metrics for the given batch of inputs for train or test.
        """
        metrics = {}
        prefix = "eval_" if train_eval == "eval" else ""
        device = next(model.parameters()).device

        if self.loss_type == "sspo":
            if self.sspo_use_vllm and self._vllm is None:
                self._ensure_vllm(model)  # collective init: every rank must reach this together
            labeled_batch = self._get_labeled_batch(batch)
            has_data = (
                labeled_batch['num_chosen'].item() > 0 or labeled_batch['num_rejected'].item() > 0
            )

            if has_data:
                (policy_chosen_logps, policy_rejected_logps, policy_unlabeled_logps,
                policy_chosen_logits, policy_rejected_logits, policy_unlabeled_logits,
                policy_chosen_logps_avg, policy_rejected_logps_avg, policy_unlabeled_logps_avg,
                ) = self.concatenated_forward(model, labeled_batch)

                reference_chosen_logps, reference_rejected_logps, reference_unlabeled_logps = self.compute_reference_log_probs(model, labeled_batch)
                fixed_reward_chosen_logps, fixed_reward_rejected_logps = self._score_labeled_with_fixed_model(labeled_batch)
            else:
                # A micro-batch can contain zero labeled rows; a 0-row forward crashes attention reshapes.
                empty = torch.tensor([], device=device)
                policy_chosen_logps = policy_rejected_logps = policy_unlabeled_logps = empty
                policy_chosen_logits = policy_rejected_logits = policy_unlabeled_logits = empty
                policy_chosen_logps_avg = policy_rejected_logps_avg = policy_unlabeled_logps_avg = empty
                reference_chosen_logps = reference_rejected_logps = reference_unlabeled_logps = None
                fixed_reward_chosen_logps = fixed_reward_rejected_logps = empty
            unlabeled_path_start = time.perf_counter()
            generated_unlabeled_logps, generated_srkl_losses, fixed_generated_logps = self._generate_student_unlabeled_logps(model, batch)
            metrics[f"{prefix}sspo/unlabeled_path_seconds"] = time.perf_counter() - unlabeled_path_start
            metrics[f"{prefix}sspo/gen_seconds"] = self._last_gen_seconds

            losses, simpo_losses, orpo_losses, unlabeled_losses, chosen_rewards, rejected_rewards, unlabeled_rewards = self.compute_preference_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                generated_unlabeled_logps,
                fixed_reward_chosen_logps,
                fixed_reward_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                reference_unlabeled_logps,
                fixed_generated_logps
            )

            sft_loss = -generated_unlabeled_logps
            if self.ftx_gamma > 1e-6:
                losses = losses + self.ftx_gamma * sft_loss
            if self.sspo_srkl_coef > 0 and generated_srkl_losses.numel() > 0:
                losses = losses + self.sspo_srkl_coef * generated_srkl_losses.mean()
            # RPO-style NLL anchor on labeled chosen responses: bounds the likelihood
            # displacement that reference-free margin losses otherwise allow.
            if self.sspo_nll_coef > 0 and policy_chosen_logps.numel() > 0:
                nll_anchor = -policy_chosen_logps.mean()
                losses = losses + self.sspo_nll_coef * nll_anchor
                metrics[f"{prefix}sspo/nll_anchor"] = nll_anchor.item()
            if fixed_generated_logps is not None and fixed_generated_logps.numel() > 0:
                metrics[f"{prefix}sspo/fixed_gen_logps"] = fixed_generated_logps.mean().item()

            metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().item() if chosen_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().item() if rejected_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}rewards/unlabeled"] = unlabeled_rewards.mean().item() if unlabeled_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}fixed_rewards/chosen"] = fixed_reward_chosen_logps.mean().item() if fixed_reward_chosen_logps is not None and fixed_reward_chosen_logps.numel() > 0 else 0.0
            metrics[f"{prefix}fixed_rewards/rejected"] = fixed_reward_rejected_logps.mean().item() if fixed_reward_rejected_logps is not None and fixed_reward_rejected_logps.numel() > 0 else 0.0
            metrics[f"{prefix}rewards/accuracies"] = (chosen_rewards > rejected_rewards).float().mean().item() if chosen_rewards.numel() > 0 and rejected_rewards.numel() > 0 else 0.5
            metrics[f"{prefix}rewards/avg_margins"] = (chosen_rewards - rejected_rewards).mean().item() if chosen_rewards.numel() > 0 and rejected_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}logps/chosen"] = policy_chosen_logps.mean().item() if policy_chosen_logps.numel() > 0 else 0.0
            metrics[f"{prefix}logps/rejected"] = policy_rejected_logps.mean().item() if policy_rejected_logps.numel() > 0 else 0.0      
            metrics[f"{prefix}logps/unlabeled"] = policy_unlabeled_logps.mean().item() if policy_unlabeled_logps.numel() > 0 else 0.0
            metrics[f"{prefix}logps/generated_unlabeled"] = generated_unlabeled_logps.mean().item() if generated_unlabeled_logps.numel() > 0 else 0.0
            metrics[f"{prefix}logits/chosen"] = policy_chosen_logits.mean().item() if policy_chosen_logits.numel() > 0 else 0.0
            metrics[f"{prefix}logits/rejected"] = policy_rejected_logits.mean().item() if policy_rejected_logits.numel() > 0 else 0.0   
            metrics[f"{prefix}logits/unlabeled"] = policy_unlabeled_logits.mean().item() if policy_unlabeled_logits.numel() > 0 else 0.0
            metrics[f"{prefix}orpo_loss"] = orpo_losses.mean().item() if chosen_rewards.numel() > 0 and rejected_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}simpo_loss"] = simpo_losses.mean().item() if chosen_rewards.numel() > 0 and rejected_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}unlabeled_loss"] = unlabeled_losses.mean().item() if unlabeled_rewards.numel() > 0 else 0.0
            metrics[f"{prefix}sspo/srkl_loss"] = generated_srkl_losses.mean().item() if generated_srkl_losses.numel() > 0 else 0.0
            metrics[f"{prefix}sspo/srkl_coef"] = self.sspo_srkl_coef

            metrics[f"{prefix}sspo/gamma"] = self._current_gamma()

            if self.finetuning_args.use_ref_model:
                metrics[f"{prefix}dpo/policy_chosen_logps"] = policy_chosen_logps.mean().item() if policy_chosen_logps.numel() > 0 else 0.0
                metrics[f"{prefix}dpo/policy_rejected_logps"] = policy_rejected_logps.mean().item() if policy_rejected_logps.numel() > 0 else 0.0
                metrics[f"{prefix}dpo/reference_chosen_logps"] = reference_chosen_logps.mean().item() if reference_chosen_logps is not None and reference_chosen_logps.numel() > 0 else 0.0
                metrics[f"{prefix}dpo/reference_rejected_logps"] = reference_rejected_logps.mean().item() if reference_rejected_logps is not None and reference_rejected_logps.numel() > 0 else 0.0

            return losses, metrics

        else:
            (
                policy_chosen_logps,
                policy_rejected_logps,
                policy_chosen_logits,
                policy_rejected_logits,
                policy_chosen_logps_avg,
            ) = self.concatenated_forward(model, batch)

            reference_chosen_logps, reference_rejected_logps, _ = self.compute_reference_log_probs(model, batch)
            losses, chosen_rewards, rejected_rewards = self.compute_preference_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                torch.tensor([], device=device),
                None,
                None,
                reference_chosen_logps,
                reference_rejected_logps,
            )
            sft_loss = -policy_chosen_logps_avg
            if self.ftx_gamma > 1e-6:
                losses += self.ftx_gamma * sft_loss

            prefix = "eval_" if train_eval == "eval" else ""
            metrics[f"{prefix}rewards/chosen"] = chosen_rewards.mean().item()
            metrics[f"{prefix}rewards/rejected"] = rejected_rewards.mean().item()
            metrics[f"{prefix}rewards/accuracies"] = (chosen_rewards > rejected_rewards).float().mean().item()
            metrics[f"{prefix}rewards/margins"] = (chosen_rewards - rejected_rewards).mean().item()
            metrics[f"{prefix}logps/chosen"] = policy_chosen_logps.mean().item()
            metrics[f"{prefix}logps/rejected"] = policy_rejected_logps.mean().item()
            metrics[f"{prefix}logits/chosen"] = policy_chosen_logits.mean().item()
            metrics[f"{prefix}logits/rejected"] = policy_rejected_logits.mean().item()
            metrics[f"{prefix}logits/unlabeled"] = policy_unlabeled_logits.mean().item()
            if self.loss_type == "orpo":
                metrics[f"{prefix}sft_loss"] = sft_loss.mean().item()
                metrics[f"{prefix}odds_ratio_loss"] = ((losses - sft_loss) / self.beta).mean().item()

            return losses, metrics

    @override
    def compute_loss(
        self, model: "PreTrainedModel", inputs: Dict[str, "torch.Tensor"], return_outputs: bool = False, **kwargs
    ) -> Union["torch.Tensor", Tuple["torch.Tensor", List["torch.Tensor"]]]:
        r"""
        Subclass and override to accept extra kwargs.
        """
        return super().compute_loss(model, inputs, return_outputs)

    @override
    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        r"""
        Log `logs` on the various objects watching training, including stored metrics.
        """
        train_eval = "train" if "loss" in logs else "eval"
        key_list, metric_list = [], []
        for key, metrics in self._stored_metrics[train_eval].items():
            key_list.append(key)
            metric_list.append(torch.tensor(metrics, dtype=torch.float).to(self.accelerator.device).mean().item())

        del self._stored_metrics[train_eval]
        if len(metric_list) < 10:
            for i in range(10 - len(metric_list)):
                key_list.append(f"dummy_{i}")
                metric_list.append(0.0)

        metric_list = torch.tensor(metric_list, dtype=torch.float).to(self.accelerator.device)
        metric_list = self.accelerator.reduce(metric_list, "mean").tolist()
        for key, metric in zip(key_list, metric_list):
            if not key.startswith("dummy_"):
                logs[key] = metric

        return Trainer.log(self, logs, *args, **kwargs)
