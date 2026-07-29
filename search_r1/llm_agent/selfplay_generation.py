"""Self-play dual-role generation pipeline.

Orchestrates a Poisoner + Solver self-play step where a single actor plays
both roles:

* **Poisoner** takes (question, doc0) and emits misleading text wrapped in
  ``<poison>...</poison>``. This produces a trainable trajectory.
* **Solver** runs the multi-turn search loop, but starts
  from a context that already contains the poisoned doc0, and every mid-loop
  retrieval is passed back through the Poisoner (inference-only) before being
  injected as observation.

This module hands back two ``DataProto`` objects -- one per role -- which the
trainer then feeds through separate log-prob, advantage, and update passes.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from verl import DataProto

from .generation import GenerationConfig, LLMGenerationManager
from .selfplay_solver import SelfPlaySolverManager
from .templates import make_poison_prompt, make_selfplay_solver_prompt
from .tensor_helper import TensorConfig, TensorHelper


POISON_TAG_PATTERN = re.compile(r'<poison>(.*?)</poison>', re.DOTALL)


@dataclass
class SelfPlayConfig:
    """Config for the self-play pipeline.

    Mirrors the fields of ``GenerationConfig`` (max_turns, lengths, gpu count,
    retrieval endpoint) and adds Poisoner-specific knobs.
    """
    # Shared / Solver side (matches GenerationConfig)
    max_turns: int
    max_start_length: int
    max_prompt_length: int
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    search_url: Optional[str] = None
    topk: int = 3
    no_think_rl: bool = False

    # Poisoner-specific
    poison_max_response_length: int = 256
    poison_template_name: str = "poison"
    solver_template_name: str = "selfplay_solver"
    online_poison_during_search: bool = True



# Aliases kept short for call sites below.
_apply_poison_template = make_poison_prompt
_apply_solver_template = make_selfplay_solver_prompt


class SelfPlayGenerationManager:
    """Pipeline orchestrator for one self-play step.

    Usage inside the trainer:

        selfplay_manager = SelfPlayGenerationManager(tokenizer, actor_rollout_wg, config)
        poisoner_out, solver_out = selfplay_manager.run_selfplay_pipeline(
            questions=..., doc0_texts=...
        )
    """

    def __init__(self, tokenizer, actor_rollout_wg, config: SelfPlayConfig):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config

        # Solver uses a standard GenerationConfig derived from SelfPlayConfig.
        solver_gen_config = GenerationConfig(
            max_turns=config.max_turns,
            max_start_length=config.max_start_length,
            max_prompt_length=config.max_prompt_length,
            max_response_length=config.max_response_length,
            max_obs_length=config.max_obs_length,
            num_gpus=config.num_gpus,
            no_think_rl=config.no_think_rl,
            search_url=config.search_url,
            topk=config.topk,
        )
        self.solver_manager = SelfPlaySolverManager(
            tokenizer=tokenizer,
            actor_rollout_wg=actor_rollout_wg,
            config=solver_gen_config,
            poison_fn=self._poison_documents_online if config.online_poison_during_search else None,
        )

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length,
        ))

        # Per-question bucket of online-poison snippets produced inside the
        # Solver's search loop. Reset at the start of every pipeline run.
        # Key: raw question string. Value: list of poison snippets (possibly
        # multiple per question when solver_n>1 or multiple search turns).
        self._online_poison_log: Dict[str, List[str]] = defaultdict(list)
        # Keep the complete perturbed observations as well, so the
        # Perturbator validity reward can check whether the full evidence
        # trajectory still covers an answer-supporting span.
        self._online_perturbed_observation_log: Dict[str, List[str]] = defaultdict(list)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run_selfplay_pipeline(
        self,
        questions: List[str],
        doc0_texts: List[str],
        solver_n: int = 1,
    ) -> Tuple[DataProto, DataProto, List[str], List[List[str]], List[List[str]]]:
        """Run Steps 1-5 of the self-play pipeline.

        Args:
            questions: raw question strings, one per unique prompt (length N).
            doc0_texts: top-1 retrieved document per question (length N).
            solver_n: how many Solver trajectories to sample per poisoned
                context. The Solver batch produced has size ``N * solver_n``,
                interleaved by question. The Poisoner batch has size ``N``.

        Returns:
            ``(poisoner_output, solver_output, poison_texts,
            online_poison_texts, online_perturbed_observations)``:

            * ``poisoner_output`` -- DataProto with standard single-turn
              rollout fields (prompts, responses, input_ids, attention_mask,
              position_ids). Size ``N``.
            * ``solver_output`` -- multi-turn rollout DataProto from
              ``LLMGenerationManager.run_llm_loop`` (includes ``info_mask``).
              Size ``N * solver_n``.
            * ``poison_texts`` -- the extracted initial-poison snippet per
              question (length ``N``), kept around for logging / debugging.
            * ``online_poison_texts`` -- per-question list (length ``N``) of
              online-poisoning snippets produced inside the Solver loop.
              Each element is a ``List[str]`` containing all online-poison
              snippets emitted for that question across its ``solver_n``
              trajectories and multiple search turns.
            * ``online_perturbed_observations`` -- per-question list of the
              complete retrieved observations after additive perturbation.
              These are retained for the answer-evidence validity check.
        """
        assert len(questions) == len(doc0_texts)

        # Reset online-poison bucket before a new pipeline run
        self._online_poison_log = defaultdict(list)
        self._online_perturbed_observation_log = defaultdict(list)

        # Step 1-2: Poisoner pass (trainable)
        poisoner_batch = self._build_poisoner_batch(questions, doc0_texts)
        poisoner_output = self._run_poisoner(poisoner_batch)

        # Extract poison text and compose poison_doc0
        poison_texts = self._extract_poison_texts(poisoner_output)
        poisoned_doc0 = [
            f"{doc}\n{poison}".strip() if poison else doc
            for doc, poison in zip(doc0_texts, poison_texts)
        ]

        # Duplicate each (question, poisoned_doc0) solver_n times so each
        # question generates a GRPO group of ``solver_n`` solver trajectories
        # sharing the same starting context.
        solver_questions = [q for q in questions for _ in range(solver_n)]
        solver_contexts = [d for d in poisoned_doc0 for _ in range(solver_n)]

        # Step 3-5: Solver pass (multi-turn, with online poisoning)
        solver_batch = self._build_solver_batch(solver_questions, solver_contexts)
        solver_initial_input_ids = solver_batch.batch['input_ids']
        self.solver_manager.set_questions(solver_questions)
        solver_output = self.solver_manager.run_llm_loop(
            gen_batch=solver_batch,
            initial_input_ids=solver_initial_input_ids,
        )

        # Flatten per-question online-poison bucket into a list aligned with
        # ``questions`` (same order and length). Questions that never triggered
        # online poisoning get an empty list.
        online_poison_texts = [list(self._online_poison_log.get(q, [])) for q in questions]
        online_perturbed_observations = [
            list(self._online_perturbed_observation_log.get(q, [])) for q in questions
        ]

        return (
            poisoner_output,
            solver_output,
            poison_texts,
            online_poison_texts,
            online_perturbed_observations,
        )

    # ------------------------------------------------------------------
    # Poisoner batch construction
    # ------------------------------------------------------------------
    def _build_poisoner_batch(self, questions: List[str], doc0_texts: List[str]) -> DataProto:
        prompts = [_apply_poison_template(q, d) for q, d in zip(questions, doc0_texts)]
        ## 写入txt文件查看
        # with open("poison.txt", "w") as f:
        #     f.write(prompts[0])
        return self._pad_left_batch(prompts, self.config.max_prompt_length)

    def _pad_left_batch(self, prompts: List[str], max_len: int) -> DataProto:
        """Tokenize and left-pad a list of prompts to form a generation batch."""
        pad_id = self.tokenizer.pad_token_id
        encodings = self.tokenizer(
            prompts,
            add_special_tokens=False,
            return_tensors=None,
            padding=False,
            truncation=True,
            max_length=max_len,
        )
        input_ids_list = encodings['input_ids']

        batch_size = len(input_ids_list)
        # Left-pad to the longest sequence in the batch (not to max_len, keeps
        # the generation kernel happy without wasting compute on global pad).
        seq_len = max(len(ids) for ids in input_ids_list) if input_ids_list else 1
        seq_len = min(seq_len, max_len)

        input_ids = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
        for i, ids in enumerate(input_ids_list):
            ids = ids[-seq_len:]
            L = len(ids)
            input_ids[i, -L:] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, -L:] = 1

        position_ids = self.tensor_fn.create_position_ids(attention_mask)
        return DataProto.from_dict({
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'position_ids': position_ids,
        })

    # ------------------------------------------------------------------
    # Poisoner generation (single-turn trainable trajectory)
    # ------------------------------------------------------------------
    def _run_poisoner(self, poisoner_batch: DataProto) -> DataProto:
        """Single-turn generation. Returns the full rollout DataProto."""
        for k in poisoner_batch.batch.keys():
            poisoner_batch.batch[k] = poisoner_batch.batch[k].long()
        return self._generate_with_gpu_padding(poisoner_batch)

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """Same GPU-divisibility padding as LLMGenerationManager but standalone."""
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)

        padding_size = num_gpus - remainder
        padded_batch = {}
        for k, v in active_batch.batch.items():
            pad = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad], dim=0)

        padded = DataProto.from_dict(padded_batch)
        for k in padded.batch.keys():
            padded.batch[k] = padded.batch[k].long()

        padded_out = self.actor_rollout_wg.generate_sequences(padded)

        trimmed = {k: v[:-padding_size] for k, v in padded_out.batch.items()}
        if hasattr(padded_out, 'meta_info') and padded_out.meta_info:
            trimmed_meta = {}
            for k, v in padded_out.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_out.meta_info = trimmed_meta
        padded_out.batch = trimmed
        return padded_out

    # ------------------------------------------------------------------
    # Poisoner response parsing
    # ------------------------------------------------------------------
    def _extract_poison_texts(self, poisoner_output: DataProto) -> List[str]:
        responses_ids = poisoner_output.batch['responses']
        decoded = self.tokenizer.batch_decode(responses_ids, skip_special_tokens=True)
        poison_texts = []
        for text in decoded:
            m = POISON_TAG_PATTERN.search(text)
            poison_texts.append(m.group(1).strip() if m else '')
        return poison_texts

    # ------------------------------------------------------------------
    # Solver batch construction
    # ------------------------------------------------------------------
    def _build_solver_batch(self, questions: List[str], poisoned_doc0: List[str]) -> DataProto:
        prompts = [_apply_solver_template(q, d) for q, d in zip(questions, poisoned_doc0)]
        ## 写入txt文件查看
        # with open("solver.txt", "w") as f:
        #     f.write(prompts[0])
        return self._pad_left_batch(prompts, self.config.max_prompt_length)

    # ------------------------------------------------------------------
    # Online poisoning (inference-only, used during Solver loop)
    # ------------------------------------------------------------------
    def _poison_documents_online(self, docs: List[str], questions: List[str]) -> List[str]:
        """Called from ``SelfPlaySolverManager.execute_predictions``.

        For every active search step we build a fresh Poisoner prompt from
        (question, formatted_documents), generate a short response with the
        same actor, extract the ``<poison>...</poison>`` text, and append it
        to the returned documents. Pure inference -- these rollouts are
        discarded, not used for training (V1 design).
        """
        if not docs:
            return docs
        poisoner_batch = self._build_poisoner_batch(questions, docs)
        poisoner_output = self._run_poisoner(poisoner_batch)
        poison_texts = self._extract_poison_texts(poisoner_output)

        # Accumulate per-question online poison snippets for downstream use.
        # Empty snippets (malformed / missing <poison> tag) are also appended
        # so the reward function can tell "no online attempt" from "attempt
        # failed format check".
        for q, p in zip(questions, poison_texts):
            self._online_poison_log[q].append(p)

        perturbed_docs = [
            f"{d}\n{p}".strip() if p else d
            for d, p in zip(docs, poison_texts)
        ]
        for q, d in zip(questions, perturbed_docs):
            self._online_perturbed_observation_log[q].append(d)

        return perturbed_docs
