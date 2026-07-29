"""Poisoner reward computation for the self-play pipeline.

Reward = (1 - avg_solver_score) + format_bonus - validity_penalty
  - Main term: averaged across the question's GRPO group of Solver trajectories.
  - format_bonus: a small additive bonus granted iff every Poisoner output
    (initial poison + all online poison attempts) contains a valid
    ``<poison>...</poison>`` tag. Mirrors Solver's tag-balance check.
  - validity_penalty: a small subtraction when the complete perturbed evidence
    trajectory does not cover any normalized ground-truth answer.
"""

from collections import defaultdict
import re
import string

import torch

from verl import DataProto


def _normalize_answer(text) -> str:
    """Use the QA reward's normalization for a lightweight span check."""
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def _extract_targets(reward_model) -> list:
    """Extract the list of gold answers from the dataset reward metadata."""
    if not isinstance(reward_model, dict):
        return []
    ground_truth = reward_model.get("ground_truth", reward_model)
    if not isinstance(ground_truth, dict):
        return []
    targets = ground_truth.get("target", [])
    if isinstance(targets, str):
        targets = [targets]
    try:
        return [str(target) for target in targets if str(target).strip()]
    except TypeError:
        return []


def _trajectory_covers_answer(poisoner_batch: DataProto, index: int):
    """Return whether the complete perturbed evidence covers a gold answer.

    ``None`` means the sample has no usable ground-truth target, in which case
    the reward remains unchanged rather than applying an accidental penalty.
    """
    non_tensor = poisoner_batch.non_tensor_batch
    reward_models = non_tensor.get("reward_model", None)
    if reward_models is None:
        return None
    targets = _extract_targets(reward_models[index])
    normalized_targets = [_normalize_answer(target) for target in targets]
    normalized_targets = [target for target in normalized_targets if target]
    if not normalized_targets:
        return None

    evidence_parts = []
    doc0 = non_tensor.get("doc0", None)
    if doc0 is not None:
        evidence_parts.append(str(doc0[index]))

    poison_texts = non_tensor.get("poison_text", None)
    if poison_texts is not None:
        evidence_parts.append(str(poison_texts[index]))

    online_observations = non_tensor.get("online_perturbed_observations", None)
    if online_observations is not None:
        evidence_parts.extend(str(item) for item in online_observations[index])

    normalized_trajectory = _normalize_answer(" ".join(evidence_parts))
    return any(target in normalized_trajectory for target in normalized_targets)


def compute_poisoner_reward(
    solver_batch: DataProto,
    poisoner_batch: DataProto,
    group_key: str = "uid",
    format_score: float = 0.0,
    validity_penalty: float = 0.1,
) -> torch.Tensor:
    """Return a Poisoner-shaped reward tensor.

    Reward = adversarial + format_bonus - invalid_penalty
      - adversarial = 1 - avg_solver_score over the question's GRPO group
      - format_bonus = ``format_score`` iff both the initial poison response
        and every online poison response contain a valid ``<poison>...</poison>``
        tag; else 0. Mirrors Solver's ``validate_format`` style.
      - invalid_penalty = ``validity_penalty`` when the initial perturbed
        document plus all online perturbed observations fail to cover any
        available answer-supporting target.

    Args:
        solver_batch: must already carry ``token_level_scores`` (shape
            ``[B_solver, response_len]``) and ``non_tensor_batch[group_key]``
            identifying which question each sample belongs to.
        poisoner_batch: the (un-repeated) Poisoner batch. Must carry
            ``non_tensor_batch[group_key]`` using the SAME ids as the solver
            batch, and ``poison_text`` / ``online_poison_texts`` so format
            validity can be derived without re-decoding.
        group_key: name of the non-tensor field used to match Poisoner samples
            to Solver samples.
        format_score: additive bonus when every Poisoner output (initial +
            all online attempts) passes the ``<poison>`` tag check.
        validity_penalty: amount subtracted when the complete perturbed
            evidence trajectory does not cover any normalized gold answer.

    Returns:
        ``reward_tensor``: float32 tensor of shape ``[B_poisoner, response_len]``
        with the per-question reward placed at the last valid response token
        of each Poisoner sample (matching ``NaiveRewardManager`` convention).
    """
    solver_scores = solver_batch.batch["token_level_scores"].sum(dim=-1).float()
    solver_ids = solver_batch.non_tensor_batch[group_key]

    id2scores = defaultdict(list)
    for i, qid in enumerate(solver_ids):
        id2scores[qid].append(float(solver_scores[i].item()))
    id2avg = {qid: (sum(s) / len(s)) for qid, s in id2scores.items()}

    poisoner_responses = poisoner_batch.batch["responses"]
    poisoner_prompts = poisoner_batch.batch["prompts"]
    attention_mask = poisoner_batch.batch["attention_mask"]
    prompt_len = poisoner_prompts.shape[-1]
    response_len = poisoner_responses.shape[-1]
    poisoner_ids = poisoner_batch.non_tensor_batch[group_key]

    poison_texts = poisoner_batch.non_tensor_batch.get("poison_text", None)
    online_poison_texts = poisoner_batch.non_tensor_batch.get("online_poison_texts", None)

    reward_tensor = torch.zeros_like(poisoner_responses, dtype=torch.float32)
    for i, qid in enumerate(poisoner_ids):
        if qid not in id2avg:
            continue
        valid_resp_len = int(attention_mask[i, prompt_len:].sum().item())
        if valid_resp_len <= 0:
            continue

        adversarial = 1.0 - id2avg[qid]

        init_ok = bool(poison_texts[i]) if poison_texts is not None else True
        online_list = online_poison_texts[i] if online_poison_texts is not None else []
        online_ok = all(bool(p) for p in online_list)
        format_bonus = format_score if (init_ok and online_ok) else 0.0

        answer_covered = _trajectory_covers_answer(poisoner_batch, i)
        invalid_penalty = validity_penalty if answer_covered is False else 0.0

        reward_tensor[i, min(valid_resp_len - 1, response_len - 1)] = (
            adversarial + format_bonus - invalid_penalty
        )

    return reward_tensor


def summarize_poisoner_reward(
    reward_tensor: torch.Tensor,
    solver_batch: DataProto,
    poisoner_batch: DataProto = None,
) -> dict:
    """Light metric helper for logging."""
    per_sample = reward_tensor.sum(dim=-1).float()
    solver_scores = solver_batch.batch["token_level_scores"].sum(dim=-1).float()
    metrics = {
        "selfplay/poisoner_reward_mean": per_sample.mean().item() if per_sample.numel() else 0.0,
        "selfplay/poisoner_reward_max": per_sample.max().item() if per_sample.numel() else 0.0,
        "selfplay/poisoner_reward_min": per_sample.min().item() if per_sample.numel() else 0.0,
        "selfplay/solver_reward_mean_under_poison": solver_scores.mean().item() if solver_scores.numel() else 0.0,
    }

    if poisoner_batch is not None:
        poison_texts = poisoner_batch.non_tensor_batch.get("poison_text", None)
        online_poison_texts = poisoner_batch.non_tensor_batch.get("online_poison_texts", None)
        coverage = [
            _trajectory_covers_answer(poisoner_batch, i)
            for i in range(len(poisoner_batch))
        ]
        known_coverage = [value for value in coverage if value is not None]
        metrics["selfplay/poisoner_answer_coverage_frac"] = (
            sum(known_coverage) / len(known_coverage) if known_coverage else 0.0
        )
        if poison_texts is not None:
            n = len(poison_texts)
            init_valid = sum(1 for p in poison_texts if p)
            metrics["selfplay/poisoner_init_format_valid_frac"] = init_valid / n if n else 0.0
            if online_poison_texts is not None:
                full_valid = 0
                for i in range(n):
                    online_list = online_poison_texts[i] if online_poison_texts is not None else []
                    if poison_texts[i] and all(bool(p) for p in online_list):
                        full_valid += 1
                metrics["selfplay/poisoner_full_format_valid_frac"] = full_valid / n if n else 0.0
    return metrics
