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
SPV reward scoring functions for retrieval-augmented QA tasks.
"""

import random
import re
import string
from collections import Counter

import torch


# ==================== Scoring Primitives ====================

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1_scores(prediction: str, ground_truths: list):
    final_metric = {"f1": 0, "precision": 0, "recall": 0}
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    for ground_truth in ground_truths:
        normalized_prediction = normalize_answer(prediction)
        normalized_ground_truth = normalize_answer(ground_truth)

        if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
            continue
        if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
            continue
        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        for k in ["f1", "precision", "recall"]:
            final_metric[k] = max(eval(k), final_metric[k])
    return final_metric["f1"]


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    for golden_answer in golden_answers:
        if normalize_answer(golden_answer) == normalized_prediction:
            return 1
    return 0


def cover_em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    for golden_answer in golden_answers:
        if normalize_answer(golden_answer) in normalized_prediction:
            return 1
    return 0


def validate_format(prompt, response):
    """Self-play solver format check.

    Rules:
      - <reasoning>, <verify>, <answer> must each appear at least once and be paired.
      - <search> is optional but must be paired if present.
      - <verify> count must equal <search> count + 1 (one verification for the
        initial doc0 provided in the prompt, plus one after every search).
    """
    if not response:
        return 0

    for tag in ('reasoning', 'verify', 'answer'):
        s = response.count(f'<{tag}>')
        e = response.count(f'</{tag}>')
        if s != e or s == 0:
            return 0

    search_start = response.count('<search>')
    search_end = response.count('</search>')
    if search_start != search_end:
        return 0

    verify_count = response.count('<verify>')
    if verify_count != search_start + 1:
        return 0

    return 1


# ==================== Extraction Utilities ====================

def extract_solution(responses_str):
    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, responses_str, re.DOTALL)
    matches = list(match)
    if len(matches) <= 0:
        return None
    return matches[-1].group(1).strip()


def extract_information(responses_str):
    """Extract and concatenate information from <documents> tags, skipping the first."""
    info_pattern = r'<documents>(.*?)</documents>'
    matches = re.findall(info_pattern, responses_str, re.DOTALL)
    if len(matches) <= 1:
        return None
    return ' '.join(matches[1:]).strip()


def extract_information_list(responses_str):
    """Extract information from <documents> tags as a list, skipping the first."""
    info_pattern = r'<documents>(.*?)</documents>'
    matches = re.findall(info_pattern, responses_str, re.DOTALL)
    if len(matches) <= 1:
        return None
    return matches[1:]


def extract_verify(responses_str):
    info_pattern = r'<verify>(.*?)</verify>'
    matches = re.findall(info_pattern, responses_str, re.DOTALL)
    if len(matches) == 0:
        return None
    return ' '.join(matches).strip()


# ==================== Metric Functions ====================

def compute_score_em(responses_str, ground_truth):
    answer = extract_solution(responses_str)
    if answer is None:
        return 0
    return em_check(answer, ground_truth['target'])


def compute_score_f1(responses_str, ground_truth):
    answer = extract_solution(responses_str)
    if answer is None:
        return 0
    return compute_f1_scores(answer, ground_truth['target'])


def compute_score_cem(responses_str, ground_truth):
    answer = extract_solution(responses_str)
    if answer is None:
        return 0
    return cover_em_check(answer, ground_truth['target'])


def compute_score_format(responses_str, ground_truth):
    return validate_format(responses_str, responses_str)


def compute_information_score_subem(responses_str, ground_truth):
    information = extract_information(responses_str)
    if information is None:
        return 0.0
    elif 'no' in ground_truth['target'] or 'yes' in ground_truth['target']:
        return 0.5
    return cover_em_check(information, ground_truth['target'])


def compute_information_reverse_rank(responses_str, ground_truth):
    doc_list = extract_information_list(responses_str)
    if doc_list is None:
        return 0.0
    elif 'no' in ground_truth['target'] or 'yes' in ground_truth['target']:
        return 0.5
    info_score = 0.0
    for idx, doc in enumerate(doc_list):
        if cover_em_check(doc, ground_truth['target']):
            info_score += 1 / float(idx + 1)
    return info_score


def compute_verification_score_subem(responses_str, ground_truth):
    verified_info = extract_verify(responses_str)
    if verified_info is None:
        return 0.0
    return cover_em_check(verified_info, ground_truth['target'])


def compute_reward(solution_str, responses_str, ground_truth,
                   format_score=0., score=1., refine_score=0.0,
                   do_print_frac=-1, score_func=em_check):
    """Core reward computation used by both the main reward and the NaiveRewardManager adapter."""
    answer = extract_solution(responses_str)
    do_print = random.randint(1, do_print_frac) == 1 if do_print_frac > 0 else False

    if do_print:
        print(f"--------------Begin Case--------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Solution string: {solution_str}")
        print(f"--------------End Case--------------")

    if answer is None:
        return 0
    else:
        answer_score = score_func(answer, ground_truth['target'])
        format_validity = validate_format(solution_str, responses_str)
        verification_subem = compute_verification_score_subem(responses_str, ground_truth)

        if answer_score > 0:
            return answer_score
        else:
            s = 0.0
            if format_validity:
                s += format_score
            if verification_subem > 0:
                s += refine_score
            return s


# ==================== LOG_FUNCS (for logging metrics) ====================

LOG_FUNCS = {
    'information_scores': compute_information_score_subem,
    'information_reverse_rank': compute_information_reverse_rank,
    'answer_em': compute_score_em,
    'answer_f1': compute_score_f1,
    'answer_cem': compute_score_cem,
    'verification_scores': compute_verification_score_subem,
    'format_scores': compute_score_format,
}


# ==================== NaiveRewardManager-compatible interface ====================

def compute_score(data_source, solution_str, ground_truth, extra_info=None,
                  format_score=0.0, refine_score=0.0, reward_style="em"):
    """
    Compute score compatible with v0.4's NaiveRewardManager interface.

    Returns a dict: {"score": main_reward, ...extra_metrics...}
    The "score" key is used as the main reward by NaiveRewardManager.
    All other keys are automatically propagated as reward_extra_info.
    """
    # solution_str here is the decoded response string
    responses_str = solution_str

    # Select scoring function based on reward_style
    if reward_style.lower() == 'em':
        score_func = em_check
    elif reward_style.lower() == 'f1':
        score_func = compute_f1_scores
    elif reward_style.lower() == 'cem':
        score_func = cover_em_check
    else:
        raise NotImplementedError(f"Unsupported reward_style: {reward_style}")

    # Main reward
    main_reward = compute_reward(
        solution_str=responses_str,
        responses_str=responses_str,
        ground_truth=ground_truth,
        format_score=format_score,
        refine_score=refine_score,
        score_func=score_func,
        do_print_frac=1024,
    )

    # Compute all auxiliary metrics
    result = {"score": float(main_reward)}
    for key, compute_fn in LOG_FUNCS.items():
        result[key] = float(compute_fn(responses_str=responses_str, ground_truth=ground_truth))

    return result


# ==================== Refine reward tensor (for refine_lambda) ====================

def compute_refine_reward_tensor(data, tokenizer):
    """
    Compute the per-token verification reward tensor for the batch.
    Used in fit() when refine_lambda > 0.

    For each sample, decodes the response, computes verification sub-EM score,
    and places the score at the last valid response token position.

    Args:
        data: DataProto containing batch data
        tokenizer: tokenizer for decoding

    Returns:
        torch.Tensor: reward tensor with same shape as data.batch['responses']
    """
    reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

    for i in range(len(data)):
        data_item = data[i]

        prompt_ids = data_item.batch['prompts']
        prompt_length = prompt_ids.shape[-1]

        response_ids = data_item.batch['responses']
        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]

        responses_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
        ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

        score = compute_verification_score_subem(responses_str=responses_str, ground_truth=ground_truth)
        reward_tensor[i, valid_response_length - 1] = score

    return reward_tensor
