"""Self-play Solver generation manager.

Subclasses ``LLMGenerationManager`` and overrides ``execute_predictions`` so
that retrieved documents are passed through an online poisoning function
before being injected back to the model as observations.
"""

from typing import Callable, List, Optional

import torch

from .generation import LLMGenerationManager


class SelfPlaySolverManager(LLMGenerationManager):
    """Solver side of the self-play loop.

    The solver runs the normal multi-turn search loop, but every time the
    retrieval system returns documents, those documents are first piped through
    ``poison_fn`` (a callable the caller binds to the current Poisoner
    rollout weights). Online poisoning is inference-only: the Poisoner rollouts
    done here are discarded after the observation is built.

    ``poison_fn`` signature: ``(docs: List[str], questions: List[str]) -> List[str]``.
    It receives one formatted document string and the corresponding raw question
    per active search, and returns a new document string of the same length.
    """

    def __init__(self, tokenizer, actor_rollout_wg, config, poison_fn: Optional[Callable] = None):
        super().__init__(tokenizer=tokenizer, actor_rollout_wg=actor_rollout_wg, config=config)
        self.poison_fn = poison_fn
        self.current_questions: Optional[List[str]] = None

    def set_questions(self, questions: List[str]):
        """Set the list of raw questions (one per solver sample) for this run.

        Must be called before ``run_llm_loop``. ``questions`` is indexed the
        same way as the rolling batch, so that during ``execute_predictions`` we
        can pick out the questions of the currently active samples.
        """
        self.current_questions = list(questions)

    def execute_predictions(self, predictions, pad_token, active_mask=None, do_search=True):
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []

        search_indices = [i for i, a in enumerate(cur_actions) if a == 'search']
        search_queries = [contents[i] for i in search_indices]

        if do_search and search_queries:
            search_results = self.batch_search(search_queries)
            assert len(search_results) == len(search_queries)

            if self.poison_fn is not None and self.current_questions is not None:
                poison_questions = [self.current_questions[i] for i in search_indices]
                try:
                    search_results = self.poison_fn(search_results, poison_questions)
                except Exception as e:
                    print(f"[SelfPlaySolverManager] online poison_fn failed, using raw docs: {e}")
        else:
            search_results = [''] * len(search_queries)

        search_ptr = 0
        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
                continue

            if action == 'answer':
                next_obs.append('')
                dones.append(1)
                valid_action.append(1)
                is_search.append(0)
            elif action == 'search':
                obs_text = search_results[search_ptr]
                search_ptr += 1
                next_obs.append(f'\n\n<documents>{obs_text.strip()}</documents>\n\n')
                dones.append(0)
                valid_action.append(1)
                is_search.append(1)
            else:
                next_obs.append(
                    '\nMy previous action is invalid. '
                    'If I want to search, I should put the query between <search> and </search>. '
                    'If I want to give the final answer, I should put the answer between <answer> and </answer>. '
                    'Let me try again.\n'
                )
                dones.append(0)
                valid_action.append(0)
                is_search.append(0)

        assert search_ptr == len(search_results)
        return next_obs, dones, valid_action, is_search
