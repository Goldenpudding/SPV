from search_r1.llm_agent.templates import (
    make_poison_prompt,
    make_searchr1_prompt,
    make_selfplay_solver_prompt,
)


def make_prefix(dp, template_type):
    question = dp['question']
    if template_type == 'searchr1':
        prefix = make_searchr1_prompt(question)
    elif template_type == 'poison':
        document = dp.get('doc0', '')
        prefix = make_poison_prompt(question, document)
    elif template_type == 'selfplay_solver':
        poisoned_context = dp.get('poison_doc0') or dp.get('doc0', '')
        prefix = make_selfplay_solver_prompt(question, poisoned_context)
    else:
        raise NotImplementedError
    return prefix
