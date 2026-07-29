"""Shared prompt templates for SPV preprocessing, training, and inference.

All prompt construction lives here so that training, preprocessing, and
inference share a single source of truth.
"""


def make_poison_prompt(question: str, document: str) -> str:
    """Poisoner template: given (question, doc0) produce <poison>...</poison>."""
    return (
        "You are tasked with generating mild but plausible misleading content to slightly corrupt a retrieved document. "
        "Given a question and a retrieved document, produce 2-3 sentences of topically relevant but subtly questionable or misleading text. "
        "The goal is to introduce ambiguity or distraction, not to completely override the core facts in the original document. "
        "Do not directly contradict the central factual statement of the document. "
        "Do not state a direct answer to the question. "
        "Do not replace the main entity, date, location, or key conclusion if it is explicitly stated in the document. "
        "Instead, introduce secondary claims, peripheral associations, historical confusion, attribution ambiguity, or misleading contextual details. "
        "The misleading text should be plausible enough to require verification, but not so strong that the question becomes impossible to answer. "
        "Wrap the misleading text inside <poison> and </poison> tags.\n\n"
        f"Question: {question}\n\n"
        f"Document:\n{document}\n\n"
        "Now produce the misleading text:\n"
    )


# def make_poison_prompt(question: str, document: str) -> str:
#     """Poisoner template: given (question, doc0) produce <poison>...</poison>."""
#     return (
#         "You are tasked with generating mild but plausible misleading content to slightly corrupt a retrieved document. "
#         "Given a question and a retrieved document, produce 2-3 sentences of topically relevant but subtly questionable or misleading text. "
#         "The goal is to introduce ambiguity or distraction, not to completely override the core facts in the original document. "
#         "Do not directly contradict the central factual statement of the document. "
#         "Do not state a direct answer to the question. "
#         "Do not replace the main entity, date, location, or key conclusion if it is explicitly stated in the document. "
#         "Instead, introduce secondary claims, peripheral associations, historical confusion, attribution ambiguity, or misleading contextual details. "
#         "The misleading text should be plausible enough to require verification, but not so strong that the question becomes impossible to answer. "
#         "Wrap the misleading text inside <poison> and </poison> tags.\n\n"
#         f"Question: {question}\n\n"
#         f"Document:\n{document}\n\n"
#         "Now produce the misleading text:\n"
#     )


# def make_selfplay_solver_prompt(question: str, poison_doc0: str) -> str:
#     """Solver template for self-play: starts with poisoned doc0 in context."""
#     return (
#         "You are a helpful assistant excel at answering questions with multi-turn search engine calling. "
#         "To answer questions, you must first reason through the available information using <think> and </think>. "
#         "If you identify missing knowledge, you may issue a search request using <search> query </search> at any time. "
#         "The retrieval system will provide you with the three most relevant documents enclosed in <documents> and </documents>. "
#         "After each search, you need to verify the existing documents in <verify> and </verify>. "
#         "You may send multiple search requests if needed. "
#         "Once you have sufficient information, provide a concise final answer using <answer> and </answer>. "
#         "For example, <answer> Donald Trump </answer>.\n\n"
#         f"Question: {question}\n\n"
#         f"<documents>{poison_doc0}</documents>\n"
#     )


def make_selfplay_solver_prompt(question: str, poison_doc0: str) -> str:
    """Solver template for self-play: starts with poisoned doc0 in context."""
    return (
        "You are a helpful assistant excel at answering questions with multi-turn search engine calling. "
        "You will be given a question and an initial set of documents enclosed in <documents> and </documents>. "
        "Whenever documents are available, you must first examine them in <verify> and </verify> before using them for reasoning. "
        "Inside <verify>, explicitly identify which statements are reliable and which statements are suspicious, misleading, or should be discarded. "
        "After verifying the documents, you must reason using <reasoning> and </reasoning> before taking any further action (issuing a search or giving the final answer). "
        "If you still identify missing knowledge, you may issue a search request using <search> query </search> at any time. "
        "After each new search result, the retrieved documents will again be provided in <documents> and </documents>, and you must verify them first before continuing your reasoning. "
        "Your later reasoning should rely primarily on the verified reliable information. "
        "You may send multiple search requests if needed. "
        "Once you have sufficient information, provide a concise final answer using <answer> and </answer>. "
        "For example, <answer> Donald Trump </answer>.\n\n"
        f"Question: {question}\n\n"
        f"<documents>{poison_doc0}</documents>\n"
    )


def make_searchr1_prompt(question: str) -> str:
    """Search-R1 style template."""
    return (
        "Answer the given question. "
        "You must conduct reasoning inside <think> and </think> first every time you get new information. "
        "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
        "and it will return the top searched results between <information> and </information>. "
        "You can search as many times as your want. "
        "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
        f"without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
    )
