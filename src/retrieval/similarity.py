import re


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def lexical_overlap_score(query: str, text: str) -> float:
    q_tokens = tokenize(query)
    t_tokens = tokenize(text)
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)