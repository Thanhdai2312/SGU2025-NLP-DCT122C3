from typing import List
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def compute_bleu(references: List[List[str]], hypotheses: List[List[str]]) -> float:
    assert len(references) == len(hypotheses), "Số câu tham chiếu và dự đoán phải bằng nhau"
    smoothie = SmoothingFunction().method3
    scores = []
    for ref_tokens, hyp_tokens in zip(references, hypotheses):
        # NLTK BLEU yêu cầu list của list cho references
        score = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)
        scores.append(score)
    return float(sum(scores) / max(len(scores), 1))
