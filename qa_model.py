"""Extractive QA model, keyword-overlap baseline, alignment, and SQuAD metrics."""

from __future__ import annotations

import collections
import re
import string
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class ExtractiveQAModel(nn.Module):
    """Pretrained Transformer backbone with a 2-output (start/end) span prediction head."""

    def __init__(self, model_name: str = "distilbert-base-uncased") -> None:
        super().__init__()
        self.model_name = model_name
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
        self.qa_outputs = nn.Linear(self.config.hidden_size, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and "distilbert" not in self.model_name.lower():
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.backbone(**kwargs)
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)
        logits = self.qa_outputs(sequence_output)  # (batch, seq_len, 2)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        result: Dict[str, torch.Tensor] = {
            "start_logits": start_logits,
            "end_logits": end_logits,
        }

        if start_positions is not None and end_positions is not None:
            ignored_index = start_logits.size(1)
            start_pos = start_positions.clamp(0, ignored_index)
            end_pos = end_positions.clamp(0, ignored_index)
            loss_fct = nn.CrossEntropyLoss(ignore_index=ignored_index)
            start_loss = loss_fct(start_logits, start_pos)
            end_loss = loss_fct(end_logits, end_pos)
            result["loss"] = (start_loss + end_loss) / 2.0

        return result


class KeywordOverlapBaseline:
    """Simple heuristic baseline: finds the context sentence with highest keyword overlap
    with the question, then extracts the most salient non-question span in that sentence.
    """

    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
        "did", "do", "does", "has", "have", "had", "can", "could", "will", "would",
        "and", "or", "but", "if", "it", "its", "this", "that", "these", "those",
    }

    @classmethod
    def _keywords(cls, text: str) -> set[str]:
        tokens = re.findall(r"\w+", text.lower())
        return {t for t in tokens if t not in cls.STOPWORDS}

    def predict(self, question: str, context: str) -> str:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
        if not sentences:
            return ""

        q_kw = self._keywords(question)
        best_sent = sentences[0]
        best_score = -1
        for sent in sentences:
            s_kw = self._keywords(sent)
            overlap = len(q_kw & s_kw)
            if overlap > best_score:
                best_score = overlap
                best_sent = sent

        # Extract contiguous non-question-keyword span (up to 6 words) as candidate answer
        words = best_sent.rstrip(".!?").split()
        q_lower = {w.lower().strip(string.punctuation) for w in question.split()}
        candidate_chunks: List[List[str]] = []
        cur: List[str] = []
        for w in words:
            w_clean = w.lower().strip(string.punctuation)
            if w_clean not in q_lower and w_clean not in self.STOPWORDS:
                cur.append(w)
            else:
                if cur:
                    candidate_chunks.append(cur)
                    cur = []
        if cur:
            candidate_chunks.append(cur)

        if candidate_chunks:
            best_chunk = max(candidate_chunks, key=len)
            return " ".join(best_chunk[:6]).strip(string.punctuation + " ")
        return best_sent.rstrip(".!?")


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace (SQuAD standard)."""
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_exact_match(prediction: str, ground_truth: str) -> int:
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_same = sum(common.values())
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def evaluate_predictions(
    predictions: Sequence[str],
    references: Sequence[Sequence[str] | str],
) -> Dict[str, float]:
    """Compute average Exact Match (EM) and token-level F1 (in percentage 0-100)."""
    em_total = 0.0
    f1_total = 0.0
    n = len(predictions)
    for pred, refs in zip(predictions, references):
        gold_list = [refs] if isinstance(refs, str) else list(refs)
        em_total += max(compute_exact_match(pred, g) for g in gold_list)
        f1_total += max(compute_f1(pred, g) for g in gold_list)
    return {
        "em": 100.0 * em_total / max(n, 1),
        "f1": 100.0 * f1_total / max(n, 1),
    }


def align_answer_to_tokens(
    offsets: Sequence[Tuple[int, int]],
    sequence_ids: Sequence[Optional[int]],
    answer_start: int,
    answer_end: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Map character-level span [answer_start, answer_end) to token-level (start, end)."""
    token_start_index = 0
    while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != 1:
        token_start_index += 1

    token_end_index = len(sequence_ids) - 1
    while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
        token_end_index -= 1

    if token_start_index > token_end_index:
        return None, None

    if not (offsets[token_start_index][0] <= answer_start and offsets[token_end_index][1] >= answer_end):
        return None, None

    while token_start_index <= token_end_index and offsets[token_start_index][0] <= answer_start:
        token_start_index += 1
    start_token = token_start_index - 1

    while token_end_index >= token_start_index - 1 and offsets[token_end_index][1] >= answer_end:
        token_end_index -= 1
    end_token = token_end_index + 1

    return start_token, end_token


def decode_span_from_logits(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    offsets: Sequence[Optional[Tuple[int, int]]],
    context: str,
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> Tuple[str, float, int, int]:
    """Decode the highest-scoring valid span from a single feature's logits."""
    start_indexes = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
    end_indexes = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()

    best_score = -1e9
    best_text = ""
    best_start = 0
    best_end = 0

    for start_index in start_indexes:
        for end_index in end_indexes:
            if start_index >= len(offsets) or end_index >= len(offsets):
                continue
            if offsets[start_index] is None or offsets[end_index] is None:
                continue
            if end_index < start_index or (end_index - start_index + 1) > max_answer_length:
                continue
            score = float(start_logits[start_index] + end_logits[end_index])
            if score > best_score:
                best_score = score
                char_start = offsets[start_index][0]
                char_end = offsets[end_index][1]
                best_text = context[char_start:char_end]
                best_start = start_index
                best_end = end_index

    return best_text, best_score, best_start, best_end
