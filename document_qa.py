"""Mini Extractive Document QA System — LAB 10 (Section 27).

Loads the fine-tuned ExtractiveQAModel (or base model if checkpoint is absent),
handles long documents via sliding window tokenization, and extracts answer spans
directly from a provided context/document.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import torch
from transformers import AutoTokenizer

from qa_model import ExtractiveQAModel, decode_span_from_logits


class DocumentQA:
    """Extractive QA inference wrapper supporting sliding windows over long documents."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        checkpoint_path: str = "qa_checkpoint.pt",
        max_length: int = 384,
        stride: int = 128,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = ExtractiveQAModel(model_name)
        if os.path.exists(checkpoint_path):
            state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.checkpoint_loaded = True
        else:
            self.checkpoint_loaded = False
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length
        self.stride = stride

    def answer(self, question: str, context: str) -> Dict[str, object]:
        """Return best answer span, confidence score, and character offsets."""
        encoded = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )

        best_answer = ""
        best_score = -1e9
        best_char_span = (0, 0)

        num_windows = encoded["input_ids"].size(0)
        with torch.no_grad():
            for w_idx in range(num_windows):
                input_ids = encoded["input_ids"][w_idx : w_idx + 1].to(self.device)
                attention_mask = encoded["attention_mask"][w_idx : w_idx + 1].to(self.device)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                start_logits = outputs["start_logits"][0].cpu().numpy()
                end_logits = outputs["end_logits"][0].cpu().numpy()

                seq_ids = encoded.sequence_ids(w_idx)
                raw_offsets = encoded["offset_mapping"][w_idx].tolist()
                ctx_offsets = [
                    tuple(off) if seq_ids[k] == 1 else None
                    for k, off in enumerate(raw_offsets)
                ]

                text, score, st, et = decode_span_from_logits(
                    start_logits, end_logits, ctx_offsets, context
                )
                if score > best_score and text.strip():
                    best_score = score
                    best_answer = text
                    best_char_span = (ctx_offsets[st][0], ctx_offsets[et][1])

        return {
            "question": question,
            "answer": best_answer,
            "score": round(best_score, 4),
            "char_span": best_char_span,
            "num_windows": num_windows,
        }


DEMO_SAMPLES: List[Dict[str, str]] = [
    {
        "title": "Transformer Architecture (Wikipedia-style)",
        "context": (
            "The Transformer is a deep learning architecture introduced in 2017 by Vaswani et al. "
            "in the paper 'Attention Is All You Need'. Unlike recurrent neural networks (RNNs), "
            "Transformers process all tokens in parallel using self-attention mechanisms. "
            "BERT, released by Google in 2018, uses only the encoder stack of the Transformer "
            "and is pretrained using Masked Language Modeling (MLM) and Next Sentence Prediction (NSP)."
        ),
        "question": "Who introduced the Transformer architecture in 2017?",
    },
    {
        "title": "Transformer Architecture — Pretraining",
        "context": (
            "The Transformer is a deep learning architecture introduced in 2017 by Vaswani et al. "
            "in the paper 'Attention Is All You Need'. Unlike recurrent neural networks (RNNs), "
            "Transformers process all tokens in parallel using self-attention mechanisms. "
            "BERT, released by Google in 2018, uses only the encoder stack of the Transformer "
            "and is pretrained using Masked Language Modeling (MLM) and Next Sentence Prediction (NSP)."
        ),
        "question": "What objectives is BERT pretrained with?",
    },
    {
        "title": "Course Policy FAQ",
        "context": (
            "In Natural Language Processing (NLP) Lab 10, students fine-tune a pretrained Transformer "
            "for Extractive Question Answering on the SQuAD dataset. All deliverables must be submitted "
            "before 23:59 on November 25, 2026. Evaluation is measured using Exact Match (EM) and "
            "token-level F1 score."
        ),
        "question": "How is evaluation measured in Lab 10?",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Extractive Document QA System")
    parser.add_argument("--question", type=str, default=None, help="Question to answer")
    parser.add_argument("--context", type=str, default=None, help="Context passage")
    parser.add_argument("--checkpoint", type=str, default="qa_checkpoint.pt", help="Model checkpoint path")
    parser.add_argument("--interactive", action="store_true", help="Run interactive Q&A loop")
    args = parser.parse_args()

    qa = DocumentQA(checkpoint_path=args.checkpoint)
    print(f"Loaded DocumentQA (checkpoint_loaded={qa.checkpoint_loaded}, device={qa.device})")

    if args.question and args.context:
        res = qa.answer(args.question, args.context)
        print(f"\nQuestion : {res['question']}")
        print(f"Answer   : {res['answer']}")
        print(f"Char Span: {res['char_span']} | Score: {res['score']}")
        return

    if args.interactive:
        print("\n--- Interactive Document QA (type 'exit' to quit) ---")
        ctx = input("Paste context document:\n> ").strip()
        while True:
            q = input("\nQuestion: ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            res = qa.answer(q, ctx)
            print(f"Answer: {res['answer']} (span={res['char_span']}, score={res['score']})")
        return

    print("\n=== Running Built-in Document QA Demo ===")
    for i, item in enumerate(DEMO_SAMPLES, 1):
        res = qa.answer(item["question"], item["context"])
        print(f"\n[{i}] {item['title']}")
        print(f"    Q: {res['question']}")
        print(f"    A: {res['answer']}  (char_span={res['char_span']}, score={res['score']})")


if __name__ == "__main__":
    main()
