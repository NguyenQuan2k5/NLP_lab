"""
LAB 09 — Mini Information Extraction Pipeline (Option A — News)
Pipeline: Raw text -> Fine-tuned NER (./ner_model) -> Entity Extraction -> Structured JSON
Evaluates entity-level Precision, Recall, F1 on 30 annotated news sentences.
"""

import json
import re
from collections import defaultdict
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForTokenClassification

TARGET_TYPE_MAP = {
    "PER": "PERSON",
    "ORG": "ORG",
    "LOC": "LOCATION",
}


class NewsInformationExtractor:
    """Extract PERSON, ORG, LOCATION entities from raw text or pre-tokenized words."""

    def __init__(self, model_dir="./ner_model"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    @staticmethod
    def simple_tokenize(text):
        """Split raw text into word-level tokens while keeping punctuation separate."""
        return re.findall(r"\w+(?:[-']\w+)*|[^\w\s]", text)

    def predict_word_tags(self, words):
        """Run NER model and map subword predictions back to word-level BIO tags."""
        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        word_ids = enc.word_ids(batch_index=0)

        with torch.no_grad():
            outputs = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )
        pred_ids = outputs.logits[0].argmax(dim=-1).cpu().tolist()

        # Strategy A decoding: take prediction of the first subword for each word_id
        word_tags = ["O"] * len(words)
        seen_words = set()
        for tok_idx, wid in enumerate(word_ids):
            if wid is not None and wid not in seen_words:
                word_tags[wid] = self.id2label[pred_ids[tok_idx]]
                seen_words.add(wid)
        return word_tags

    @staticmethod
    def decode_entities(words, bio_tags):
        """Convert BIO tags into a list of (mapped_type, entity_text, start, end)."""
        entities = []
        curr_type = None
        curr_start = None

        def flush(end_idx):
            if curr_type in TARGET_TYPE_MAP:
                mapped = TARGET_TYPE_MAP[curr_type]
                text = " ".join(words[curr_start:end_idx + 1])
                entities.append((mapped, text, curr_start, end_idx))

        for i, tag in enumerate(bio_tags):
            if tag == "O":
                if curr_type is not None:
                    flush(i - 1)
                    curr_type = None
                    curr_start = None
            elif tag.startswith("B-"):
                if curr_type is not None:
                    flush(i - 1)
                curr_type = tag[2:]
                curr_start = i
            elif tag.startswith("I-"):
                etype = tag[2:]
                if curr_type != etype:
                    if curr_type is not None:
                        flush(i - 1)
                    curr_type = etype
                    curr_start = i

        if curr_type is not None:
            flush(len(bio_tags) - 1)

        return entities

    def extract(self, text_or_words):
        """Extract structured JSON {PERSON: [...], ORG: [...], LOCATION: [...]}."""
        if isinstance(text_or_words, str):
            words = self.simple_tokenize(text_or_words)
        else:
            words = text_or_words

        tags = self.predict_word_tags(words)
        entities = self.decode_entities(words, tags)

        structured = {"PERSON": [], "ORG": [], "LOCATION": []}
        for etype, etext, _, _ in entities:
            if etext not in structured[etype]:
                structured[etype].append(etext)
        return structured, entities


def evaluate_ie_on_30_sentences(extractor):
    """Evaluate entity-level Precision, Recall, F1 on 30 annotated news sentences."""
    ds = load_dataset("eriktks/conll2003", revision="refs/convert/parquet", split="test")
    label_names = ds.features["ner_tags"].feature.names

    # Select 30 news sentences from CoNLL-2003 test set containing target entities
    eval_samples = []
    for ex in ds:
        tags = [label_names[i] for i in ex["ner_tags"]]
        if any(t[2:] in TARGET_TYPE_MAP for t in tags if t != "O"):
            eval_samples.append((ex["tokens"], tags))
        if len(eval_samples) == 30:
            break

    tp = fp = fn = 0
    per_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    sample_outputs = []

    for idx, (words, gold_tags) in enumerate(eval_samples):
        gold_ents = {
            (etype, start, end)
            for etype, _, start, end in extractor.decode_entities(words, gold_tags)
        }
        structured, pred_list = extractor.extract(words)
        pred_ents = {(etype, start, end) for etype, _, start, end in pred_list}

        tp_set = gold_ents & pred_ents
        fp_set = pred_ents - gold_ents
        fn_set = gold_ents - pred_ents

        tp += len(tp_set)
        fp += len(fp_set)
        fn += len(fn_set)

        for etype, _, _ in tp_set:
            per_type[etype]["tp"] += 1
        for etype, _, _ in fp_set:
            per_type[etype]["fp"] += 1
        for etype, _, _ in fn_set:
            per_type[etype]["fn"] += 1

        if idx < 5:
            sample_outputs.append({
                "sentence": " ".join(words),
                "extracted": structured,
            })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    print("\n=== IE Evaluation on 30 Gold-Annotated News Sentences (Entity-level) ===")
    print(f"Overall: Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f} (TP={tp}, FP={fp}, FN={fn})")

    type_summary = {}
    for etype in ["PERSON", "ORG", "LOCATION"]:
        c = per_type[etype]
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) > 0 else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        type_summary[etype] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": c["tp"] + c["fn"]}
        print(f"  {etype:8s} | P={p:.4f} | R={r:.4f} | F1={f:.4f} | Support={c['tp'] + c['fn']}")

    with open("ie_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "num_sentences": 30,
            "overall": {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn},
            "per_type": type_summary,
            "sample_outputs": sample_outputs,
        }, f, indent=2, ensure_ascii=False)


def main():
    extractor = NewsInformationExtractor("./ner_model")

    # Demo trên raw text
    demo_texts = [
        "Barack Obama visited Paris.",
        "Elon Musk founded SpaceX in California and later met officials in Washington.",
        "Google and Microsoft announced a partnership in London.",
    ]
    print("=== Demo Raw Text -> Structured JSON ===")
    for text in demo_texts:
        structured, _ = extractor.extract(text)
        print(f"Input : {text}")
        print(f"Output: {json.dumps(structured, ensure_ascii=False)}\n")

    # Đánh giá định lượng trên 30 câu có gold annotations
    evaluate_ie_on_30_sentences(extractor)


if __name__ == "__main__":
    main()
