"""
LAB 09 — Baseline NER Model (Token Features + Logistic Regression)
Evaluates on CoNLL-2003 test split at both entity-level and token-level.
"""

import json
import time
from collections import defaultdict
from datasets import load_dataset
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

LABEL_NAMES = [
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC"
]


def extract_token_features(tokens, idx):
    """Extract lexical and local context features for token at `idx`."""
    word = tokens[idx]
    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.isdigit": word.isdigit(),
        "word.has_hyphen": "-" in word,
        "word.prefix2": word[:2].lower(),
        "word.prefix3": word[:3].lower(),
        "word.suffix2": word[-2:].lower(),
        "word.suffix3": word[-3:].lower(),
        "word.len": len(word),
    }

    if idx > 0:
        prev_w = tokens[idx - 1]
        features.update({
            "-1:word.lower": prev_w.lower(),
            "-1:word.istitle": prev_w.istitle(),
            "-1:word.isupper": prev_w.isupper(),
        })
    else:
        features["BOS"] = True

    if idx < len(tokens) - 1:
        next_w = tokens[idx + 1]
        features.update({
            "+1:word.lower": next_w.lower(),
            "+1:word.istitle": next_w.istitle(),
            "+1:word.isupper": next_w.isupper(),
        })
    else:
        features["EOS"] = True

    return features


def dataset_to_features(split):
    X, y = [], []
    for ex in split:
        tokens = ex["tokens"]
        tags = ex["ner_tags"]
        for i in range(len(tokens)):
            X.append(extract_token_features(tokens, i))
            y.append(tags[i])
    return X, y


def extract_entities(tag_seq):
    """
    Extract entity spans as a set of (entity_type, start_idx, end_idx) from BIO tags.
    Handles stray I-X tags as starting a new entity of type X.
    """
    entities = set()
    curr_type = None
    curr_start = None

    for i, tag in enumerate(tag_seq):
        if tag == "O":
            if curr_type is not None:
                entities.add((curr_type, curr_start, i - 1))
                curr_type = None
                curr_start = None
        elif tag.startswith("B-"):
            if curr_type is not None:
                entities.add((curr_type, curr_start, i - 1))
            curr_type = tag[2:]
            curr_start = i
        elif tag.startswith("I-"):
            etype = tag[2:]
            if curr_type != etype:
                if curr_type is not None:
                    entities.add((curr_type, curr_start, i - 1))
                curr_type = etype
                curr_start = i

    if curr_type is not None:
        entities.add((curr_type, curr_start, len(tag_seq) - 1))

    return entities


def compute_entity_metrics(gold_seqs, pred_seqs):
    """Compute micro Precision, Recall, F1 at entity level (exact span + type)."""
    tp = fp = fn = 0
    per_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for g_seq, p_seq in zip(gold_seqs, pred_seqs):
        g_ents = extract_entities(g_seq)
        p_ents = extract_entities(p_seq)

        tp_ents = g_ents & p_ents
        fp_ents = p_ents - g_ents
        fn_ents = g_ents - p_ents

        tp += len(tp_ents)
        fp += len(fp_ents)
        fn += len(fn_ents)

        for etype, _, _ in tp_ents:
            per_type[etype]["tp"] += 1
        for etype, _, _ in fp_ents:
            per_type[etype]["fp"] += 1
        for etype, _, _ in fn_ents:
            per_type[etype]["fn"] += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    type_metrics = {}
    for etype in ["PER", "ORG", "LOC", "MISC"]:
        c = per_type[etype]
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) > 0 else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        type_metrics[etype] = {
            "precision": p,
            "recall": r,
            "f1": f,
            "support": c["tp"] + c["fn"],
        }

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_type": type_metrics,
    }


def main():
    t0 = time.time()
    print("Loading CoNLL-2003 dataset...")
    ds = load_dataset("eriktks/conll2003", revision="refs/convert/parquet")

    print("Extracting token features...")
    X_train_dict, y_train = dataset_to_features(ds["train"])
    X_test_dict, y_test = dataset_to_features(ds["test"])

    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(X_train_dict)
    X_test = vec.transform(X_test_dict)
    print(f"Feature matrix: train={X_train.shape}, test={X_test.shape}")

    print("Training Logistic Regression baseline...")
    clf = LogisticRegression(max_iter=200, C=1.0, solver="lbfgs")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    # Token-level metrics (excluding 'O' label id=0)
    entity_label_ids = list(range(1, len(LABEL_NAMES)))
    tok_p, tok_r, tok_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=entity_label_ids, average="micro"
    )

    # Reconstruct per-sentence BIO sequences for entity-level evaluation
    gold_seqs, pred_seqs = [], []
    offset = 0
    for ex in ds["test"]:
        n = len(ex["tokens"])
        gold_seqs.append([LABEL_NAMES[i] for i in y_test[offset:offset + n]])
        pred_seqs.append([LABEL_NAMES[i] for i in y_pred[offset:offset + n]])
        offset += n

    ent_metrics = compute_entity_metrics(gold_seqs, pred_seqs)

    print("\n=== Baseline (Token Features + Logistic Regression) on CoNLL-2003 Test ===")
    print(f"Token-level (entity tags): P={tok_p:.4f}, R={tok_r:.4f}, F1={tok_f1:.4f}")
    print(
        f"Entity-level (exact span): P={ent_metrics['precision']:.4f}, "
        f"R={ent_metrics['recall']:.4f}, F1={ent_metrics['f1']:.4f} "
        f"(TP={ent_metrics['tp']}, FP={ent_metrics['fp']}, FN={ent_metrics['fn']})"
    )
    print("\nPer-entity type (Entity-level):")
    for etype, m in ent_metrics["per_type"].items():
        print(f"  {etype:4s} | P={m['precision']:.4f} | R={m['recall']:.4f} | F1={m['f1']:.4f} | Support={m['support']}")

    output = {
        "model": "Baseline (Token Features + Logistic Regression)",
        "token_level": {"precision": tok_p, "recall": tok_r, "f1": tok_f1},
        "entity_level": ent_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open("baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved baseline_results.json in {output['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
