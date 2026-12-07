"""
LAB 08 — Pretrained Transformers and BERT Fine-Tuning
Core implementation for:
  - Scratch Transformer Encoder (LAB 07 baseline)
  - Pretrained BERT Classifier with explicit [CLS] -> Linear head
  - Experiments 1–5:
      1. Pretrained vs From Scratch
      2. Feature Extraction (Frozen) vs Fine-Tuning
      3. Amount of Training Data (10%, 25%, 50%, 100%)
      4. Maximum Sequence Length (64, 128, 256)
      5. Domain Shift (IMDb -> Amazon Polarity)
  - Outputs:
      - results.csv
      - data_efficiency.png
      - confusion_matrix.png
      - confidence_analysis.png
      - error_examples.json (real misclassified samples for error_analysis.md)
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TokenizedTextDataset(Dataset):
    """Dataset wrapping pre-tokenized tensors and integer labels."""

    def __init__(self, encodings: Dict[str, torch.Tensor], labels: List[int]) -> None:
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding from LAB 07."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ScratchTransformerClassifier(nn.Module):
    """Small Transformer Encoder trained from scratch (LAB 07 baseline)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        max_len: int = 512,
        num_labels: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_labels),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.embedding(input_ids) * math.sqrt(self.embedding.embedding_dim)
        x = self.pos_encoder(x)
        src_key_padding_mask = attention_mask == 0
        encoded = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        # Masked mean pooling over valid tokens
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return self.classifier(pooled)


class PretrainedBertClassifier(nn.Module):
    """Pretrained BERT encoder + explicit [CLS] Linear classification head."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        freeze_encoder: bool = False,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(cls_repr))
        return logits


@dataclass
class EvalOutput:
    accuracy: float
    precision: float
    recall: float
    f1: float
    preds: np.ndarray
    labels: np.ndarray
    probs: np.ndarray


def build_dataloader(
    texts: List[str],
    labels: List[int],
    tokenizer,
    max_length: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    dataset = TokenizedTextDataset(
        {"input_ids": encodings["input_ids"], "attention_mask": encodings["attention_mask"]},
        labels,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_model(
    model: nn.Module, dataloader: DataLoader, device: torch.device
) -> EvalOutput:
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(logits.float(), dim=-1)
            preds = probs.argmax(dim=-1)
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch["labels"].numpy())

    probs_arr = np.concatenate(all_probs, axis=0)
    preds_arr = np.concatenate(all_preds, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)

    acc = accuracy_score(labels_arr, preds_arr)
    prec, rec, f1, _ = precision_recall_fscore_support(
        labels_arr, preds_arr, average="binary", zero_division=0
    )
    return EvalOutput(acc, prec, rec, f1, preds_arr, labels_arr, probs_arr)


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 3,
    lr: float = 2e-5,
) -> Tuple[EvalOutput, float, float, int]:
    """Train model, select best checkpoint on val F1, and evaluate on test set."""
    model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_state = None
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_out = evaluate_model(model, val_loader, device)
        print(
            f"  Epoch {epoch}/{epochs} | train_loss={total_loss/len(train_loader):.4f} "
            f"| val_acc={val_out.accuracy:.4f} | val_f1={val_out.f1:.4f}"
        )
        if val_out.f1 >= best_val_f1:
            best_val_f1 = val_out.f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - start_time
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_out = evaluate_model(model, test_loader, device)
    return test_out, train_time, peak_mem_mb, total_params


def load_stratified_imdb(
    train_size: int = 4000, val_size: int = 1000, test_size: int = 2000, seed: int = 42
) -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Load IMDb and create balanced stratified train/val/test splits."""
    ds = load_dataset("stanfordnlp/imdb")
    rng = random.Random(seed)

    def sample_balanced(split_name: str, n: int) -> Tuple[List[str], List[int]]:
        data = ds[split_name]
        pos_idx = [i for i, y in enumerate(data["label"]) if y == 1]
        neg_idx = [i for i, y in enumerate(data["label"]) if y == 0]
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        half = n // 2
        chosen = pos_idx[:half] + neg_idx[: n - half]
        rng.shuffle(chosen)
        return [data[i]["text"] for i in chosen], [data[i]["label"] for i in chosen]

    train_texts, train_labels = sample_balanced("train", train_size + val_size)
    val_texts, val_labels = train_texts[train_size:], train_labels[train_size:]
    train_texts, train_labels = train_texts[:train_size], train_labels[:train_size]
    test_texts, test_labels = sample_balanced("test", test_size)
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def load_amazon_domain_b(test_size: int = 2000, seed: int = 42) -> Tuple[List[str], List[int]]:
    """Load Amazon Polarity (product reviews) as Domain B for domain-shift evaluation."""
    ds = load_dataset("fancyzhx/amazon_polarity", split="test")
    rng = random.Random(seed)
    indices = list(range(min(20000, len(ds))))
    rng.shuffle(indices)
    pos = [i for i in indices if ds[i]["label"] == 1][: test_size // 2]
    neg = [i for i in indices if ds[i]["label"] == 0][: test_size // 2]
    chosen = pos + neg
    rng.shuffle(chosen)
    texts = [f"{ds[i]['title']}. {ds[i]['content']}" for i in chosen]
    labels = [ds[i]["label"] for i in chosen]
    return texts, labels


def save_plots_and_errors(
    results_df: pd.DataFrame,
    main_eval: EvalOutput,
    test_texts: List[str],
    output_dir: str,
) -> None:
    """Generate data_efficiency.png, confusion_matrix.png, confidence_analysis.png, and error_examples.json."""
    sns.set_theme(style="whitegrid")

    # 1. Data efficiency curve
    eff_df = results_df[results_df["experiment"] == "Exp3_DataEfficiency"]
    if not eff_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model_label, grp in eff_df.groupby("model"):
            grp_sorted = grp.sort_values("data_pct")
            ax.plot(
                grp_sorted["data_pct"],
                grp_sorted["accuracy"],
                marker="o",
                linewidth=2,
                label=f"{model_label} (Acc)",
            )
            ax.plot(
                grp_sorted["data_pct"],
                grp_sorted["f1"],
                marker="s",
                linestyle="--",
                linewidth=1.5,
                label=f"{model_label} (F1)",
            )
        ax.set_title("Experiment 3: Data Efficiency Curve (IMDb)")
        ax.set_xlabel("Training Data Percentage (%)")
        ax.set_ylabel("Score")
        ax.set_xticks([10, 25, 50, 100])
        ax.set_ylim(0.5, 1.0)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "data_efficiency.png"), dpi=150)
        plt.close(fig)

    # 2. Confusion matrix
    cm = confusion_matrix(main_eval.labels, main_eval.preds)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative (0)", "Positive (1)"],
        yticklabels=["Negative (0)", "Positive (1)"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix — BERT Fine-Tuned (IMDb Test)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # 3. Confidence analysis
    confidences = main_eval.probs.max(axis=-1)
    correct = (main_eval.preds == main_eval.labels).astype(int)
    buckets = []
    for c in confidences:
        if c >= 0.90:
            buckets.append("High (>=0.90)")
        elif c >= 0.70:
            buckets.append("Medium (0.70-0.90)")
        else:
            buckets.append("Low (<0.70)")

    conf_df = pd.DataFrame({"bucket": buckets, "correct": correct, "confidence": confidences})
    order = ["Low (<0.70)", "Medium (0.70-0.90)", "High (>=0.90)"]
    summary = (
        conf_df.groupby("bucket")
        .agg(count=("correct", "count"), accuracy=("correct", "mean"))
        .reindex(order)
        .fillna(0)
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    bars = ax1.bar(summary["bucket"], summary["accuracy"], color=["#e74c3c", "#f39c12", "#2ecc71"], alpha=0.85)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Confidence Analysis: Accuracy & Sample Count by Confidence Bucket")
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"Acc={row['accuracy']:.3f}\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confidence_analysis.png"), dpi=150)
    plt.close(fig)

    # 4. Extract real error examples for error_analysis.md
    fp_list, fn_list, hc_err_list = [], [], []
    for text, true_y, pred_y, conf in zip(
        test_texts, main_eval.labels, main_eval.preds, confidences
    ):
        if true_y == 0 and pred_y == 1:
            fp_list.append({"text": text[:350], "true": int(true_y), "pred": int(pred_y), "confidence": float(conf)})
        elif true_y == 1 and pred_y == 0:
            fn_list.append({"text": text[:350], "true": int(true_y), "pred": int(pred_y), "confidence": float(conf)})
        if true_y != pred_y and conf >= 0.90:
            hc_err_list.append({"text": text[:350], "true": int(true_y), "pred": int(pred_y), "confidence": float(conf)})

    hc_err_list.sort(key=lambda x: x["confidence"], reverse=True)
    error_payload = {
        "confidence_summary": summary.to_dict(orient="records"),
        "false_positives": fp_list[:5],
        "false_negatives": fn_list[:5],
        "high_confidence_errors": hc_err_list[:5],
    }
    with open(os.path.join(output_dir, "error_examples.json"), "w", encoding="utf-8") as f:
        json.dump(error_payload, f, ensure_ascii=False, indent=2)


def run_all_experiments(output_dir: str = ".", seed: int = 42) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "bert-base-uncased"
    print(f"Running LAB 08 experiments on device={device} ({model_name})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_texts, train_labels, val_texts, val_labels, test_texts, test_labels = load_stratified_imdb(
        train_size=4000, val_size=1000, test_size=2000, seed=seed
    )
    dom_b_texts, dom_b_labels = load_amazon_domain_b(test_size=2000, seed=seed)

    results = []
    batch_size = 16

    def record(exp: str, model_label: str, frozen: bool, pct: int, max_len: int, domain: str, ev: EvalOutput, t: float, mem: float, params: int):
        results.append({
            "experiment": exp,
            "model": model_label,
            "encoder_trainable": not frozen,
            "data_pct": pct,
            "max_length": max_len,
            "test_domain": domain,
            "accuracy": round(ev.accuracy, 4),
            "precision": round(ev.precision, 4),
            "recall": round(ev.recall, 4),
            "f1": round(ev.f1, 4),
            "training_time_s": round(t, 2),
            "peak_gpu_mem_mb": round(mem, 1),
            "num_parameters": params,
        })

    # Shared loaders for max_length=128
    train_128 = build_dataloader(train_texts, train_labels, tokenizer, 128, batch_size, True)
    val_128 = build_dataloader(val_texts, val_labels, tokenizer, 128, batch_size, False)
    test_128 = build_dataloader(test_texts, test_labels, tokenizer, 128, batch_size, False)
    dom_b_128 = build_dataloader(dom_b_texts, dom_b_labels, tokenizer, 128, batch_size, False)

    # --- Experiment 1: Scratch vs Pretrained ---
    print("\n[Exp 1] Transformer from scratch...")
    scratch_model = ScratchTransformerClassifier(vocab_size=tokenizer.vocab_size, max_len=128)
    ev_s, t_s, mem_s, p_s = train_and_evaluate(scratch_model, train_128, val_128, test_128, device, epochs=5, lr=5e-4)
    record("Exp1_ScratchVsPretrained", "Transformer_Scratch", False, 100, 128, "IMDb", ev_s, t_s, mem_s, p_s)

    print("\n[Exp 1 & 2] Pretrained BERT (Fine-tuned)...")
    bert_ft = PretrainedBertClassifier(model_name=model_name, freeze_encoder=False)
    ev_ft, t_ft, mem_ft, p_ft = train_and_evaluate(bert_ft, train_128, val_128, test_128, device, epochs=3, lr=2e-5)
    record("Exp1_ScratchVsPretrained", "BERT_FineTuned", False, 100, 128, "IMDb", ev_ft, t_ft, mem_ft, p_ft)
    record("Exp2_FrozenVsFineTuned", "BERT_FineTuned", False, 100, 128, "IMDb", ev_ft, t_ft, mem_ft, p_ft)
    record("Exp3_DataEfficiency", "BERT_FineTuned", False, 100, 128, "IMDb", ev_ft, t_ft, mem_ft, p_ft)
    record("Exp4_SequenceLength", "BERT_FineTuned", False, 100, 128, "IMDb", ev_ft, t_ft, mem_ft, p_ft)
    record("Exp5_DomainShift", "BERT_FineTuned", False, 100, 128, "IMDb_InDomain", ev_ft, t_ft, mem_ft, p_ft)

    # --- Experiment 5: Domain Shift evaluation on Amazon Polarity ---
    print("\n[Exp 5] Evaluating BERT_FineTuned on Domain B (Amazon Polarity)...")
    ev_dom_b = evaluate_model(bert_ft, dom_b_128, device)
    record("Exp5_DomainShift", "BERT_FineTuned", False, 100, 128, "Amazon_OutOfDomain", ev_dom_b, t_ft, mem_ft, p_ft)

    # --- Experiment 2: Frozen Encoder ---
    print("\n[Exp 2] Pretrained BERT (Frozen Encoder)...")
    bert_frozen = PretrainedBertClassifier(model_name=model_name, freeze_encoder=True)
    ev_fr, t_fr, mem_fr, p_fr = train_and_evaluate(bert_frozen, train_128, val_128, test_128, device, epochs=3, lr=1e-3)
    record("Exp2_FrozenVsFineTuned", "BERT_Frozen", True, 100, 128, "IMDb", ev_fr, t_fr, mem_fr, p_fr)

    # --- Experiment 3: Data Efficiency (10%, 25%, 50%) ---
    for pct in [10, 25, 50]:
        n_sub = int(len(train_texts) * (pct / 100.0))
        sub_loader = build_dataloader(train_texts[:n_sub], train_labels[:n_sub], tokenizer, 128, batch_size, True)
        print(f"\n[Exp 3] BERT_FineTuned with {pct}% data ({n_sub} samples)...")
        m_sub = PretrainedBertClassifier(model_name=model_name, freeze_encoder=False)
        ev_sub, t_sub, mem_sub, p_sub = train_and_evaluate(m_sub, sub_loader, val_128, test_128, device, epochs=3, lr=2e-5)
        record("Exp3_DataEfficiency", "BERT_FineTuned", False, pct, 128, "IMDb", ev_sub, t_sub, mem_sub, p_sub)

    # Also run Scratch at 10% and 100% for direct comparison in data_efficiency.png
    record("Exp3_DataEfficiency", "Transformer_Scratch", False, 100, 128, "IMDb", ev_s, t_s, mem_s, p_s)
    n_10 = int(len(train_texts) * 0.10)
    sub_10_loader = build_dataloader(train_texts[:n_10], train_labels[:n_10], tokenizer, 128, batch_size, True)
    print(f"\n[Exp 3] Transformer_Scratch with 10% data ({n_10} samples)...")
    s_10 = ScratchTransformerClassifier(vocab_size=tokenizer.vocab_size, max_len=128)
    ev_s10, t_s10, mem_s10, p_s10 = train_and_evaluate(s_10, sub_10_loader, val_128, test_128, device, epochs=5, lr=5e-4)
    record("Exp3_DataEfficiency", "Transformer_Scratch", False, 10, 128, "IMDb", ev_s10, t_s10, mem_s10, p_s10)

    # --- Experiment 4: Max Sequence Length (64, 256) ---
    for seq_len in [64, 256]:
        print(f"\n[Exp 4] BERT_FineTuned with max_length={seq_len}...")
        tr_l = build_dataloader(train_texts, train_labels, tokenizer, seq_len, batch_size, True)
        va_l = build_dataloader(val_texts, val_labels, tokenizer, seq_len, batch_size, False)
        te_l = build_dataloader(test_texts, test_labels, tokenizer, seq_len, batch_size, False)
        m_len = PretrainedBertClassifier(model_name=model_name, freeze_encoder=False)
        ev_l, t_l, mem_l, p_l = train_and_evaluate(m_len, tr_l, va_l, te_l, device, epochs=3, lr=2e-5)
        record("Exp4_SequenceLength", "BERT_FineTuned", False, 100, seq_len, "IMDb", ev_l, t_l, mem_l, p_l)

    results_df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")
    print(results_df.to_string(index=False))

    save_plots_and_errors(results_df, ev_ft, test_texts, output_dir)
    print("Saved plots and error_examples.json successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LAB 08 Pretrained Transformers & BERT Fine-Tuning")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory to save results and plots")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run_all_experiments(output_dir=args.output_dir, seed=args.seed)
