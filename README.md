# LAB 10 — Extractive Question Answering

**Môn học:** Xử lý ngôn ngữ tự nhiên và ứng dụng (Học kỳ I - 2026)  
**Chủ đề:** From Token Classification to Span Prediction  

---

## 1. Cấu trúc thư mục (Deliverables)

- [`calculations.md`](file:///d:/hus/NLP/lab10/calculations.md) — Bài tập tính toán Start/End, Cross-Entropy QA Loss, Character Span vs Token Span, ví dụ Token-level F1, phân biệt QA vs RAG, và 12 câu hỏi Individual Learning Check.
- [`prediction.md`](file:///d:/hus/NLP/lab10/prediction.md) — Dự đoán trước khi chạy thực nghiệm (Predictions 1–4).
- [`tokenizer_alignment.ipynb`](file:///d:/hus/NLP/lab10/tokenizer_alignment.ipynb) — Kiểm tra tokenization (`input_ids`, `attention_mask`, `token_type_ids`), sliding window (`stride`, `overflow_to_sample_mapping`), `offset_mapping`, và 4 edge cases.
- [`qa_model.py`](file:///d:/hus/NLP/lab10/qa_model.py) — Cài đặt `ExtractiveQAModel`, `KeywordOverlapBaseline`, thuật toán alignment/decoding, và các hàm đánh giá SQuAD (`Exact Match`, `F1`).
- [`qa_finetuning.ipynb`](file:///d:/hus/NLP/lab10/qa_finetuning.ipynb) — Notebook tổng hợp quy trình fine-tuning, đánh giá, và trực quan hóa kết quả.
- [`results.csv`](file:///d:/hus/NLP/lab10/results.csv) — Bảng tổng hợp kết quả định lượng của Experiments 1–5.
- [`learning_curves.png`](file:///d:/hus/NLP/lab10/learning_curves.png) — Biểu đồ Train/Validation Loss và Val EM/F1 qua các epochs.
- [`em_f1_analysis.png`](file:///d:/hus/NLP/lab10/em_f1_analysis.png) — So sánh Baseline vs Fine-tuned Transformer và phân bố `EM=1`, `EM=0 & F1>0`, `EM=0 & F1=0`.
- [`answer_length_analysis.png`](file:///d:/hus/NLP/lab10/answer_length_analysis.png) — Phân tích hiệu năng EM/F1 theo độ dài đáp án (`1`, `2-3`, `4-6`, `7+` tokens).
- [`error_analysis.md`](file:///d:/hus/NLP/lab10/error_analysis.md) — Phân tích lỗi `EM=0 & F1>0`, 5+ ví dụ `wrong start` / `wrong end` / `wrong span`, thống kê `#wrong_start` vs `#wrong_end`.
- [`document_qa.py`](file:///d:/hus/NLP/lab10/document_qa.py) — Mini Document QA System hỗ trợ sliding window và chế độ CLI/interactive.
- [`reflection.md`](file:///d:/hus/NLP/lab10/reflection.md) — Bài phản tư (300–500 từ) so sánh Sequence Classification (LAB 08), Token Classification (LAB 09) và Span Prediction (LAB 10).

---

## 2. Reproducibility (Section 30)

```text
Model:               distilbert-base-uncased (with Linear(768, 2) QA head)
Tokenizer:           AutoTokenizer("distilbert-base-uncased")
Dataset:             rajpurkar/squad (SQuAD v1.1)
Train split:         8,000 samples (shuffled with seed=42)
Validation split:    1,000 samples (from SQuAD validation[0:1000], seed=42)
Test split:          1,000 samples (from SQuAD validation[1000:2000], seed=42)
Max sequence length: 384 (Exp 1 compares 128, 256, 384)
Stride:              128 (64 for max_length=128)
Batch size:          16
Learning rate:       3e-5 (linear warmup 10%)
Epochs:              3 (main model); 2 (Exp 1 controlled comparison)
Optimizer:           AdamW (weight_decay=0.01)
Random seed:         42
Hardware:            NVIDIA GeForce RTX 4050 Laptop GPU (CUDA)
Training time:       304.8s (main 3-epoch run)
```

---

## 3. Tóm tắt kết quả chính

| Thí nghiệm | Thiết lập | EM (%) | F1 (%) |
|:---|:---|---:|---:|
| **Exp 1: Context Length (2 epochs)** | `max_length=128, stride=64` | 63.40 | 73.27 |
| | `max_length=256, stride=128` | 61.00 | 71.42 |
| | `max_length=384, stride=128` | 61.50 | 71.45 |
| **Exp 3: Baseline vs Transformer** | `KeywordOverlapBaseline` | 5.00 | 18.42 |
| | `Fine-tuned DistilBERT (3 epochs)` | **63.70** | **73.55** |
| **Exp 4: Q/C Lexical Overlap** | Transformer — High Overlap (`>=0.75`, n=426) | 69.25 | 78.61 |
| | Transformer — Low Overlap (`<=0.45`, n=152) | 49.34 | 60.68 |
| **Exp 5: Answer Length** | `1 token` (n=318) | 67.30 | 73.01 |
| | `2–3 tokens` (n=440) | 70.23 | 77.77 |
| | `4–6 tokens` (n=160) | 55.00 | 72.80 |
| | `7+ tokens` (n=82) | 31.71 | 54.45 |

---

## 4. Hướng dẫn chạy

```powershell
# Chạy demo Document QA (sử dụng checkpoint qa_checkpoint.pt đã fine-tune)
python document_qa.py

# Hoặc chạy chế độ hỏi đáp tương tác
python document_qa.py --interactive
```

---

## 5. AI Usage Disclosure (Section 29)

```text
AI-assisted code:
What was generated: Boilerplate huấn luyện PyTorch/HuggingFace, script vẽ biểu đồ matplotlib, khung CLI cho document_qa.py, và định dạng tài liệu Markdown.
What was modified: Điều chỉnh logic sliding window, ánh xạ character-to-token alignment trong qa_model.py, tách tập validation/test tái lập với seed=42.
What was verified: Thực thi toàn bộ notebook và script thực nghiệm trên GPU RTX 4050, kiểm tra chéo toàn bộ số liệu trong results.csv, experiment_summary.json, và đầu ra thực tế của document_qa.py.
```
