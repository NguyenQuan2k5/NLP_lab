# LAB 08 — Pretrained Transformers and BERT Fine-Tuning

Dự án thực hành chuyển từ Transformer huấn luyện từ đầu (LAB 07) sang sử dụng **Pretrained Transformer (`bert-base-uncased`)** và kỹ thuật **Fine-tuning** cho bài toán phân loại cảm xúc (Sentiment Classification).

---

## Cấu trúc thư mục (`lab08/`)

- [README.md](file:///d:/hus/NLP/lab8/lab08/README.md) — Tổng quan, kết quả các thực nghiệm, thông tin tái lập (Reproducibility), AI Usage và Individual Learning Check.
- [calculations.md](file:///d:/hus/NLP/lab8/lab08/calculations.md) — Bài tập tính toán MLM Loss và Tokenization (`"The cats are playing."`).
- [prediction.md](file:///d:/hus/NLP/lab8/lab08/prediction.md) — Dự đoán có cơ sở lý thuyết trước khi chạy thực nghiệm (Predictions 1–3).
- [tokenization.ipynb](file:///d:/hus/NLP/lab8/lab08/tokenization.ipynb) — Thực hành WordPiece subword tokenization, special tokens và attention mask.
- [pretrained_classification.py](file:///d:/hus/NLP/lab8/lab08/pretrained_classification.py) — Mã nguồn chính cài đặt `ScratchTransformerClassifier`, `PretrainedBertClassifier` (Frozen & Fine-tuned) và chạy Experiments 1–5.
- [fine_tuning.ipynb](file:///d:/hus/NLP/lab8/lab08/fine_tuning.ipynb) — Notebook tổng hợp kết quả, biểu đồ và phân tích lỗi từ thực nghiệm.
- [results.csv](file:///d:/hus/NLP/lab8/lab08/results.csv) — Bảng số liệu chi tiết của toàn bộ 5 thực nghiệm.
- [data_efficiency.png](file:///d:/hus/NLP/lab8/lab08/data_efficiency.png) — Biểu đồ đường cong hiệu suất dữ liệu (`10%`, `25%`, `50%`, `100%`).
- [confusion_matrix.png](file:///d:/hus/NLP/lab8/lab08/confusion_matrix.png) — Ma trận nhầm lẫn của `BERT_FineTuned` trên tập test IMDb.
- [confidence_analysis.png](file:///d:/hus/NLP/lab8/lab08/confidence_analysis.png) — Biểu đồ phân tích độ chính xác theo các ngưỡng độ tự tin (`Low`, `Medium`, `High`).
- [error_analysis.md](file:///d:/hus/NLP/lab8/lab08/error_analysis.md) — Phân tích định lượng, phân tích lỗi (FP, FN, High-confidence errors) và trả lời Q1–Q6.
- [reflection.md](file:///d:/hus/NLP/lab8/lab08/reflection.md) — Bài suy ngẫm (300–500 từ) về vai trò của Pretrained Transformer trong thực tế.

---

## Tóm tắt kết quả thực nghiệm ([results.csv](file:///d:/hus/NLP/lab8/lab08/results.csv))

### Experiment 1 — Pretrained vs. From Scratch (`max_length=128`, 100% data)
| Model | Accuracy | F1 | Training time (s) | # Parameters |
|---|---:|---:|---:|---:|
| `Transformer_Scratch` | 0.7190 | 0.7112 | 13.71 | 4,172,034 |
| `BERT_FineTuned` | **0.8700** | **0.8688** | 102.18 | 109,483,778 |

### Experiment 2 — Feature Extraction (Frozen) vs. Fine-Tuning
| Mode | Encoder trainable? | Accuracy | F1 | Training time (s) |
|---|---|---:|---:|---:|
| `BERT_Frozen` | No | 0.7955 | 0.7958 | 24.07 |
| `BERT_FineTuned` | Yes | **0.8700** | **0.8688** | 102.18 |

### Experiment 3 — Amount of Training Data (`10% -> 100%`)
| Model | 10% (Acc / F1) | 25% (Acc / F1) | 50% (Acc / F1) | 100% (Acc / F1) |
|---|---|---|---|---|
| `BERT_FineTuned` | 0.8380 / 0.8337 | 0.8495 / 0.8422 | 0.8705 / 0.8694 | 0.8700 / 0.8688 |
| `Transformer_Scratch` | 0.5490 / 0.6152 | — | — | 0.7190 / 0.7112 |

### Experiment 4 — Maximum Sequence Length (`T in {64, 128, 256}`)
| Max length | Accuracy | F1 | Training time (s) | Peak GPU Memory (MB) |
|---:|---:|---:|---:|---:|
| 64 | 0.8175 | 0.8165 | 75.08 | 4,328.3 |
| 128 | 0.8700 | 0.8688 | 102.18 | 2,310.4 |
| 256 | **0.9200** | **0.9194** | 170.71 | 5,294.3 |

### Experiment 5 — Domain Shift (Train on IMDb)
| Test Domain | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `IMDb_InDomain` | 0.8700 | 0.8768 | 0.8610 | 0.8688 |
| `Amazon_OutOfDomain` | 0.9185 | 0.9059 | 0.9340 | 0.9197 |

---

## Reproducibility (Section 23)

```text
Model: bert-base-uncased (vs. ScratchTransformerClassifier 2-layer baseline)
Tokenizer: AutoTokenizer (WordPiece, bert-base-uncased, vocab_size=30522)
Dataset: stanfordnlp/imdb (In-domain) & fancyzhx/amazon_polarity (Out-of-domain)
Train split: 4,000 samples (balanced: 2,000 pos / 2,000 neg)
Validation split: 1,000 samples (balanced: 500 pos / 500 neg)
Test split: 2,000 samples (balanced: 1,000 pos / 1,000 neg)
Max sequence length: 128 (Exp 4 tests 64, 128, 256)
Batch size: 16
Learning rate: 2e-5 (BERT_FineTuned), 1e-3 (BERT_Frozen), 5e-4 (Transformer_Scratch)
Epochs: 3 (BERT), 5 (Transformer_Scratch)
Optimizer: AdamW (weight_decay=0.01) + linear warmup scheduler (10% warmup)
Random seed: 42
Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6.44 GB VRAM), CUDA AMP fp16
Training time: 102.18s (BERT_FineTuned, 100%, T=128); ~9m49s total for all 5 experiments
```

### Cách chạy lại
```bash
python d:\hus\NLP\lab8\lab08\pretrained_classification.py --output_dir d:\hus\NLP\lab8\lab08
```

---

## AI Usage (Section 24)

```text
AI-assisted code:
What was generated: Boilerplate PyTorch training loop, HuggingFace dataset loading/stratification, matplotlib/seaborn visualization scripts, and notebook structure.
What was modified: Adjusted batch size, CUDA AMP autocast, stratified sampling sizes, and dataset namespace paths (stanfordnlp/imdb, fancyzhx/amazon_polarity) to run cleanly on RTX 4050 6.44 GB.
What was verified: Executed full pipeline end-to-end on GPU, verified tokenization outputs for Exercise 2, verified all metrics in results.csv, plots, and actual error examples in error_analysis.md.
```

---

## Individual Learning Check (Section 27)

1. **Pretraining khác fine-tuning ở đâu?**  
   Pretraining huấn luyện mô hình từ trọng số ngẫu nhiên trên kho văn bản khổng lồ với mục tiêu tự giám sát (như MLM) để học biểu diễn ngôn ngữ tổng quát; fine-tuning lấy trọng số đã pretrain và tiếp tục cập nhật trên tập dữ liệu có nhãn nhỏ hơn cho một tác vụ cụ thể.
2. **MLM là gì?**  
   Masked Language Modeling là bài toán che ngẫu nhiên một số token bằng `[MASK]` và yêu cầu Transformer dự đoán lại token gốc dựa trên ngữ cảnh hai chiều xung quanh.
3. **Tại sao cần tokenizer?**  
   Mô hình Transformer chỉ xử lý được tensor số nguyên (token IDs), nên cần tokenizer để tách văn bản thô thành các đơn vị token chuẩn hóa và ánh xạ sang chỉ số trong từ điển.
4. **Subword token giải quyết vấn đề gì?**  
   Giúp xử lý hiệu quả các từ hiếm, từ ghép hoặc từ chưa từng gặp (Out-Of-Vocabulary) bằng cách tách chúng thành các mảnh có nghĩa nhỏ hơn, đồng thời giữ kích thước từ điển ở mức hợp lý.
5. **`[CLS]` thường được sử dụng như thế nào?**  
   `[CLS]` được chèn ở đầu chuỗi; sau khi qua các tầng Self-Attention của Transformer, vector biểu diễn tại vị trí `[CLS]` tổng hợp thông tin toàn câu và được đưa vào linear classification head.
6. **Attention mask dùng để làm gì?**  
   Đánh dấu token thật (`1`) và token đệm `[PAD]` (`0`) để cơ chế Self-Attention không tính điểm chú ý vào các vị trí padding vô nghĩa.
7. **Frozen encoder nghĩa là gì?**  
   Là chế độ đóng băng toàn bộ trọng số của mô hình pretrained (`requires_grad = False`), chỉ đóng vai trò trích xuất đặc trưng cố định và chỉ huấn luyện lớp classification head phía trên.
8. **Fine-tuning thay đổi những tham số nào?**  
   Cập nhật đồng thời cả trọng số của lớp classification head lẫn toàn bộ (hoặc một phần) các tham số bên trong pretrained Transformer encoder.
9. **Vì sao pretrained model có thể hữu ích khi downstream dataset nhỏ?**  
   Vì các quy luật cú pháp, ngữ nghĩa và ngữ cảnh đã được học sẵn trong pretraining; dữ liệu nhỏ chỉ cần dùng để điều chỉnh ranh giới phân loại cho tác vụ mới.
10. **Pretrained model có đảm bảo không bị domain shift không?**  
    Không. Sự thay đổi về từ vựng chuyên ngành, phong cách diễn đạt hoặc phân phối độ dài giữa miền huấn luyện và miền kiểm thử vẫn có thể làm thay đổi hoặc suy giảm hiệu năng mô hình.
11. **Vì sao tăng sequence length làm chi phí attention tăng?**  
    Vì Self-Attention tính ma trận tương quan giữa mọi cặp token trong chuỗi độ dài $T$, dẫn đến độ phức tạp thời gian và bộ nhớ tăng theo bậc hai $O(T^2)$.
12. **Confidence cao có đảm bảo prediction đúng không?**  
    Không. `confidence != correctness` — mô hình vẫn có thể dự đoán sai với độ tự tin rất cao (ví dụ trong các câu mỉa mai hoặc khi thông tin quan trọng bị cắt cụt).
