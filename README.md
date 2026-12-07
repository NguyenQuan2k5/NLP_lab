# LAB 07 — Transformer Architecture

**Môn học:** Xử lý ngôn ngữ tự nhiên và ứng dụng (Học kỳ I - 2026)  
**Chủ đề:** From Attention to Transformer

---

## 1. Cấu trúc Deliverables

```text
lab07/
├── README.md                        # Tổng quan, hướng dẫn chạy & AI Assistance Statement
├── calculations.md                  # Bài tập tính toán tay (Attention, Multi-head, PE, FFN, Shapes)
├── prediction.md                    # 6 Pre-experiment predictions & bảng Verification đối chiếu
├── positional_encoding.py           # Sinusoidal Positional Encoding (PyTorch)
├── transformer_block.py             # MultiHeadSelfAttention, PositionWiseFFN, TransformerBlock, TransformerClassifier
├── transformer_classification.ipynb # Notebook chạy toàn bộ Experiments 1–6, Application & Error Analysis
├── results.csv                      # Bảng tổng hợp số liệu thực nghiệm (Exp 2, 4, 5, 6)
├── positional_encoding.png          # Heatmap PE & kết quả Permutation Experiment
├── attention_heads.png              # Visualization 4 attention heads (Exp 3)
├── learning_curves.png              # Train/Val Loss & Val Accuracy: Transformer vs LSTM (Exp 4)
├── confusion_matrix.png             # Confusion Matrix trên tập Test IMDb (Transformer)
├── error_analysis.md                # Phân tích lỗi (3 correct, 5 incorrect) & Qualitative tests
└── reflection.md                    # Trả lời câu hỏi thực nghiệm, bảng so sánh LAB 04→07 & hướng LAB 08
```

---

## 2. Hướng dẫn chạy nhanh

1. **Kiểm tra Positional Encoding & Shape Verification của Transformer Block:**
   ```bash
   python positional_encoding.py
   python transformer_block.py
   ```
2. **Chạy toàn bộ thực nghiệm trên IMDb (`stanfordnlp/imdb`):**
   Mở và chạy `transformer_classification.ipynb` (hoặc thực thi bằng `nbconvert`):
   ```bash
   python -m jupyter nbconvert --to notebook --execute --inplace transformer_classification.ipynb
   ```

---

## 3. Tóm tắt kết quả chính (IMDb: 12k train / 3k val / 5k test)

- **Positional Encoding & Permutation Experiment:** Khi bỏ PE, `"dog bites man"` và `"man bites dog"` cho vector sau pooling giống hệt nhau (`Cosine Sim = 1.000000`, `L2 Diff = 0.000000`). Khi thêm PE, mô hình phân biệt được thứ tự (`Cosine Sim = 0.994969`, `L2 Diff = 0.260652`).
- **Transformer vs LSTM (`max_len=128`):** Transformer đạt `Acc = 0.8032`, `F1 = 0.8085` (so với LSTM `Acc = 0.7998`, `F1 = 0.7908`).
- **Sequence Length:** Tăng `max_len` từ `32 → 256` giúp F1 tăng từ `0.7259 → 0.8432`, nhưng kích thước ma trận attention $T^2$ tăng 64× (`1,024 → 65,536`).

---

## 4. AI Assistance Statement (Section 30)

- **Tool:** Antigravity AI Coding Assistant
- **Purpose:** Hỗ trợ viết boilerplate code cho training loop, vẽ biểu đồ (`matplotlib`/`seaborn`), đóng gói notebook và kiểm tra đối chiếu số liệu.
- **Generated:** Cấu trúc mã nguồn PyTorch trong `positional_encoding.py`, `transformer_block.py`, script sinh notebook `build_notebook.py` và các biểu đồ trực quan hóa.
- **Modified:** Điều chỉnh tên dataset `stanfordnlp/imdb` tương thích với `datasets 4.7.0`, tinh chỉnh split dữ liệu và format bảng kết quả.
- **Verified:** Đã chạy kiểm chứng trực tiếp toàn bộ `positional_encoding.py`, `transformer_block.py` và thực thi thành công `transformer_classification.ipynb` trên GPU NVIDIA GeForce RTX 4050; toàn bộ số liệu trong `calculations.md`, `prediction.md`, `results.csv`, `error_analysis.md`, và `reflection.md` đều được đối chiếu với output thực tế.
