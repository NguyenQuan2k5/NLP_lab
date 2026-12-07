# LAB 09 — Named Entity Recognition and Information Extraction

**Chủ đề:** From Sequence Classification to Token Classification  
**Dataset:** CoNLL-2003 (`eriktks/conll2003`, `refs/convert/parquet`) — 14,041 train / 3,250 validation / 3,453 test sentences  
**Nhãn BIO (9 lớp):** `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`

---

## 1. Cấu trúc Deliverables

```text
lab09/
├── README.md
├── calculations.md
├── prediction.md
├── baseline_ner.py
├── tokenizer_alignment.ipynb
├── ner_finetuning.ipynb
├── results.csv
├── entity_metrics.csv
├── entity_length_analysis.png
├── confusion_matrix.png
├── error_analysis.md
├── information_extraction.py
└── reflection.md
```

---

## 2. Hướng dẫn chạy

```bash
# 1. Chạy Baseline (Token Features + Logistic Regression)
python baseline_ner.py

# 2. Thực thi notebook Tokenization & Label Alignment
python -m jupyter nbconvert --to notebook --execute --inplace tokenizer_alignment.ipynb

# 3. Thực thi notebook Fine-tuning bert-base-cased & Evaluation
python -m jupyter nbconvert --to notebook --execute --inplace ner_finetuning.ipynb

# 4. Chạy pipeline Information Extraction (Option A — News) & đánh giá trên 30 câu
python information_extraction.py
```

---

## 3. Tóm tắt kết quả thực nghiệm (CoNLL-2003 Test Set)

### Baseline vs. Pretrained Transformer ([results.csv](file:///d:/hus/NLP/lab9/results.csv))

| Model | Evaluation Level | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: |
| Baseline (Token Features + Logistic Regression) | Entity-level | 0.6726 | 0.7245 | **0.6976** |
| Pretrained Transformer (`bert-base-cased`) | Entity-level | 0.9086 | 0.9231 | **0.9158** |
| Baseline (Token Features + Logistic Regression) | Token-level (non-O) | 0.7792 | 0.7606 | 0.7698 |
| Pretrained Transformer (`bert-base-cased`) | Token-level (non-O) | 0.9194 | 0.9340 | 0.9266 |

### Kết quả theo loại thực thể ([entity_metrics.csv](file:///d:/hus/NLP/lab9/entity_metrics.csv))

| Entity | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `PER` | 0.9687 | 0.9579 | 0.9633 | 1615 |
| `ORG` | 0.8882 | 0.9181 | 0.9029 | 1661 |
| `LOC` | 0.9296 | 0.9358 | 0.9327 | 1666 |
| `MISC` | 0.7793 | 0.8248 | 0.8014 | 702 |

### Information Extraction (Option A — News, 30 câu có Gold Annotations)
- **Entity-level:** `Precision = 0.9114`, `Recall = 0.9114`, `F1 = 0.9114` (`TP=72`, `FP=7`, `FN=7`).

---

## 4. Individual Learning Check (Section 31)

1. **Sequence classification khác token classification như thế nào?**  
   Sequence classification ánh xạ cả chuỗi $X \rightarrow y$ (1 nhãn cho toàn câu thông qua `[CLS]`), còn token classification ánh xạ $(x_1, \dots, x_T) \rightarrow (y_1, \dots, y_T)$ (mỗi token có một nhãn riêng).
2. **BIO tagging dùng để làm gì?**  
   Biểu diễn cả **loại thực thể** (`PER`, `ORG`, `LOC`, `MISC`) lẫn **ranh giới thực thể** (bắt đầu và bên trong span nhiều từ).
3. **`B-PER` khác `I-PER` như thế nào?**  
   `B-PER` đánh dấu token **bắt đầu** của một thực thể Person, còn `I-PER` đánh dấu các token **tiếp theo bên trong** thực thể Person đó — giúp tách hai thực thể `PER` đứng liền kề nhau.
4. **Tại sao tokenizer gây ra label alignment problem?**  
   Dataset NER gán nhãn theo **word**, nhưng subword tokenizer (WordPiece/BPE) tách một word thành nhiều subword tokens (ví dụ `playing` → `play`, `##ing`), làm lệch độ dài và vị trí giữa chuỗi words và chuỗi token IDs.
5. **`IGNORE` trong loss có ý nghĩa gì?**  
   `IGNORE` (`-100`) không xóa token khỏi đầu vào; token đó vẫn tham gia Self-Attention, nhưng nhãn tại vị trí đó được bỏ qua khi tính `CrossEntropyLoss`.
6. **Tại sao NER không nên chỉ đánh giá bằng token accuracy?**  
   Vì hơn 80% token trong văn bản là nhãn `O`, nên mô hình chỉ đoán toàn `O` vẫn đạt token accuracy rất cao (~83%) dù không nhận diện được thực thể nào.
7. **Entity-level F1 khác token-level F1 như thế nào?**  
   Token-level F1 chấm từng token độc lập, còn Entity-level F1 yêu cầu **khớp chính xác toàn bộ span (start, end) và loại thực thể**; sai 1 token ở biên sẽ bị tính cả 1 FP và 1 FN.
8. **Vì sao entity boundary khó?**  
   Thực thể dài thường chứa giới từ, số, dấu câu hoặc thực thể con lồng bên trong (ví dụ `"University of California Berkeley"`, `"1995 World Cup"`), dễ bị ngắt sớm hoặc mở rộng quá mức.
9. **Vì sao contextual representation hữu ích cho NER?**  
   Giúp phân biệt cùng một bề mặt từ (như `"Barcelona"`, `"Washington"`) là `LOC`, `ORG` hay `PER` dựa vào ngữ cảnh xung quanh trong câu.
10. **NER có thể được sử dụng như thế nào trong Information Extraction?**  
    NER là bước trung gian trích xuất các thực thể có tên từ văn bản phi cấu trúc (raw text) để chuyển thành dữ liệu có cấu trúc (JSON `{PERSON, ORG, LOCATION}`), phục vụ tìm kiếm, lập chỉ mục hoặc xây dựng Knowledge Graph.
