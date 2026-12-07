# Reflection & Curriculum Progression (Sections 19–22, 25, 27, 35)

## 1. Tổng hợp kết quả các Experiments

### Experiment 2: Number of Attention Heads ($d_{\text{model}} = 128$)
| Heads | $d_k$ | Parameters | Training time | Accuracy | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 128 | 2,052,738 | 35.75s | 0.8028 | 0.8128 |
| 2 | 64 | 2,052,738 | 35.21s | 0.7986 | 0.8060 |
| 4 | 32 | 2,052,738 | 34.73s | 0.8032 | 0.8085 |
| 8 | 16 | 2,052,738 | 34.58s | 0.7990 | 0.8074 |

- **Tăng số heads có đồng nghĩa với tăng representation dimension không?** Không. Tổng số tham số (`2,052,738`) và chiều biểu diễn $d_{\text{model}} = 128$ giữ nguyên hoàn toàn.
- **Khi $d_{\text{model}}$ cố định, tăng số heads làm $d_k$ thay đổi như thế nào?** $d_k = d_{\text{model}} / n_{\text{heads}}$ giảm tỷ lệ nghịch (`128 → 64 → 32 → 16`). Nếu `n_heads` quá lớn, mỗi head có không gian con quá nhỏ, không nhất thiết cải thiện Accuracy/F1.

### Experiment 3: Attention Head Diversity ([attention_heads.png](file:///d:/hus/NLP/lab7/attention_heads.png))
- Quan sát trên câu `"The movie was not good at all, I really hated the boring plot."`, pairwise cosine similarity giữa 4 heads dao động từ **`0.1950`** (Head 1 vs Head 2) đến **`0.5055`** (Head 3 vs Head 4).
- **Nhận xét:** Các head thực sự học được các pattern khác nhau: một số head tập trung mạnh vào một vài từ khóa cụ thể (entropy thấp hơn), trong khi head khác phân tán hơn qua nhiều vị trí; Head 3 và Head 4 có mức độ tương đồng trung bình (`0.5055`) nhưng không hoàn toàn redundant.

### Experiment 4: Transformer vs LSTM (`max_len=128`, `embed_dim=128`)
| Model | Parameters | Training time | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LSTM | 2,052,354 | 26.84s | 0.7998 | 0.8280 | 0.7568 | 0.7908 |
| Transformer | 2,052,738 | 34.73s | 0.8032 | 0.7873 | 0.8308 | 0.8085 |

- **Sự khác biệt về performance xuất phát từ đâu?** Với cùng số lượng tham số (~2.05M) và cùng tập dữ liệu/split/optimizer, Transformer đạt F1 cao hơn (`0.8085` vs `0.7908`) nhờ khả năng **tương tác trực tiếp giữa mọi cặp token** qua Self-Attention (giảm suy giảm thông tin đường dài so với hidden state tuần tự của LSTM) kết hợp với **Residual + LayerNorm** và **FFN**.

### Experiment 5: Sequence Length (`n_heads=4, d_model=128`)
| Length | Tokens retained | Attention memory ($T^2$) | Training time | Accuracy | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 20.63% | 1,024 | 10.28s | 0.6932 | 0.7259 |
| 64 | 39.62% | 4,096 | 10.29s | 0.7464 | 0.7496 |
| 128 | 69.01% | 16,384 | 11.29s | 0.8032 | 0.8085 |
| 256 | 89.96% | 65,536 | 32.45s | 0.8430 | 0.8432 |

- **Tại sao Transformer không đơn giản giải quyết mọi vấn đề bằng cách tăng sequence length?** Khi tăng $T$ gấp đôi từ `128 → 256`, số phần tử trong ma trận attention tăng gấp 4 lần (`16,384 → 65,536`) theo độ phức tạp $O(T^2)$, kéo theo thời gian huấn luyện tăng gần 3× (`11.29s → 32.45s`) và tiêu tốn bộ nhớ GPU nhanh chóng.

### Experiment 6: Pooling Strategy (`max_len=128`)
| Pooling | Accuracy | F1 | Training time |
| :--- | :---: | :---: | :---: |
| Mean | 0.8032 | 0.8085 | 34.73s |
| CLS-style | 0.8038 | 0.8006 | 17.53s |

- **Cách lấy sequence representation có ảnh hưởng tới classification không?** Có. `Mean pooling` tổng hợp thông tin đồng đều từ tất cả token hợp lệ nên đạt F1 cao hơn (`0.8085` vs `0.8006`) khi huấn luyện từ đầu với 1 layer; trong khi `CLS-style pooling` chỉ dựa vào một token đặc biệt ở vị trí 0, cần dữ liệu lớn hoặc nhiều layer (như BERT) để học cách nén thông tin toàn câu vào `[CLS]`.

---

## 2. So sánh toàn bộ LAB 04 → LAB 07 (Section 27)

| Property | TF-IDF | Avg Word2Vec | LSTM | Attention | Transformer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sparse | v | | | | |
| Dense | | v | v | v | v |
| Word order | Limited | x | v | v | v* |
| Context-dependent | x | x | v | v | v |
| Direct token interaction | x | x | Limited | v | v |
| Sequential computation | | | v | | |
| Parallelizable | v | v | Limited | v | v |
| Long-range interaction | Limited | x | Difficult | Improved | Improved |
| Attention | x | x | x | v | v |
| Positional information | | | Implicit | Required | Required |
| Cost with sequence length | | | ~linear | $O(T^2)$ | $O(T^2)$ |

### Chuỗi tiến hóa & Limitation qua từng LAB:

- **TF-IDF** → *Limitation:* Biểu diễn thưa (sparse), chiều lớn bằng kích thước từ vựng, không nắm bắt được ngữ nghĩa (synonym/semantic similarity) và mất thứ tự từ.
- **Word2Vec** → *Limitation:* Biểu diễn dày (dense) có ngữ nghĩa, nhưng là static embedding (mỗi từ chỉ có 1 vector cố định bất kể ngữ cảnh) và khi lấy trung bình (Avg Word2Vec) thì mất hoàn toàn thứ tự từ.
- **LSTM** → *Limitation:* Mô hình hóa được thứ tự và ngữ cảnh phụ thuộc vị trí, nhưng xử lý tuần tự theo timestep nên khó song song hóa và gặp khó khăn với phụ thuộc đường dài (long-range dependencies).
- **Attention** → *Limitation:* Cho phép tương tác trực tiếp giữa mọi token và song song hóa tốt, nhưng chỉ là một cơ chế tính trọng số — tự thân nó không có thông tin vị trí, không có biến đổi phi tuyến sâu (FFN) hay chuẩn hóa/residual để xếp chồng thành kiến trúc sâu.
- **Transformer** → *Remaining limitation:* Kết hợp Attention + Positional Encoding + FFN + Residual/LayerNorm thành kiến trúc hoàn chỉnh, nhưng vẫn còn hạn chế về chi phí bộ nhớ/tính toán bậc hai $O(T^2)$ theo độ dài chuỗi, và khi huấn luyện từ đầu (from scratch) trên tập dữ liệu vừa/nhỏ dễ gặp overfitting và xử lý kém các cấu trúc phức tạp (phủ định, mỉa mai).

---

## 3. Mạch nối LAB 07 → LAB 08 (Section 35)

Ở LAB 07, Transformer vẫn được huấn luyện **từ đầu (from scratch)** trên 12,000 mẫu IMDb, nên vốn từ và khả năng hiểu ngữ pháp/phủ định/tương phản còn hạn chế (như thấy ở lỗi `Negation` và `Idx=23`). Điều này tạo động lực tự nhiên cho **LAB 08 (Pretrained Transformer / BERT)**: thay vì học embedding và các khối Transformer từ đầu trên tập dữ liệu nhỏ, ta sử dụng mô hình Transformer đã được pretrain trên kho văn bản khổng lồ rồi fine-tune cho bài toán cụ thể, nơi `[CLS]`, Positional Encoding, Multi-Head Self-Attention, FFN và Residual/LayerNorm đều đã được học sẵn biểu diễn ngôn ngữ phong phú.
