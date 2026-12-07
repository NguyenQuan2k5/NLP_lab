# Error Analysis & Model Behavior (Sections 23, 26, 29)

## 1. Learning Curves & Confusion Matrix (Section 29)

Dựa trên biểu đồ [learning_curves.png](file:///d:/hus/NLP/lab7/learning_curves.png) và [confusion_matrix.png](file:///d:/hus/NLP/lab7/confusion_matrix.png) (8 epochs, `max_len=128`, `d_model=128`, `n_heads=4`):
- **Convergence:** Cả Transformer và LSTM đều hội tụ ổn định trong 8 epochs; `train_loss` giảm đều qua các epoch.
- **Overfitting nhẹ:** Sau khoảng epoch 3–4, `train_loss` tiếp tục giảm mạnh trong khi `val_loss` bắt đầu đi ngang hoặc tăng nhẹ — dấu hiệu overfitting trên tập từ vựng 15,000 từ khi huấn luyện từ đầu (from scratch) trên 12,000 mẫu. Việc lưu checkpoint theo `best_val_f1` giúp chọn được mô hình tổng quát tốt nhất trên tập validation.
- **Test Set Performance (Transformer `n_heads=4`):** Accuracy = `0.8032`, Precision = `0.7873`, Recall = `0.8308`, F1 = `0.8085`.

---

## 2. Qualitative Application Tests (Section 23)

Kiểm thử mô hình Transformer trên 5 dạng câu bắt buộc:

| Loại câu | Input | Dự đoán | Probability | Top Attended Tokens | Nhận xét |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Câu ngắn** | `"I really enjoyed this movie."` | Positive | `0.9991` | `enjoyed` (0.4715), `i` (0.1761), `movie` (0.1378) | Mô hình nhận diện chính xác từ mang cảm xúc tích cực `enjoyed`. |
| **Câu dài** | `"The cinematography and soundtrack were breathtaking throughout..."` | Positive | `0.9357` | `throughout` (0.1219), `cinematography` (0.0918), `engaged` (0.0583) | Tổng hợp tốt ngữ cảnh tích cực dù có cụm tương phản ở cuối (*"despite a few slow scenes"*). |
| **Negation** | `"This movie was not good at all and I did not enjoy the story."` | **Positive** *(Sai)* | `0.8741` | `at` (0.1178), `enjoy` (0.1163), `did` (0.1157), `not` (0.1015), `good` (0.0893) | **Lỗi phủ định:** Dù `not` có mặt trong top attention, mô hình 1-layer với mean pooling vẫn bị chi phối bởi các từ tích cực riêng lẻ (`enjoy`, `good`). |
| **Contrast** | `"The visual effects were stunning, however the plot was painfully boring and predictable."` | Negative | `0.9995` | `plot` (0.1418), `effects` (0.1299), `stunning` (0.1178), `predictable` (0.1146), `boring` (0.1116) | Nhận diện đúng vế phủ định/tương phản sau `however` (`boring`, `predictable`). |
| **Ambiguous** | `"It was an unusual film with strange pacing that some viewers might appreciate while others will dislike."` | Positive | `0.9995` | `unusual` (0.1467), `pacing` (0.0943), `will` (0.0855), `strange` (0.0800), `dislike` (0.0757) | Câu trung tính/mơ hồ nhưng bị ép vào 1 trong 2 nhãn nhị phân với xác suất rất cao. |

---

## 3. Phân tích mẫu Đúng & Sai trên IMDb Test Set (Section 26)

### 3.1. 3 Mẫu Dự đoán Đúng (Correct)

1. **Sample `Idx=0` — True: `Positive (1)` | Pred: `Positive (1)` | `Prob(pos) = 0.9999`**
   - *Trích đoạn:* `"Wow....it's been a long time since I've last seen such a hilarious movie like this one!!!!! ... fell in love with the beauty and the acting skills of Catherine Deneuve..."`
   - *Top attended tokens:* `doubts` (0.0660), `wow` (0.0338), `i've` (0.0305), `lucky` (0.0250), `beautiful` (0.0237).
   - *Nhận xét:* Các từ cảm thán và khen ngợi (`wow`, `beautiful`, `lucky`) nhận attention cao và đồng thuận rõ ràng về sắc thái tích cực.

2. **Sample `Idx=1` — True: `Negative (0)` | Pred: `Negative (0)` | `Prob(pos) = 0.0113`**
   - *Trích đoạn:* `"No,no,no. That is my advice to you if you are wanting to see this film. Anthony Perkins is the one and ONLY Norman Bates... This just seems like a colorized version of Psycho..."`
   - *Top attended tokens:* `dull` (0.0753), `justice` (0.0596), `mildly` (0.0427), `original` (0.0323), `psycho` (0.0277).
   - *Nhận xét:* Từ `dull` nằm trong đoạn review và nhận trọng số attention cao nhất (0.0753), phù hợp với nhãn tiêu cực.

3. **Sample `Idx=2` — True: `Positive (1)` | Pred: `Positive (1)` | `Prob(pos) = 0.9998`**
   - *Trích đoạn:* `"This superb 40's post war classic, tends to be overlooked these days. When it was released in 1945, it cleaned up at the 1946 Oscars..."`
   - *Top attended tokens:* `harold` (0.0429), `magnificent` (0.0365), `cleaned` (0.0308), `where` (0.0296), `actor` (0.0268).
   - *Nhận xét:* Mô hình bắt được tính từ tích cực mạnh (`magnificent`) và bối cảnh khen ngợi giải thưởng.

---

### 3.2. 5 Mẫu Dự đoán Sai (Incorrect)

1. **Sample `Idx=10` (Contrast & Negation) — True: `Positive (1)` | Pred: `Negative (0)` | `Prob(pos) = 0.1088`**
   - *Trích đoạn:* `'"The United States of Leland" is a terrific movie. It is not one that will leave you with a nice, pleasant ending, but...'`
   - *Top attended tokens:* `bad` (0.0585), `looked` (0.0567), `fill` (0.0522), `leave` (0.0360), `alley` (0.0277).
   - *Phân tích:* Review khen bộ phim (`terrific movie`) nhưng mô tả nội dung buồn/u ám (*"not one that will leave you with a nice, pleasant ending"*). Sự xuất hiện của từ `bad` và phủ định `not ... nice, pleasant` khiến mô hình hiểu nhầm thành chê bai.

2. **Sample `Idx=23` (Sarcasm / Negation / Rare structure) — True: `Negative (0)` | Pred: `Positive (1)` | `Prob(pos) = 0.9989`**
   - *Trích đoạn:* `"Why this worthless piece of French cinema has garnered any sort of attention, other than negative, is beyond me. Don't bother renting this one. It shouldn't have even come into this country."`
   - *Top attended tokens:* `french` (0.0983), `sort` (0.0901), `attention` (0.0655), `worthless` (0.0620), `shouldn't` (0.0508).
   - *Phân tích:* Câu rất ngắn nhưng dùng cấu trúc tu từ (*"Why ... has garnered any sort of attention ... is beyond me"*). Dù `worthless` và `shouldn't` xuất hiện trong top attention, `french`, `sort`, `attention` lại chiếm trọng số cao hơn và kéo dự đoán về Positive.

3. **Sample `Idx=24` (Noise / Domain-specific ratings & Contrast) — True: `Positive (1)` | Pred: `Negative (0)` | `Prob(pos) = 0.4580`**
   - *Trích đoạn:* `"I'd honestly give this movie a solid 7.5, but I clicked 10 to try to offset the 5 pages of imbecilic, unjustified 1-star reviews. This is an interesting story, all of the acting is good to very good..."`
   - *Top attended tokens:* `1` (0.0702), `explain` (0.0574), `glad` (0.0464), `irrelevant` (0.0397), `5` (0.0293).
   - *Phân tích:* Tác giả nhắc đến các đánh giá tiêu cực của người khác (`1-star reviews`, `imbecilic`, `irrelevant`) để bảo vệ bộ phim. Mô hình không phân biệt được đối tượng bị phê phán (review của người khác vs bộ phim) và chú ý mạnh vào token `1` (0.0702) và `irrelevant` (0.0397).

4. **Sample `Idx=34` (Contrast & Truncation) — True: `Positive (1)` | Pred: `Negative (0)` | `Prob(pos) = 0.1388`**
   - *Trích đoạn:* `"A nice and pleasant movie full of meditteranean sceneries... One thing i didn't like at all though, is that the m..."`
   - *Top attended tokens:* `bad` (0.0736), `terrible` (0.0650), `tried` (0.0410), `weren't` (0.0291), `irene` (0.0264).
   - *Phân tích:* Đoạn đầu khen phim, đoạn giữa nêu một điểm trừ nhỏ (*"One thing i didn't like"*), nhưng mô hình bị chi phối bởi các từ `bad`, `terrible`, `weren't` và có thể bị mất phần kết luận tích cực ở cuối do giới hạn `max_len=128` (**truncation**).

5. **Sample `Idx=35` (Concession / Contrast) — True: `Positive (1)` | Pred: `Negative (0)` | `Prob(pos) = 0.0013`**
   - *Trích đoạn:* `"Okay, I think we're all agreed that Michael Jackson was the low point. And the special effects too. But, please, keep in mind that this was NOT a big-budget film... However, I thought..."`
   - *Top attended tokens:* `waste` (0.1425), `angela` (0.0892), `weak` (0.0813), `bad` (0.0295), `fun` (0.0264).
   - *Phân tích:* Người viết thừa nhận các điểm yếu ở đầu bài (*low point*, *weak*, *waste*) trước khi chuyển hướng bằng `But` và `However`. Với `max_len=128`, phần mở đầu nhượng bộ chiếm tỷ trọng lớn khiến mô hình dự đoán Negative với độ tự tin rất cao.

---

## 4. Lưu ý quan trọng: Attention $\neq$ Explanation

Qua các ví dụ trên (đặc biệt là `Idx=23` và câu `Negation`), có thể thấy:
- Nhiều từ quan trọng (`worthless`, `shouldn't`, `not`, `good`) **có xuất hiện** trong top attention weights, nhưng điều đó không đảm bảo mô hình đưa ra dự đoán đúng theo logic ngôn ngữ của con người.
- **Attention weights chỉ phản ánh `model behavior`** (mức độ phân phối trọng số giữa các token trong phép tổng hợp ngữ cảnh ở một layer/head cụ thể), **không phải `human interpretation`** hay lý do nhân quả duy nhất cho quyết định cuối cùng của classifier (vốn còn phụ thuộc vào phép chiếu $V$, FFN, LayerNorm, và Mean Pooling).
