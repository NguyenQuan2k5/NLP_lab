# Error Analysis & Quantitative Evaluation (LAB 08)

---

## 1. Application — Sentiment Classification (IMDb)

Mô hình chính được đánh giá là `BERT_FineTuned` (`bert-base-uncased`, `max_length = 128`, `train = 4,000`, `val = 1,000`, `test = 2,000`).

| Metric | Giá trị |
|---|---:|
| **Accuracy** | **0.8700** (87.00%) |
| **Precision** | **0.8768** (87.68%) |
| **Recall** | **0.8610** (86.10%) |
| **F1-score** | **0.8688** (86.88%) |

Xem trực quan hóa ma trận nhầm lẫn tại [confusion_matrix.png](file:///d:/hus/NLP/lab8/lab08/confusion_matrix.png). Mô hình cân bằng tương đối tốt giữa Precision và Recall trên tập kiểm thử cân bằng (1,000 negative / 1,000 positive), tuy vẫn còn 260 mẫu dự đoán sai (chủ yếu do giới hạn độ dài 128 token và các cấu trúc ngôn ngữ phức tạp).

---

## 2. Error Analysis (False Positives, False Negatives & High-Confidence Errors)

Dưới đây là 8 mẫu lỗi tiêu biểu trên tập test IMDb:

| # | Nhóm lỗi | Text (trích đoạn) | True | Pred | Confidence | Error type | Hypothesis (Giả thuyết nguyên nhân) |
|---|---|---|---:|---:|---:|---|---|
| 1 | **False Positive** | *"The discussion has been held a thousand times. Is the 'Merchant of Venice' antisemitic? (I think it is.) Isn't it unfair to always point out this little bit of antisemitism in an otherwise great piece of art?..."* | `0` (neg) | `1` (pos) | `0.9462` | `context` / `ambiguous sentiment` | Các cụm khen ngợi vở kịch gốc (*"great piece of art"*, *"world's greatest playwright"*) xuất hiện dày đặc ở phần đầu, khiến mô hình đánh giá tích cực dù người viết đang phê phán bản phim/cách thể hiện ở phần sau (bị cắt bởi `max_length=128`). |
| 2 | **False Positive** | *"I was rather disappointed. The first Tetsuo made me an INSTANT Tsukamoto fan... It was fresh, innovative... I rather enjoy having a movie be in your face..."* | `0` (neg) | `1` (pos) | `0.7957` | `long-range dependency` | Câu đầu nêu sự thất vọng (*"disappointed"*) với phần phim hiện tại, nhưng ngay sau đó người viết dành nhiều câu khen phần 1 (*"fresh, innovative, enjoy"*). Tín hiệu tích cực về phần 1 lấn át đánh giá tiêu cực về bộ phim đang xét. |
| 3 | **False Positive** | *"When the film started I got the feeling this was going to be something special. The acting and camera work were undoubtedly good... However, as the film went on, the plot never appeared to takeoff..."* | `0` (neg) | `1` (pos) | `0.6307` | `long-range dependency` / `context` | Cấu trúc mở đầu khen – sau mới chê (*"However..."*). Với `max_length=128`, phần chê chi tiết ở nửa sau review bị cắt bớt hoặc có trọng số yếu hơn loạt từ tích cực ở đầu câu. |
| 4 | **False Negative** | *"The lovely, yet lethal Alexandra (stunning statuesque blonde beauty Stacie Randall...) must find a magic amulet so her evil demonic master Faust can cross over..."* | `1` (pos) | `0` (neg) | `0.9893` | `domain-specific expression` | Review tóm tắt cốt truyện phim kinh dị/hành động nên chứa nhiều từ mang nghĩa tiêu cực bề mặt (*"lethal"*, *"evil"*, *"demonic"*, *"pitifully"*). Mô hình nhầm ngôn ngữ mô tả nội dung phim với cảm xúc chê bai. |
| 5 | **False Negative** | *"The filming is cheesy. Some of the actors overact... But... This movie is in the mode of the psychological dramas of the 50s. It is a morality play..."* | `1` (pos) | `0` (neg) | `0.9856` | `ambiguous sentiment` | Người viết thừa nhận nhược điểm bề mặt ở 3 câu đầu (*"cheesy"*, *"overact"*, *"unexplained"*) trước khi chuyển hướng bằng *"But..."* để khen chiều sâu tâm lý. Mô hình bị chi phối bởi các tính từ tiêu cực đầu đoạn. |
| 6 | **False Negative** | *"My family and I normally do not watch local movies for the simple reason that they are poorly made, they lack the depth... The trailer of 'Nasaan ka man' caught my attention... The movie exceeded our expectations."* | `1` (pos) | `0` (neg) | `0.9089` | `negation` / `context` | Định kiến phủ định chung ở đầu đoạn (*"do not watch"*, *"poorly made"*, *"lack the depth"*) tạo tín hiệu tiêu cực mạnh trước khi bước ngoặt tích cực (*"exceeded our expectations"*) xuất hiện. |
| 7 | **High-Conf Error** | *"This movie changed my life! Hogan's performance was nothing short of incredible, and I still haven't recovered from his exclusion from the 1990 Oscar nominations... brilliant writing and direction..."* | `0` (neg) | `1` (pos) | `0.9983` | `sarcasm` | **Mỉa mai (sarcasm):** Người viết dùng hàng loạt từ khen cực đoan (*"changed my life"*, *"incredible"*, *"Oscar nominations"*, *"brilliant"*) để châm biếm một bộ phim rất tệ. Không có ngữ cảnh ngoài hoặc nhận diện châm biếm, BERT dự đoán positive với độ tự tin 99.83%. |
| 8 | **High-Conf Error** | *"I just saw this for the first time in 10 or 15 years... In some ways, it was better than I remembered... in other, it was MUCH worse. First of all, there's the music. It's just plain awful..."* | `1` (pos) | `0` (neg) | `0.9980` | `long-range dependency` / `label ambiguity` | Nửa đầu tập trung chê phần âm nhạc (*"MUCH worse"*, *"plain awful"*, *"annoying"*), còn các lý do khiến người viết chấm điểm cao lại nằm ở phần sau của bài review dài (vượt quá 128 token). |

---

## 3. Confidence Analysis

Kết quả phân nhóm độ tự tin ($\text{confidence} = \max \text{softmax}(\text{logits})$) trên 2,000 mẫu test IMDb (xem biểu đồ [confidence_analysis.png](file:///d:/hus/NLP/lab8/lab08/confidence_analysis.png)):

| Confidence Bucket | Số mẫu (`count`) | Accuracy |
|---|---:|---:|
| **Low (`< 0.70`)** | 124 | **50.00%** |
| **Medium (`0.70 - 0.90`)** | 188 | **62.23%** |
| **High (`>= 0.90`)** | 1,688 | **92.48%** |

**Nhận xét (`confidence != correctness`):**
- Nhìn chung, nhóm `High confidence` có độ chính xác cao nhất (`92.48%`), cao hơn rõ rệt so với nhóm `Medium` (`62.23%`) và `Low` (`50.00%` — tương đương đoán ngẫu nhiên).
- Tuy nhiên, **confidence cao không đồng nghĩa tuyệt đối với prediction đúng**: vẫn có khoảng **7.52%** trong nhóm `High confidence` (~127 mẫu trên 1,688 mẫu) bị dự đoán sai, thậm chí đạt mức tự tin `> 0.997` như các trường hợp mỉa mai (`sarcasm`) hoặc bị cắt cụt thông tin (`max_length = 128`). Điều này chứng minh xác suất softmax chỉ phản ánh mức độ chắc chắn của mô hình dựa trên đặc trưng nó nhìn thấy, không đảm bảo tính đúng đắn thực sự.

---

## 4. Trả lời các câu hỏi bắt buộc (Section 28: Observation → Evidence → Interpretation)

### Q1. Model nào hưởng lợi nhiều hơn khi training data ít?
- **Observation:** Khi giảm dữ liệu huấn luyện xuống còn 10% (400 mẫu), `BERT_FineTuned` vẫn giữ được hiệu năng cao, trong khi `Transformer_Scratch` giảm mạnh.
- **Evidence:** Từ [results.csv](file:///d:/hus/NLP/lab8/lab08/results.csv) và [data_efficiency.png](file:///d:/hus/NLP/lab8/lab08/data_efficiency.png), ở mức 10% dữ liệu, `BERT_FineTuned` đạt **Accuracy = 0.8380 / F1 = 0.8337** (chỉ giảm 3.2% Accuracy so với mức 100% là 0.8700), còn `Transformer_Scratch` tụt xuống **Accuracy = 0.5490 / F1 = 0.6152** (giảm 17.0% Accuracy so với mức 100% là 0.7190).
- **Interpretation:** **Pretrained model hưởng lợi nhiều hơn rõ rệt khi dữ liệu ít**, vì tri thức ngôn ngữ và biểu diễn ngữ cảnh đã được học sẵn trong giai đoạn pretraining (MLM), nên 400 mẫu chỉ cần để tinh chỉnh ranh giới phân loại thay vì học từ vựng và ngữ pháp từ đầu.

### Q2. Nếu pretrained model tốt hơn from-scratch, điều đó chứng minh điều gì?
- **Observation:** Trên cùng tập dữ liệu IMDb (4,000 mẫu train, 2,000 mẫu test, `max_length = 128`), `BERT_FineTuned` vượt trội hoàn toàn so với `Transformer_Scratch`.
- **Evidence:** `BERT_FineTuned` đạt **Accuracy = 0.8700, F1 = 0.8688**, cao hơn +15.10 điểm % Accuracy và +15.76 điểm % F1 so với `Transformer_Scratch` (**Accuracy = 0.7190, F1 = 0.7112**).
- **Interpretation:** Điều này chứng minh **biểu diễn ngôn ngữ học được từ pretraining (pretrained contextual representation)** giúp mô hình nắm bắt ngữ nghĩa, cú pháp và sắc thái từ vựng tốt hơn nhiều so với việc chỉ học biểu diễn từ dữ liệu downstream giới hạn, ngay cả khi cả hai đều dùng kiến trúc Transformer Encoder.

### Q3. Nếu frozen model gần bằng fine-tuned model, điều đó có ý nghĩa gì?
- **Observation & Evidence:** Trong thí nghiệm của chúng ta, `BERT_Frozen` đạt **Accuracy = 0.7955, F1 = 0.7958**, thấp hơn `BERT_FineTuned` (`0.8700 / 0.8688`) là 7.45% — tức không quá gần nhau, nhưng `BERT_Frozen` vẫn đạt ~80% dù không cập nhật bất kỳ trọng số nào của encoder.
- **Interpretation:** Nếu trong một bài toán khác mà frozen model tiệm cận fine-tuned model, điều đó có nghĩa là **biểu diễn `[CLS]` tĩnh từ pretraining đã phân tách tuyến tính khá tốt cho tác vụ downstream đó**, nên chỉ cần huấn luyện lớp linear head mà không cần tốn chi phí cập nhật toàn bộ encoder.

### Q4. Nếu fine-tuning tốt hơn frozen model rất nhiều, điều đó gợi ý điều gì?
- **Observation:** `BERT_FineTuned` vượt `BERT_Frozen` đáng kể trên tập test IMDb.
- **Evidence:** `BERT_FineTuned` đạt **F1 = 0.8688** so với **F1 = 0.7958** của `BERT_Frozen` (chênh lệch **+7.30 điểm % F1** và **+7.45 điểm % Accuracy**).
- **Interpretation:** Điều này gợi ý rằng **biểu diễn tổng quát từ pretraining (MLM) chưa tối ưu trực tiếp cho đặc thù phân loại cảm xúc phim dài**; việc mở khóa và cập nhật các tầng attention trong encoder (fine-tuning) giúp mô hình điều chỉnh trọng số để tập trung vào các tín hiệu cảm xúc, phủ định và cấu trúc diễn ngôn đặc trưng của tác vụ downstream.

### Q5. Nếu performance giảm mạnh trên domain khác, nguyên nhân có thể là gì?
- **Observation:** Trong Experiment 5, khi đánh giá `BERT_FineTuned` (train trên IMDb) lên domain khác (`Amazon Polarity`), hiệu năng đạt **Accuracy = 0.9185, F1 = 0.9197** (thực tế cao hơn IMDb `0.8700` do review sản phẩm Amazon ngắn hơn, ít bị cắt ở `max_length=128` và từ ngữ khen/chê trực diện hơn).
- **Interpretation (trường hợp tổng quát khi performance giảm mạnh trên domain khác):** Khi chuyển sang domain khác biệt sâu hơn (ví dụ từ review phim sang văn bản y sinh, pháp lý hoặc tin tức tài chính), hiệu năng thường giảm mạnh do: (1) **phân phối từ vựng và thuật ngữ chuyên ngành thay đổi** (domain-specific expressions / rare words), (2) **cách biểu đạt sắc thái hoặc cấu trúc câu khác biệt**, và (3) mô hình đã fine-tune bị **overfit nhẹ vào đặc trưng bề mặt của domain nguồn** (catastrophic forgetting một phần tri thức tổng quát). Vì vậy, pretrained model **không** đồng nghĩa với việc hiểu mọi domain như nhau.

### Q6. Nếu sequence length tăng nhưng performance gần như không đổi trong khi training time tăng mạnh, có nên tiếp tục tăng sequence length không?
- **Observation & Evidence:** Trong Experiment 4 trên IMDb, khi tăng `max_length` từ `64` → `128` → `256`:
  - Accuracy tăng `0.8175` → `0.8700` → `0.9200` (tăng rõ rệt vì review IMDb thường dài hơn 128 token).
  - Tuy nhiên, thời gian huấn luyện tăng mạnh từ `75.08s` → `102.18s` → `170.71s`, và Peak GPU Memory tăng lên `5,294.3 MB` ở `256` (do độ phức tạp Self-Attention là $O(T^2)$).
- **Interpretation:** Nếu đến ngưỡng mà **performance bão hòa (gần như không đổi)** trong khi training time và bộ nhớ tăng theo bậc hai $O(T^2)$, **không nên tiếp tục tăng sequence length**, vì lợi ích biên (marginal gain) không bù đắp được chi phí tính toán và bộ nhớ; thay vào đó nên giữ ngưỡng $T$ vừa đủ bao phủ phần lớn thông tin cốt lõi của văn bản.
