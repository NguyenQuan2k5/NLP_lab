# Calculations & Theory — LAB 10 (Extractive Question Answering)

## 1. Calculation Exercise 1 — Start / End (Section 6)

### Trường hợp 1:
Context sau khi tokenize:
```text
Index:   0     1        2    3       4    5      6
Token: [The, capital, of, France, is, Paris, .]
```
- **Question:** `What is the capital of France?`
- **Answer:** `Paris`
- **Kết quả:**
  - `start = 5`
  - `end = 5` (vì `Paris` chỉ gồm 1 token tại vị trí index 5).

### Trường hợp 2:
Context: `The capital of France is Paris.`
- **Answer:** `capital of France`
- **Kết quả:**
  - `start = 1` (token `capital`)
  - `end = 3` (token `France`)
  - Span tương ứng: `tokens[1:4] = [capital, of, France]`.

---

## 2. Calculation Exercise 2 — Start Loss & QA Loss (Section 7 & 8)

Giả sử answer start position đúng là token `i = 5`. Phân phối xác suất dự đoán của model cho `start`:

| Position | Probability $P_{\text{start}}$ |
| :---: | :---: |
| 0 | 0.02 |
| 1 | 0.05 |
| 2 | 0.03 |
| 3 | 0.10 |
| 4 | 0.15 |
| **5** | **0.60** |
| 6 | 0.05 |

Kiểm tra tổng xác suất: $0.02 + 0.05 + 0.03 + 0.10 + 0.15 + 0.60 + 0.05 = 1.00$.

Tính Cross-Entropy Loss cho `start` (sử dụng logarit tự nhiên $\ln$, chuẩn PyTorch `nn.CrossEntropyLoss`):
$$L_{\text{start}} = -\ln(0.60) \approx 0.510826$$

*(Nếu dùng $\log_{10}$ thì $-\log_{10}(0.60) \approx 0.221849$).*

Giả sử tại vị trí kết thúc đúng `j = 5`, model dự đoán $P_{\text{end}}(5) = 0.75$:
$$L_{\text{end}} = -\ln(0.75) \approx 0.287682$$

Tổng QA Loss trung bình:
$$L = \frac{L_{\text{start}} + L_{\text{end}}}{2} = \frac{0.510826 + 0.287682}{2} \approx 0.399254$$

### Giải thích (Section 8): Vì sao cần hai prediction thay vì chỉ một prediction?
1. **Bản chất của Extractive QA là Span Prediction:** Câu trả lời không phải là một nhãn cố định cho cả chuỗi (Sequence Classification) hay một token đơn lẻ (Token Classification), mà là một **đoạn văn bản liên tục (contiguous span)** từ vị trí $i$ đến vị trí $j$ ($i \le j$) trong context.
2. **Độ dài thay đổi linh hoạt:** Một câu trả lời có thể dài 1 token (`Paris`), 3 tokens (`capital of France`), hoặc cả một mệnh đề dài. Một prediction duy nhất không thể biểu diễn đồng thời cả điểm bắt đầu lẫn điểm kết thúc.
3. **Hiệu quả tính toán:** Nếu dự đoán trực tiếp mọi cặp $(i, j)$ hợp lệ như một bài toán phân loại, số lớp sẽ là $O(T^2)$ với độ dài chuỗi $T$. Việc dùng hai classifier tuyến tính độc lập (`start_classifier` và `end_classifier`) trên contextual representations chỉ tốn $O(2T)$ tham số đầu ra, đơn giản và hiệu quả hơn nhiều.

---

## 3. Calculation Exercise 3 — Character Span vs Token Span (Section 12)

Cho context:
```text
The capital of France is Paris.
```

Bảng chỉ số ký tự (0-indexed):
```text
0:'T'  1:'h'  2:'e'  3:' '  4:'c'  5:'a'  6:'p'  7:'i'  8:'t'  9:'a' 10:'l'
11:' ' 12:'o' 13:'f' 14:' ' 15:'F' 16:'r' 17:'a' 18:'n' 19:'c' 20:'e' 21:' '
22:'i' 23:'s' 24:' ' 25:'P' 26:'a' 27:'r' 28:'i' 29:'s' 30:'.'
```

Với answer `"Paris"`:
1. **Index của ký tự đầu tiên của `Paris`:** `25` (`context[25] == 'P'`)
2. **Index của ký tự cuối của `Paris`:** `29` (`context[29] == 's'`; theo chuẩn Python half-open interval `[start, end)` thì `answer_end = 25 + len("Paris") = 30`)
3. **Answer span theo character:** `[25, 30)` (`context[25:30] == "Paris"`)
4. **Sau tokenization (ví dụ WordPiece trên cặp Question + Context):**
   - Input sequence có dạng: `[CLS] What is the capital of France ? [SEP] The capital of France is Paris . [SEP]`
   - Các token tương ứng của context bắt đầu sau `[SEP]` đầu tiên (ví dụ tại index 9).
   - Token tương ứng với `"Paris"` trong mô hình uncased là `"paris"` (hoặc `"Paris"` ở cased), có `offset_mapping = (25, 30)`.
5. **Start token (trong chuỗi đầy đủ `[CLS] Q [SEP] C [SEP]`):** `14` (tùy tokenizer: `[CLS]`=0, `What`=1, `is`=2, `the`=3, `capital`=4, `of`=5, `France`=6, `?`=7, `[SEP]`=8, `The`=9, `capital`=10, `of`=11, `France`=12, `is`=13, **`Paris`=14**, `.`=15, `[SEP]`=16).
6. **End token:** `14`.

**Lưu ý quan trọng:** Character offset (`25..30`) đếm từng ký tự tính từ đầu chuỗi `context`, trong khi token index (`14`) đếm vị trí subword token trong toàn bộ chuỗi đầu vào của Transformer (bao gồm cả `[CLS]`, question tokens, `[SEP]`). Nếu gán nhầm character offset làm label cho model, `CrossEntropyLoss` sẽ trỏ sai token hoặc vượt quá `max_length`.

---

## 4. Token-level F1 Calculation Example (Section 19)

Xét ví dụ tự tính với chuẩn hóa SQuAD (chuyển chữ thường, bỏ dấu câu, bỏ mạo từ `a/an/the`, tách khoảng trắng):

- **Gold:** `"the city of Paris"` $\xrightarrow{\text{normalize}}$ tokens = `["city", "of", "paris"]` ($|\text{gold}| = 3$)
- **Prediction:** `"Paris, France"` $\xrightarrow{\text{normalize}}$ tokens = `["paris", "france"]` ($|\text{pred}| = 2$)
- **Overlap tokens:** `["paris"]` ($\#\text{overlap} = 1$)

Tính các chỉ số:
- **Precision:**
  $$P = \frac{\#\text{overlap}}{\#\text{predicted}} = \frac{1}{2} = 0.50$$
- **Recall:**
  $$R = \frac{\#\text{overlap}}{\#\text{gold}} = \frac{1}{3} \approx 0.3333$$
- **F1:**
  $$F1 = \frac{2PR}{P + R} = \frac{2 \times 0.5 \times \frac{1}{3}}{0.5 + \frac{1}{3}} = \frac{\frac{1}{3}}{\frac{5}{6}} = \frac{2}{5} = 0.40$$
- **Exact Match (EM):** `0` (vì `"paris france" != "city of paris"`).

---

## 5. Phân biệt Extractive QA và RAG (Section 28) & Individual Learning Check (Section 33)

### Phân biệt Extractive QA và RAG:
- **Extractive QA (LAB 10):** Giả định **context đã được cung cấp sẵn** cùng với question (`(Question, Context) -> Answer span`). Mô hình chỉ cần đọc đoạn context đó và trích xuất vị trí `(start, end)` của câu trả lời nằm nguyên văn trong context.
- **RAG — Retrieval-Augmented Generation (LAB 12):** Trong thực tế, hệ thống không biết trước context nào chứa câu trả lời (có thể có hàng nghìn tài liệu). Do đó cần bước **Retriever** (LAB 11) để tìm Top-K tài liệu liên quan nhất từ kho dữ liệu, sau đó ghép làm context đưa vào **Generator / QA model** để tổng hợp hoặc trích xuất câu trả lời.

### Trả lời 12 câu hỏi Individual Learning Check (Section 33):
1. **Extractive QA khác classification như thế nào?** Classification gán 1 nhãn rời rạc cho toàn bộ chuỗi dựa trên `[CLS]`; Extractive QA dự đoán 2 vị trí `start` và `end` trên chuỗi token của context để trích xuất một đoạn văn bản làm câu trả lời.
2. **Tại sao QA cần start và end position?** Vì câu trả lời là một span liên tục có độ dài biến thiên; cần cả vị trí bắt đầu và kết thúc để xác định chính xác đoạn trích `context[start:end]`.
3. **Character offset khác token index như thế nào?** Character offset là vị trí ký tự tính từ đầu chuỗi văn bản gốc (`context`); token index là vị trí thứ tự của subword token sau khi tokenizer tách chuỗi (và thường ghép thêm `[CLS]`, question, `[SEP]`).
4. **Tại sao cần offset mapping?** Dataset (như SQuAD) cung cấp đáp án theo character offset (`answer_start`), còn Transformer tính loss theo token index. `offset_mapping` cho biết mỗi token tương ứng với khoảng ký tự `(char_start, char_end)` nào trong chuỗi gốc để ánh xạ chính xác hai hệ tọa độ này.
5. **`stride` dùng để làm gì?** Khi context dài hơn `max_length` và bị chia thành nhiều window, `stride` quy định số token chồng lấn (overlap) giữa hai window liên tiếp, giúp tránh trường hợp câu trả lời nằm ngay ranh giới cắt bị chia đôi.
6. **Vì sao context dài có thể phải chia thành nhiều window?** Vì Transformer có giới hạn độ dài chuỗi đầu vào (ví dụ 384 hoặc 512 tokens) và độ phức tạp attention là $O(N^2)$. Cắt bỏ phần đuôi (`truncate`) sẽ làm mất đáp án nếu đáp án nằm cuối văn bản; chia thành nhiều sliding window giúp bảo toàn toàn bộ context.
7. **Exact Match đo điều gì?** Đo tỷ lệ phần trăm câu trả lời dự đoán trùng khớp hoàn toàn (100%) với đáp án chuẩn (sau khi chuẩn hóa chữ hoa/thường, dấu câu, mạo từ).
8. **F1 của QA khác gì với accuracy?** Accuracy trên bài toán phân loại đánh giá đúng/sai nhị phân trên nhãn lớp; F1 của QA là **token-level F1** đo mức độ trùng lặp (Precision & Recall) giữa tập từ của chuỗi dự đoán và tập từ của chuỗi đáp án chuẩn.
9. **Vì sao prediction có thể có F1 > 0 nhưng EM = 0?** Khi prediction có chứa một phần từ của đáp án đúng nhưng thiếu hoặc thừa từ (ví dụ Gold: `"New York City"`, Prediction: `"New York"`), thì không khớp hoàn toàn (EM = 0) nhưng vẫn có overlap nên F1 > 0.
10. **Wrong-start và wrong-end khác nhau như thế nào?** `wrong-start` là khi model dự đoán đúng token kết thúc (`end`) nhưng sai token bắt đầu (`start`); `wrong-end` là khi dự đoán đúng `start` nhưng sai `end`.
11. **Extractive QA khác RAG ở đâu?** Extractive QA nhận trực tiếp `(Question, Context)` và trích xuất nguyên văn span từ context; RAG phải tự tìm kiếm (retrieve) context từ tập tài liệu lớn và có thể sinh câu trả lời tự do (generative) dựa trên các tài liệu tìm được.
12. **Khi nào extractive QA không thể trả lời câu hỏi?** (a) Câu trả lời không tồn tại trong context (unanswerable questions như trong SQuAD 2.0), (b) Câu hỏi đòi hỏi tổng hợp thông tin từ nhiều câu rời rạc không tạo thành một span liên tục, hoặc (c) Đòi hỏi suy luận/tính toán ngoài văn bản (yes/no không xuất hiện trong text, đếm số lượng).
