# Calculations & Tokenization Exercises (LAB 08)

---

## 1. Calculation Exercise 1 — MLM Loss (Masked Language Modeling)

### Đề bài
Cho câu sau khi masking: `The cat [MASK] fish.`  
Giả sử chỉ có một token bị mask và mô hình dự đoán phân phối xác suất tại vị trí `[MASK]` như sau:

| Token | Xác suất dự đoán $P(w_t \mid w_{\neq t})$ |
|---|---:|
| `cat` | 0.10 |
| `dog` | 0.05 |
| `eats` | **0.70** |
| `fish` | 0.15 |

Token đúng là `eats`.

### Tính toán
Công thức Cross-Entropy Loss cho MLM:
$$L = -\sum_{i \in M} \log P(y_i \mid x)$$

Với $|M| = 1$ và $y_1 = \text{eats}$, $P(\text{eats} \mid x) = 0.70$:
- **Logarit tự nhiên ($\ln$ / cơ số $e$):**
  $$L = -\ln(0.70) \approx 0.3567$$
- *(Tham khảo nếu dùng logarit cơ số 2: $L = -\log_2(0.70) \approx 0.5146$ bits).*

### Trả lời các câu hỏi
1. **Nếu model dự đoán `eats = 0.95`, loss thay đổi như thế nào?**
   - $L = -\ln(0.95) \approx 0.0513$.
   - **Loss giảm mạnh** (từ `0.3567` xuống `0.0513`), vì mô hình tự tin và dự đoán đúng token thật với xác suất rất cao.

2. **Nếu model dự đoán `eats = 0.01`, loss thay đổi như thế nào?**
   - $L = -\ln(0.01) \approx 4.6052$.
   - **Loss tăng rất mạnh** (từ `0.3567` lên `4.6052`), vì hàm $-\log(p)$ phạt theo hàm logarit rất nặng khi mô hình gán xác suất thấp cho token đúng.

3. **Vì sao cross-entropy phù hợp với bài toán MLM?**
   - MLM tại mỗi vị trí `[MASK]` là bài toán **phân loại đa lớp (multi-class classification)** trên toàn bộ từ điển $V$ (chọn 1 token đúng trong $|V|$ token).
   - Cross-entropy đo sự sai khác giữa phân phối one-hot của nhãn thật và phân phối softmax mà mô hình dự đoán; đồng thời hàm $-\log P(y_i \mid x)$ có gradient lớn khi dự đoán sai (xác suất gần 0) và tiến về 0 khi dự đoán đúng (xác suất gần 1), giúp tối ưu ổn định và hiệu quả.

---

## 2. Calculation Exercise 2 — Tokenization (`"The cats are playing."`)

Sử dụng `AutoTokenizer.from_pretrained("bert-base-uncased")` (WordPiece tokenizer, xem thêm trong [tokenization.ipynb](file:///d:/hus/NLP/lab8/lab08/tokenization.ipynb)):

1. **Sentence:** `"The cats are playing."`
2. **Token sequence:**
   ```python
   ['[CLS]', 'the', 'cats', 'are', 'playing', '.', '[SEP]']
   ```
3. **Token IDs:**
   ```python
   [101, 1996, 8870, 2024, 2652, 1012, 102]
   ```
4. **Special tokens:**
   - `[CLS]` (ID `101`): đánh dấu đầu chuỗi, đại diện cho toàn bộ sequence trong bài toán classification.
   - `[SEP]` (ID `102`): đánh dấu kết thúc sequence (hoặc phân tách hai sequence).
5. **Attention mask:**
   ```python
   [1, 1, 1, 1, 1, 1, 1]
   ```
   Tất cả 7 vị trí đều là `1` (token hợp lệ, không có `[PAD]`).
6. **So sánh số lượng:**
   - **Words (tách theo khoảng trắng):** `4` (`The`, `cats`, `are`, `playing.`).
   - **Total tokens (bao gồm special tokens & dấu câu):** `7` (`[CLS]`, `the`, `cats`, `are`, `playing`, `.`, `[SEP]`).
   - **Content tokens (không tính `[CLS]` và `[SEP]`):** `5` (`the`, `cats`, `are`, `playing`, `.`).
   - **Subword continuation tokens (`##...`):** `0` (vì `cats` và `playing` đều nằm nguyên trong từ điển của `bert-base-uncased`; tuy nhiên với các từ hiếm hơn như `unbelievable`, WordPiece sẽ tách thành `['un', '##bel', '##ie', '##vable']` hoặc các subword tương ứng).
