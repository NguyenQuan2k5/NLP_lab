# Pre-Experiment Predictions (Section 8)

> Ghi nhận các dự đoán **trước khi chạy experiment**. Không chỉnh sửa phần dự đoán ban đầu sau khi đã có kết quả thực nghiệm (phần đối chiếu được cập nhật ở bảng Verification bên dưới sau khi chạy xong).

---

### Prediction 1
**Câu hỏi:** Một Transformer có thể xử lý các token trong sequence song song hơn RNN không?
- **Prediction:** Có.
- **Reason:** RNN/LSTM phải tính hidden state $h_t$ tuần tự theo từng bước thời gian $t = 1, \dots, T$ vì $h_t$ phụ thuộc vào $h_{t-1}$. Ngược lại, Transformer dùng self-attention để tính $Q, K, V$ và attention scores $QK^T$ cho toàn bộ $T$ token đồng thời bằng phép nhân ma trận song song.
- **Confidence:** High (95%)

### Prediction 2
**Câu hỏi:** Nếu bỏ positional encoding, Transformer có còn biết thứ tự token không?
- **Prediction:** Không.
- **Reason:** Phép tính self-attention $\text{softmax}(QK^T / \sqrt{d_k})V$ là permutation-equivariant: nếu hoán vị các hàng của ma trận đầu vào $X$, các hàng của đầu ra $Z$ cũng hoán vị tương ứng mà giá trị từng vector không đổi. Khi thực hiện mean pooling để phân loại, đầu ra hoàn toàn bất biến với thứ tự từ (permutation-invariant).
- **Confidence:** High (98%)

### Prediction 3
**Câu hỏi:** Nếu hai câu có cùng tập token nhưng khác thứ tự, Transformer không có positional information có thể phân biệt chúng không?
- **Prediction:** Không (với mean pooling, representation của hai câu sẽ giống hệt nhau).
- **Reason:** Ví dụ `"dog bites man"` và `"man bites dog"` có cùng tập hợp embedding vector. Không có positional encoding, self-attention gán cùng cặp trọng số tương tác giữa các từ giống nhau bất kể vị trí, dẫn đến tập vector đầu ra chỉ khác nhau ở thứ tự hàng; sau bước mean pooling, vector đại diện của hai câu trùng nhau hoàn toàn.
- **Confidence:** High (98%)

### Prediction 4
**Câu hỏi:** Hai attention heads có nhất thiết học cùng một attention pattern không?
- **Prediction:** Không.
- **Reason:** Mỗi head có bộ ma trận chiếu riêng $(W_i^Q, W_i^K, W_i^V)$ được khởi tạo ngẫu nhiên khác nhau và cập nhật qua gradient descent. Điều này cho phép các head chuyên môn hóa vào các mẫu tương tác khác nhau (ví dụ: tập trung vào từ lân cận, từ mang cảm xúc, hoặc phân tán đều), dù đôi khi một số head vẫn có thể bị trùng lặp (redundant).
- **Confidence:** High (90%)

### Prediction 5
**Câu hỏi:** Tăng số attention heads có chắc chắn làm accuracy tăng không?
- **Prediction:** Không.
- **Reason:** Khi cố định $d_{\text{model}}$ (ví dụ $d_{\text{model}} = 128$), việc tăng `n_heads` làm giảm kích thước mỗi head $d_k = d_{\text{model}} / n_{\text{heads}}$. Nếu $n_{\text{heads}}$ quá lớn, $d_k$ trở nên quá nhỏ khiến mỗi head không đủ năng lực biểu diễn cho các phép chiếu $Q, K, V$, hoặc các head dư thừa dẫn đến không cải thiện (thậm chí giảm nhẹ) accuracy.
- **Confidence:** High (85%)

### Prediction 6
**Câu hỏi:** Transformer có luôn nhanh hơn RNN trên mọi sequence length không?
- **Prediction:** Không.
- **Reason:** Độ phức tạp tính toán và bộ nhớ của self-attention là $O(T^2 \cdot d)$ do phải tạo ma trận attention kích thước $T \times T$, trong khi RNN có độ phức tạp $O(T \cdot d^2)$. Với chuỗi ngắn và trung bình, tính song song giúp Transformer nhanh hơn; nhưng khi sequence length $T$ rất lớn, chi phí $O(T^2)$ của attention sẽ tăng vọt và khiến Transformer chậm hơn hoặc tốn bộ nhớ hơn RNN.
- **Confidence:** High (90%)

---

## Prediction Verification (Section 28)

| Prediction | Dự đoán | Kết quả | Đúng/Sai | Giải thích |
| :---: | :--- | :--- | :---: | :--- |
| **1** | Có | **Có** — Self-attention tính đồng thời $Q, K, V$ và $QK^T$ cho cả $T$ token bằng phép nhân ma trận song song. | **Đúng** | Không có phụ thuộc tuần tự theo timestep như LSTM ($h_t$ phụ thuộc $h_{t-1}$). |
| **2** | Không | **Không** — Khi bỏ PE, `"I love NLP"` và `"NLP love I"` cho vector biểu diễn sau pooling có Cosine Sim = `1.000000`, L2 Diff = `0.000000`. | **Đúng** | Self-attention là permutation-equivariant; kết hợp mean pooling tạo ra biểu diễn bất biến với hoán vị từ. |
| **3** | Không | **Không** — `"dog bites man"` vs `"man bites dog"` có Cosine Sim = `1.000000`, L2 Diff = `0.000000` khi không có PE (khi có PE: Cosine Sim = `0.994969`, L2 Diff = `0.260652`). | **Đúng** | Không có thông tin vị trí, mô hình xem câu như tập hợp từ (bag of embeddings) có tương tác giống hệt nhau. |
| **4** | Không | **Không** — Pairwise cosine similarity giữa 4 attention heads trên cùng câu mẫu dao động từ `0.1950` (Head 1 vs 2) đến `0.5055` (Head 3 vs 4). | **Đúng** | Các ma trận chiếu $(W_i^Q, W_i^K, W_i^V)$ khác nhau giúp các head học được các mẫu phân bố trọng số khác nhau. |
| **5** | Không | **Không** — Với $d_{\text{model}}=128$: `n_heads=1` đạt Acc `0.8028` (F1 `0.8128`), `n_heads=2` đạt `0.7986` (`0.8060`), `n_heads=4` đạt `0.8032` (`0.8085`), `n_heads=8` đạt `0.7990` (`0.8074`). | **Đúng** | $d_{\text{model}}$ cố định nên tăng `n_heads` làm $d_k = 128 / n_{\text{heads}}$ giảm xuống còn `16`, không làm tăng tổng chiều biểu diễn. |
| **6** | Không | **Không** — Tại `max_len=128`, LSTM mất `26.84s` còn Transformer mất `34.73s`; khi tăng `max_len` từ `128` lên `256`, $T^2$ tăng 4× (`16,384 → 65,536`) và thời gian chạy của Transformer tăng ~2.9× (`11.29s → 32.45s`). | **Đúng** | Chi phí bộ nhớ và tính toán $O(T^2)$ của ma trận attention tăng theo bình phương độ dài chuỗi. |
