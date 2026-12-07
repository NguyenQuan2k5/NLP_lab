# Lab 07 — Theoretical Calculations & Shape Verification

Tài liệu này trình bày chi tiết các bài tập tính toán tay (Sections 6, 7, 10, 14), phân tích thành phần (Sections 15, 16) và kiểm tra kích thước tensor (Section 18).

---

## 1. Một Attention Head (Section 6)

Cho ma trận đầu vào $X \in \mathbb{R}^{3 \times 4}$ và các ma trận chiếu với $d_k = 2$:

$$
X = \begin{bmatrix}
1 & 0 & 1 & 0 \\
0 & 2 & 0 & 2 \\
1 & 1 & 1 & 1
\end{bmatrix}, \quad
W^Q = \begin{bmatrix}
1 & 0 \\
0 & 1 \\
1 & 0 \\
0 & 1
\end{bmatrix}, \quad
W^K = \begin{bmatrix}
1 & 1 \\
0 & 1 \\
1 & 0 \\
0 & 0
\end{bmatrix}, \quad
W^V = \begin{bmatrix}
1 & 0 \\
1 & 1 \\
0 & 1 \\
0 & 2
\end{bmatrix}
$$

### Bước 1: Tính $Q, K, V$

$$
Q = X W^Q = \begin{bmatrix}
1\cdot1 + 0\cdot0 + 1\cdot1 + 0\cdot0 & 1\cdot0 + 0\cdot1 + 1\cdot0 + 0\cdot1 \\
0\cdot1 + 2\cdot0 + 0\cdot1 + 2\cdot0 & 0\cdot0 + 2\cdot1 + 0\cdot0 + 2\cdot1 \\
1\cdot1 + 1\cdot0 + 1\cdot1 + 1\cdot0 & 1\cdot0 + 1\cdot1 + 1\cdot0 + 1\cdot1
\end{bmatrix}
= \begin{bmatrix}
2 & 0 \\
0 & 4 \\
2 & 2
\end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

$$
K = X W^K = \begin{bmatrix}
2 & 1 \\
0 & 2 \\
2 & 2
\end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

$$
V = X W^V = \begin{bmatrix}
1 & 1 \\
2 & 6 \\
2 & 4
\end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

### Bước 2: Tính Scaled Attention Scores $S = \frac{Q K^T}{\sqrt{2}}$

$$
Q K^T = \begin{bmatrix}
2 & 0 \\
0 & 4 \\
2 & 2
\end{bmatrix}
\begin{bmatrix}
2 & 0 & 2 \\
1 & 2 & 2
\end{bmatrix}
= \begin{bmatrix}
4 & 0 & 4 \\
4 & 8 & 8 \\
6 & 4 & 8
\end{bmatrix}
$$

Chia cho $\sqrt{d_k} = \sqrt{2} \approx 1.4142$:

$$
S = \frac{Q K^T}{\sqrt{2}} \approx \begin{bmatrix}
2.8284 & 0.0000 & 2.8284 \\
2.8284 & 5.6569 & 5.6569 \\
4.2426 & 2.8284 & 5.6569
\end{bmatrix} \in \mathbb{R}^{3 \times 3}
$$

### Bước 3: Tính Attention Weights $A = \text{softmax}(S)$ theo từng hàng

$$
A = \text{softmax}(S) \approx \begin{bmatrix}
0.4856 & 0.0287 & 0.4856 \\
0.0287 & 0.4856 & 0.4856 \\
0.1867 & 0.0454 & 0.7679
\end{bmatrix} \in \mathbb{R}^{3 \times 3}
$$

### Bước 4: Tính Output $Z = A V$

$$
Z = A V \approx \begin{bmatrix}
1.5144 & 2.6005 \\
1.9713 & 4.8852 \\
1.8133 & 3.5307
\end{bmatrix} \in \mathbb{R}^{3 \times 2}
$$

**Nhận xét:** Một attention head chính là cơ chế self-attention của LAB 06 kết hợp thêm các ma trận chiếu tuyến tính $W^Q, W^K, W^V$ để đưa đầu vào vào không gian con $d_k$.

---

## 2. Multi-Head Attention (Section 7)

Giả sử có $h = 2$ attention heads, mỗi head tạo ra vector có chiều $d_k = 2$:
- $\text{head}_1 \in \mathbb{R}^{T \times 2}$
- $\text{head}_2 \in \mathbb{R}^{T \times 2}$

Sau phép nối (concatenation):
$$\text{Concat}(\text{head}_1, \text{head}_2) \in \mathbb{R}^{T \times 4}$$

Sau đó nhân với ma trận chiếu đầu ra $W^O \in \mathbb{R}^{4 \times d_{\text{model}}}$:
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \text{head}_2) W^O$$

**Câu hỏi:** *Vì sao cần concatenation trước khi áp dụng $W^O$?*
- Mỗi head học một không gian biểu diễn con (subspace) riêng với thông tin khác nhau ($\text{head}_1, \text{head}_2$).
- Phép concatenation ghép toàn bộ biểu diễn từ tất cả các head thành một vector duy nhất có chiều $h \cdot d_k = d_{\text{model}}$ mà không làm mất thông tin của head nào.
- Sau khi ghép, ma trận $W^O$ trộn (linearly project) thông tin từ các không gian con khác nhau này lại với nhau để tạo ra biểu diễn thống nhất có cùng chiều $d_{\text{model}}$ cho bước Residual + LayerNorm tiếp theo.

---

## 3. Positional Encoding (Section 10)

Công thức:
$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

Với $d = 4$ và $pos = 0, 1, 2$:
- Khi $i = 0$ ($2i = 0, 2i+1 = 1$): mẫu số là $10000^{0/4} = 1$.
- Khi $i = 1$ ($2i = 2, 2i+1 = 3$): mẫu số là $10000^{2/4} = 100$.

| $pos$ | $PE(pos, 0) = \sin(pos)$ | $PE(pos, 1) = \cos(pos)$ | $PE(pos, 2) = \sin(pos/100)$ | $PE(pos, 3) = \cos(pos/100)$ |
| :---: | :---: | :---: | :---: | :---: |
| **0** | $0.000000$ | $1.000000$ | $0.000000$ | $1.000000$ |
| **1** | $0.841471$ | $0.540302$ | $0.010000$ | $0.999950$ |
| **2** | $0.909297$ | $-0.416147$ | $0.019999$ | $0.999800$ |

**Quan sát:** Mỗi vị trí $pos \in \{0, 1, 2\}$ có một vector positional representation hoàn toàn khác nhau, đồng thời các chiều đầu thay đổi nhanh (tần số cao) còn các chiều sau thay đổi chậm (tần số thấp).

---

## 4. Feed-Forward Network (Section 14)

Cho:
$$x = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \quad W_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad b_1 = \begin{bmatrix} 0 \\ -1 \end{bmatrix}$$

### Bước 1: Tính tầng ẩn $h = \text{ReLU}(W_1 x + b_1)$

$$W_1 x + b_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 0 \\ -1 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 0 \\ -1 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

$$h = \text{ReLU}\left(\begin{bmatrix} 1 \\ 1 \end{bmatrix}\right) = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

### Bước 2: Tính đầu ra $y = W_2 h + b_2$

Giả sử $W_2 = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix}$ và $b_2 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$:

$$y = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} + \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 1 \\ 3 \end{bmatrix} + \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 3 \end{bmatrix}$$

**Mục tiêu:** FFN áp dụng **độc lập tại từng vị trí** (position-wise) — không có sự tương tác giữa các token khác nhau như trong attention. Vai trò của FFN là thực hiện biến đổi phi tuyến để tăng năng lực biểu diễn cho vector tại mỗi vị trí sau khi đã tổng hợp ngữ cảnh từ attention.

---

## 5. Residual Connection & Layer Normalization (Sections 15 & 16)

**Câu hỏi:** *Nếu chỉ dùng $F(x)$, điều gì khác với việc sử dụng $x + F(x)$?*
- Nếu chỉ dùng $F(x)$, toàn bộ thông tin đầu vào $x$ phải đi qua các phép biến đổi phi tuyến của sub-layer (Attention hoặc FFN); khi xếp nhiều lớp sâu, gradient dễ bị triệt tiêu (vanishing gradient) và thông tin gốc của token có thể bị mất.
- Khi dùng residual connection $x + F(x)$, mô hình có một đường truyền trực tiếp (identity shortcut) giữ lại thông tin đầu vào $x$ (bao gồm cả positional encoding), đồng thời sub-layer chỉ cần học phần dư (residual) bổ sung, giúp luồng gradient truyền thẳng về các lớp trước và tối ưu hóa dễ dàng hơn.

**Vai trò của Layer Normalization:**
- Chuẩn hóa vector biểu diễn theo chiều feature ($d_{\text{model}}$) cho từng token độc lập ($\mu, \sigma$ tính trên $d_{\text{model}}$), không phụ thuộc batch size hay độ dài chuỗi như BatchNorm, giúp ổn định phân phối kích hoạt và quá trình huấn luyện.

---

## 6. Kiểm tra Shape trong Transformer Block (Section 18)

Với cấu hình mẫu: $B = 8$, $T = 100$, $d_{\text{model}} = 128$, $n_{\text{heads}} = 4 \Rightarrow d_k = \frac{128}{4} = 32$, $d_{ff} = 512$:

| Bước | Tensor / Operation | Shape | Ghi chú |
| :---: | :--- | :--- | :--- |
| 1 | `X` (Input) | `(8, 100, 128)` | $(B, T, d_{\text{model}})$ |
| 2 | `Q` (sau split heads) | `(8, 4, 100, 32)` | $(B, n_{\text{heads}}, T, d_k)$ |
| 3 | `K` (sau split heads) | `(8, 4, 100, 32)` | $(B, n_{\text{heads}}, T, d_k)$ |
| 4 | `V` (sau split heads) | `(8, 4, 100, 32)` | $(B, n_{\text{heads}}, T, d_k)$ |
| 5 | `Attention scores` ($QK^T / \sqrt{d_k}$) | `(8, 4, 100, 100)` | $(B, n_{\text{heads}}, T, T)$ |
| 6 | `Attention output` (sau concat + $W^O$) | `(8, 100, 128)` | $(B, T, d_{\text{model}})$ |
| 7 | `FFN` (Linear1 -> ReLU -> Linear2) | `(8, 100, 128)` | Hidden: `(8, 100, 512)` |
| 8 | `Output` (sau Residual + LayerNorm) | `(8, 100, 128)` | $(B, T, d_{\text{model}})$ |
