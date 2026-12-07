# LAB 09 — Calculations & Theory Exercises

## 1. Calculation Exercise 1 — BIO Tagging

**Đề bài:**
Cho câu:
```text
Elon Musk founded SpaceX in California.
```
Giả sử các thực thể được gán nhãn:
- `Elon Musk` → `PER`
- `SpaceX` → `ORG`
- `California` → `LOC`

**Kết quả tách từ và gán nhãn BIO:**

| Token | BIO Label | Giải thích |
| :--- | :--- | :--- |
| `Elon` | `B-PER` | Token bắt đầu của thực thể Person (`Elon Musk`) |
| `Musk` | `I-PER` | Token tiếp theo nằm bên trong thực thể Person |
| `founded` | `O` | Không thuộc thực thể nào (Outside) |
| `SpaceX` | `B-ORG` | Token bắt đầu của thực thể Organization (`SpaceX`) |
| `in` | `O` | Không thuộc thực thể nào (Outside) |
| `California` | `B-LOC` | Token bắt đầu của thực thể Location (`California`) |
| `.` | `O` | Dấu câu, không thuộc thực thể nào |

---

## 2. Calculation Exercise 2 — Entity Boundary

**Đề bài:**
Cho cụm từ:
```text
University of California Berkeley
```
Giả sử toàn bộ cụm là một organization (`ORG`).

**Gán nhãn BIO:**

| Token | BIO Label |
| :--- | :--- |
| `University` | `B-ORG` |
| `of` | `I-ORG` |
| `California` | `I-ORG` |
| `Berkeley` | `I-ORG` |

**Câu hỏi:** *Vì sao không thể gán tất cả token là `ORG` nếu muốn biểu diễn ranh giới entity?*

**Trả lời:**
Nếu chỉ sử dụng nhãn `ORG` (không phân biệt `B-` và `I-`), mô hình sẽ không thể phân biệt được trường hợp **một thực thể nhiều từ** với **nhiều thực thể cùng loại đứng liền kề nhau**.
- Ví dụ: nếu có chuỗi `"Google Microsoft"` gồm 2 tổ chức đứng sát nhau, cả hai đều được gán `[ORG, ORG]`, thì khi giải mã (decoding) thành các span thực thể, ta không biết đó là 1 thực thể `"Google Microsoft"` hay 2 thực thể `"Google"` và `"Microsoft"`.
- Với BIO tagging:
  - 1 thực thể: `University (B-ORG) of (I-ORG) California (I-ORG) Berkeley (I-ORG)`
  - 2 thực thể liền kề: `Google (B-ORG) Microsoft (B-ORG)`
- Do đó, tiền tố `B-` (Beginning) đánh dấu điểm bắt đầu của một entity mới, giúp xác định chính xác **entity boundary** (ranh giới thực thể) chứ không chỉ loại thực thể.

---

## 3. Calculation Exercise 3 — Tensor Shapes in Token Classification

**Đề bài:**
Cho batch size $B = 8$, độ dài chuỗi token $T = 128$, hidden dimension của Transformer $d = 768$, và số lượng nhãn NER $C = 9$ (gồm `O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`).

Classification head tuyến tính trên từng token:
$$Z = HW + b$$

**Xác định shape của các tensor:**

1. **Hidden states ($H$):**
   $$H \in \mathbb{R}^{B \times T \times d} \implies \text{shape} = (8, 128, 768)$$
   Mỗi mẫu trong batch có $128$ token, mỗi token được biểu diễn bởi một vector ngữ cảnh $768$ chiều.

2. **Logits ($Z$):**
   Với trọng số $W \in \mathbb{R}^{d \times C} = (768, 9)$ và bias $b \in \mathbb{R}^{C} = (9,)$:
   $$Z = HW + b \in \mathbb{R}^{B \times T \times C} \implies \text{shape} = (8, 128, 9)$$
   Mỗi token tại vị trí $(b, t)$ có một vector logits $z_{b,t} \in \mathbb{R}^9$ tương ứng với 9 nhãn BIO.

3. **Labels ($Y$):**
   $$Y \in \mathbb{Z}^{B \times T} \implies \text{shape} = (8, 128)$$
   Mỗi token nhận một chỉ số nhãn nguyên trong $\{0, \dots, 8\}$ hoặc `-100` (`IGNORE` index cho padding và subword tokens không tính loss).
