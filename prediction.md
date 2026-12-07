# Predictions Before Experiments — LAB 10 (Extractive Question Answering)

> Ghi nhận các dự đoán trước khi chạy thực nghiệm (Section 9, `W10.pdf`).

## Prediction 1 — Lexical Overlap & Distractor Positions
**Câu hỏi:** Nếu question và context chứa nhiều từ giống nhau nhưng chỉ một vị trí thực sự trả lời câu hỏi, model có dễ bị nhầm không?

**Dự đoán:**
- **Baseline (keyword overlap):** Rất dễ bị nhầm. Vì baseline chỉ đếm số từ trùng lặp giữa question và câu/đoạn trong context, nếu có nhiều câu chứa cùng các từ khóa của question, baseline không có khả năng phân biệt ngữ nghĩa hay quan hệ cú pháp (ví dụ: chủ thể thực hiện hành động vs đối tượng bị tác động) nên sẽ chọn nhầm câu hoặc nhầm span.
- **Fine-tuned Transformer (DistilBERT/BERT):** Ít bị nhầm hơn hẳn nhờ cơ chế self-attention hai chiều giữa question và context, nhưng vẫn có thể bị nhầm trong các trường hợp khó (ví dụ: hai thực thể cùng loại xuất hiện trong các mệnh đề có cấu trúc tương tự hoặc ngữ cảnh có nhiều từ khóa gây nhiễu).

---

## Prediction 2 — Answer Span Length vs Boundary Prediction
**Câu hỏi:** Answer span càng dài thì boundary prediction có khó hơn không?

**Dự đoán:**
- **Có.** Khi answer span dài (ví dụ `7+ tokens`), số lượng ranh giới tiềm năng (cụm danh từ dài, mệnh đề phụ, dấu câu ở cuối) tăng lên.
- Trong Extractive QA, model dự đoán `start` và `end` độc lập nhau từ hidden states (`P(start)` và `P(end)`). Với span dài, model có thể xác định đúng vùng chứa câu trả lời (`F1 > 0`), nhưng rất dễ lệch 1–2 token ở đầu hoặc cuối (ví dụ: bao gồm hoặc bỏ sót giới từ, mạo từ, dấu ngoặc), dẫn đến **Exact Match (EM) giảm mạnh** khi độ dài answer tăng, trong khi F1 giảm chậm hơn.

---

## Prediction 3 — Irrelevant Information & Distractors in Context
**Câu hỏi:** Nếu context chứa nhiều thông tin không liên quan (relevant info + irrelevant info + distractor), performance sẽ thay đổi như thế nào?

**Dự đoán:**
- Khi context chứa nhiều thông tin không liên quan và distractor:
  1. **Context dài hơn `max_length`:** Nếu `max_length` nhỏ (ví dụ 128), câu trả lời hoặc thông tin ngữ cảnh cần thiết có thể bị cắt (truncate) hoặc chia qua nhiều window, làm giảm EM/F1 nếu không dùng sliding window hợp lý.
  2. **Nhiễu attention (Attention dilution & distractors):** Ngay cả khi nằm trong window, sự xuất hiện của distractor (câu có từ khóa giống question nhưng sai đáp án) làm tăng xác suất model gán điểm cao cho vị trí sai, từ đó làm giảm cả EM và F1.

---

## Prediction 4 — Sentence Order Perturbation in Context
**Câu hỏi:** Nếu chỉ thay đổi thứ tự một số câu trong context nhưng giữ nguyên answer, model có bị ảnh hưởng không?

**Dự đoán:**
- **Có bị ảnh hưởng, ở mức độ nhẹ đến trung bình** tùy vào loại câu hỏi:
  - Nếu câu hỏi chỉ cần thông tin cục bộ trong một câu đơn (local factoid), việc đảo thứ tự các câu ít ảnh hưởng đến model Transformer (nhờ positional encoding tương đối/tuyệt đối vẫn giữ cấu trúc nội bộ của câu chứa đáp án), trừ khi câu chứa đáp án bị đẩy ra ngoài vùng `max_length` khi `truncation` xảy ra.
  - Nếu câu hỏi cần suy luận liên câu (coreference resolution, ví dụ: câu trước nhắc tên riêng, câu sau dùng đại từ *"he/she/it"*), việc đảo thứ tự câu sẽ phá vỡ mạch tham chiếu và làm model dự đoán sai.
