# LAB 09 — Predictions Before Experiment

Các dự đoán dưới đây được đưa ra **trước khi chạy thực nghiệm** nhằm kiểm chứng giả thuyết bằng dữ liệu thực tế sau khi huấn luyện và đánh giá mô hình.

---

## Prediction 1: Pretrained Transformer vs. Simple Word-Feature Classifier

**Câu hỏi:** *Nếu sử dụng pretrained Transformer thay vì một classifier đơn giản dựa trên word features, NER sẽ thay đổi như thế nào?*

**Dự đoán:**
Mô hình **Pretrained Transformer** sẽ đạt Precision, Recall và đặc biệt là **entity-level F1 cao hơn đáng kể** so với baseline (TF-IDF / hand-crafted word features + Logistic Regression).

**Lý do:**
1. **Biểu diễn ngữ cảnh (Contextual Representation):** Baseline dựa trên word features cục bộ (từ hiện tại, viết hoa, tiền tố/hậu tố, cửa sổ từ hẹp) nên dễ nhầm lẫn các từ đa nghĩa (ví dụ: `"Washington"` có thể là `PER`, `LOC` hoặc `ORG` tùy ngữ cảnh; `"Apple"` có thể là `ORG` hoặc `O`). Pretrained Transformer sử dụng cơ chế Self-Attention hai chiều, nắm bắt ngữ cảnh toàn câu để phân biệt vai trò của cùng một từ.
2. **Tri thức tiền huấn luyện (Pretrained Knowledge):** Transformer đã học được cấu trúc ngữ pháp và thực thể phổ biến từ kho văn bản lớn, giúp nhận diện tốt cả những tên riêng chưa xuất hiện nhiều trong tập train (out-of-vocabulary hoặc unseen entities) thông qua ngữ cảnh xung quanh (ví dụ: đứng sau `"Mr."`, `"visited"`, `"CEO of"`).
3. **Tính nhất quán của chuỗi nhãn:** Nhờ biểu diễn ngữ cảnh liên kết giữa các token lân cận, Transformer giảm lỗi gán nhãn rời rạc (ví dụ: dự đoán `B-ORG` rồi lại `O` hoặc `I-LOC` ở token tiếp theo).

---

## Prediction 2: Multi-token Entities vs. Single-token Entities

**Câu hỏi:** *Các entity dài nhiều token sẽ dễ hay khó hơn entity chỉ có một token? (Ví dụ: `Microsoft` so với `United Nations Security Council`).*

**Dự đoán:**
Các entity dài nhiều token (3, 4+ tokens) sẽ **khó hơn** (có entity-level F1 thấp hơn) so với entity chỉ có 1 token.

**Giải thích:**
1. **Đánh giá nghiêm ngặt ở mức entity (Exact Span Match):** Với entity-level F1, một thực thể nhiều token chỉ được tính là đúng (TP) nếu **toàn bộ ranh giới (bắt đầu, kết thúc) và loại thực thể** đều khớp chính xác với nhãn vàng. Chỉ cần sai một token ở biên (ví dụ bỏ sót `"Council"` hoặc cắt nhầm `"of"`) thì toàn bộ thực thể bị tính là cả 1 FP và 1 FN.
2. **Tích lũy sai số theo độ dài:** Nếu xác suất dự đoán đúng mỗi token là $p < 1$, xác suất đúng liên tiếp $k$ token giảm theo $p^k$.
3. **Cấu trúc phức tạp:** Các thực thể dài thường chứa giới từ, từ nối, hoặc thực thể lồng nhau (như `"University of California Berkeley"` chứa địa danh `"California"` bên trong một tổ chức `ORG`), khiến mô hình dễ đứt gãy ranh giới hoặc nhầm sang loại khác.

---

## Prediction 3: Rare Entities in Training Data

**Câu hỏi:** *Entity hiếm xuất hiện trong training data có khả năng gây lỗi nhiều hơn không?*

**Dự đoán:**
**Có**, các entity hiếm xuất hiện trong tập huấn luyện sẽ gây ra nhiều lỗi hơn (chủ yếu là False Negatives — bỏ sót thực thể, hoặc nhầm loại thực thể).

**Lý do:**
1. **Thiếu tín hiệu từ vựng trực tiếp:** Với các thực thể xuất hiện thường xuyên (như `U.S.`, `Germany`, `Reuters`), mô hình dễ ghi nhớ mối liên hệ giữa token và nhãn. Ngược lại, với rare entities, mô hình phải phụ thuộc hoàn toàn vào ngữ cảnh xung quanh và hình thái từ (viết hoa, subword).
2. **Phân mảnh Subword:** Các tên riêng hiếm hoặc tên nước ngoài thường không có trong từ điển gốc của tokenizer nên bị tách thành nhiều subword nhỏ vô nghĩa (ví dụ: `##kh`, `##ov`), làm nhiễu biểu diễn của từ đó.
3. **Mất cân bằng dữ liệu:** Trong CoNLL-2003, phần lớn token là `O` (~83%) và lớp `MISC` có ít mẫu hơn `PER`/`LOC`/`ORG`, nên các thực thể hiếm thuộc nhóm `MISC` hoặc `ORG` dài dễ bị kéo về nhãn `O` hoặc nhãn phổ biến hơn.
