# Prediction Before Experiment (LAB 08)

> Tài liệu này ghi lại các dự đoán có cơ sở lý thuyết **trước khi** chạy thực nghiệm với `bert-base-uncased` và `ScratchTransformerClassifier` trên tập dữ liệu IMDb.

---

## Prediction 1 — Pretrained Transformer (Fine-tuned) vs. Transformer From Scratch

- **Câu hỏi:** Một pretrained Transformer fine-tuned trên IMDb có khả năng đạt kết quả tốt hơn Transformer nhỏ được train from scratch trên cùng dữ liệu không?
- **Prediction:** **Có**, pretrained Transformer (BERT) fine-tuned trên IMDb sẽ đạt kết quả (Accuracy và F1) cao hơn rõ rệt so với Transformer nhỏ train from scratch trên cùng tập huấn luyện (`n = 2,000` mẫu).
- **Reason:**
  - Transformer train from scratch bắt đầu từ trọng số khởi tạo ngẫu nhiên ($\theta_{\text{init}}$), phải học đồng thời cả biểu diễn ngôn ngữ (từ vựng, cú pháp, ngữ nghĩa ngữ cảnh) lẫn ranh giới phân loại cảm xúc chỉ từ tập dữ liệu downstream nhỏ. Với 2,000 mẫu review, mô hình dễ bị underfitting hoặc học các đặc trưng bề mặt thiếu khái quát.
  - Ngược lại, pretrained BERT đã được huấn luyện trước qua Masked Language Modeling (MLM) trên kho văn bản khổng lồ ($\theta_{\text{pretrained}}$), nên đã sở hữu sẵn biểu diễn ngữ cảnh (contextual embeddings) phong phú về phủ định, cấu trúc câu và ngữ nghĩa từ vựng. Fine-tuning chỉ cần điều chỉnh nhẹ các trọng số này để thích nghi với tác vụ sentiment classification.
- **Expected evidence:**
  - Trên cùng tập test IMDb (`n = 1,000`) và `max_length = 128`, `Pretrained BERT (Fine-tuned)` dự kiến đạt Accuracy/F1 cao hơn đáng kể (khoảng 80%–90%) so với `Transformer from scratch` (dự kiến quanh mức 60%–75%).

---

## Prediction 2 — Frozen Encoder (Feature Extraction) vs. Full Fine-Tuning

- **Câu hỏi:** Nếu freeze toàn bộ pretrained encoder và chỉ train classification head thì kết quả sẽ như thế nào so với fine-tuning toàn bộ?
- **Lựa chọn:** **C. kém hơn** (so với fine-tuning toàn bộ).
- **Giải thích:**
  - Khi freeze toàn bộ encoder, các tầng Transformer chỉ đóng vai trò bộ trích xuất đặc trưng tĩnh (feature extractor) tổng quát được học từ pretraining (MLM), không được cập nhật để tập trung vào các tín hiệu đặc trưng của bài toán sentiment (ví dụ: sắc thái đánh giá phim, cấu trúc phủ định kéo dài trong review).
  - Lớp linear classification head chỉ có thể tìm một siêu phẳng phân tách tuyến tính trên không gian vector `[CLS]` cố định. Tuy vẫn hoạt động tốt hơn ngẫu nhiên nhờ tri thức tổng quát của BERT, nó sẽ kém hơn so với **full fine-tuning**, nơi toàn bộ các tầng attention và `[CLS]` representation được điều chỉnh trực tiếp theo task loss.

---

## Prediction 3 — Giảm dữ liệu huấn luyện (100% → 50% → 25% → 10%)

- **Câu hỏi:** Khi chỉ còn 10% training data, pretrained model hay model train from scratch sẽ giảm performance mạnh hơn?
- **Prediction:** **Model train from scratch sẽ giảm performance mạnh hơn** (thậm chí tiệm cận mức đoán ngẫu nhiên ~50% cho bài toán nhị phân), trong khi pretrained model giảm ít hơn và giữ được độ ổn định tốt hơn.
- **Cơ sở từ vai trò của Pretraining:**
  - **Pretrained model:** Nhờ pretraining, phần lớn tri thức ngôn ngữ (biểu diễn từ, quan hệ ngữ pháp, ngữ nghĩa ngữ cảnh) đã được mã hóa sẵn trong bộ trọng số $\theta_{\text{pretrained}}$. Dữ liệu downstream khi chỉ còn 10% (`200` mẫu) chủ yếu đóng vai trò căn chỉnh ranh giới quyết định (decision boundary) cho tác vụ phân loại nhị phân, không phải học ngôn ngữ từ đầu.
  - **Model train from scratch:** Phải học toàn bộ ma trận embedding và trọng số self-attention từ con số 0. Khi dữ liệu giảm xuống 10%, số lượng tín hiệu giám sát quá ít so với số tham số cần học, dẫn đến biểu diễn ngữ nghĩa không hình thành được đầy đủ và mô hình suy giảm nghiêm trọng về khả năng tổng quát hóa.
