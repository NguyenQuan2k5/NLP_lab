# Reflection — LAB 10 (Extractive Question Answering)

## Kiến trúc tổng quát: Cùng một Backbone, khác Prediction Head và Target

```text
             Pretrained Transformer
                       │
      ┌────────────────┼────────────────┐
      ↓                ↓                ↓
[CLS] representation  Token reps       Token reps
      ↓                ↓                ↓
Classification        NER           Start / End
      ↓                ↓                ↓
    LAB 08           LAB 09           LAB 10
```

## Phân tích sự khác biệt giữa LAB 08, LAB 09 và LAB 10

Qua chuỗi thực hành từ LAB 08 đến LAB 10, điểm cốt lõi cần nhận ra là **pretrained Transformer** (như BERT hay DistilBERT) không phải bản thân một ứng dụng cố định, mà đóng vai trò một **backbone tạo biểu diễn ngữ cảnh (contextual representations)** cho toàn bộ chuỗi token đầu vào. Nhờ cơ chế self-attention hai chiều, mỗi vector ẩn đầu ra của backbone đã mang thông tin của cả từ hiện tại lẫn ngữ cảnh xung quanh. Chính cách ta đặt **prediction head** và định nghĩa **target** ở tầng trên cùng quyết định loại bài toán NLP được giải quyết.

Ở **LAB 08 (Sequence Classification)**, bài toán yêu cầu gán một nhãn duy nhất cho cả câu hoặc đoạn văn (ví dụ: phân loại cảm xúc hay chủ đề). Do đó, prediction head chỉ trích xuất vector đại diện tổng hợp tại token đặc biệt `[CLS]`, đưa qua một tầng tuyến tính `Linear(H, num_classes)` và tính cross-entropy loss trên nhãn của cả chuỗi. Target là một nhãn rời rạc cấp độ văn bản.

Sang **LAB 09 (Token Classification / NER)**, mục tiêu dịch chuyển từ mức văn bản xuống mức từng từ/token: *"Từ nào là thực thể tên riêng?"*. Thay vì chỉ dùng `[CLS]`, prediction head áp dụng chung một tầng tuyến tính `Linear(H, num_tags)` lên **từng token representation** $(h_1, h_2, \dots, h_T)$ để phân loại nhãn BIO cho mỗi vị trí. Target lúc này là một chuỗi nhãn có độ dài bằng đúng chuỗi token đầu vào.

Đến **LAB 10 (Extractive Question Answering)**, đầu vào không còn là một văn bản đơn lẻ mà là cặp `(Question, Context)` nối tiếp nhau. Tương tự LAB 09, mô hình vẫn sử dụng toàn bộ token representations của phần context, nhưng thay vì gán nhãn cho từng token, prediction head dùng **hai bộ phân loại song song** (`start_classifier` và `end_classifier`, tương ứng `Linear(H, 2)`) để dự đoán hai phân phối xác suất $P_{\text{start}}(i)$ và $P_{\text{end}}(j)$ trên toàn bộ chiều dài chuỗi. Target là cặp chỉ số vị trí `(start_token, end_token)` được ánh xạ từ character offset thông qua `offset_mapping`, với hàm loss là trung bình cộng của cross-entropy tại điểm đầu và điểm cuối.

Tóm lại, chuỗi chuyển dịch `Sequence Classification → Token Classification → Span Prediction` cho thấy sức mạnh mô-đun hóa của Transformer: chỉ cần thay đổi cách đọc hidden states và thiết kế target phù hợp, cùng một backbone đã học sẵn tri thức ngôn ngữ có thể chuyển giao hiệu quả sang các tác vụ có cấu trúc đầu ra ngày càng tinh vi hơn. Đây cũng là nền tảng trực tiếp để bước sang LAB 11 (Semantic Retrieval) và LAB 12 (RAG) khi context không còn được cho trước mà phải tự truy xuất từ kho tài liệu lớn.
