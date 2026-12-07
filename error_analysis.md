# Error Analysis — LAB 10 (Extractive Question Answering)

Phân tích lỗi được thực hiện trên tập Test (`N = 1,000` mẫu từ SQuAD validation split) của mô hình **Fine-tuned DistilBERT** (`EM = 63.70%`, `F1 = 73.55%`).

---

## 1. Phân tích `EM = 0` nhưng `F1 > 0` (Section 20)

Dưới đây là 5+ ví dụ điển hình khi mô hình dự đoán đúng vùng thông tin nhưng lệch ranh giới (khiến `EM = 0` dù `F1 > 0`):

| # | Question | Gold | Prediction | F1 | Giải thích |
|:-:|:---|:---|:---|:-:|:---|
| 1 | What does the IPCC not do? | `does not carry out research nor does it monitor climate related data` | `carry out research` | 0.500 | Model chỉ trích xuất một phần của vị ngữ, bỏ sót phần phủ định `does not` và vế sau `nor does it...`. |
| 2 | What were the origins of the Raouliii family? | `Norman mercenary` | `Italo-Norman` | 0.500 | Có cùng token `Norman` nhưng model chọn thực thể liên quan khác xuất hiện trong cùng đoạn văn. |
| 3 | Why did the 5th president of the university decide to get rid of the football program? | `to emphasize academics over athletics` | `emphasize academics over athletics` | 0.889 | Lệch đúng 1 từ chức năng `to` ở đầu span -> F1 rất cao (0.889) nhưng EM = 0. |
| 4 | Were the restored tapes able to have color added to them to enhance the picture or did they remain black and white? | `black and white` | `The restored video, remaining in black and white` | 0.833 | Bao gồm thừa cụm chủ-vị dẫn nhập ở đầu; sau chuẩn hóa bỏ `the`, trùng khớp 100% phần cốt lõi nhưng dư từ nên EM = 0. |
| 5 | What caused changes in the Amazon rainforest vegetation? | `the Last Glacial Maximum (LGM) and subsequent deglaciation` | `deglaciation` | 0.250 | Chỉ lấy phần nguyên nhân cuối cùng, bỏ sót cụm danh từ chính phía trước. |
| 6 | Classifying the stages of what is important to mapping aspects of the Amazon? | `tree growth` | `tree growth stages` | 0.800 | Dư thêm 1 danh từ `stages` ở cuối span (vốn đã xuất hiện trong câu hỏi). |

**Nhận xét:** `EM` cực kỳ nghiêm ngặt — chỉ cần thừa/thiếu 1 giới từ (`to`), mạo từ, hoặc danh từ phụ (`stages`) là `EM = 0`, trong khi `F1` phản ánh chính xác hơn mức độ chồng lấn nội dung.

---

## 2. Phân tích lỗi chi tiết: Wrong Start, Wrong End & Wrong Span (Section 24)

### A. 5+ ví dụ Wrong Start (đúng `end`, sai `start`)

| Question | Gold | Prediction | Error type | Explanation |
|:---|:---|:---|:---|:---|
| Why did the 5th president of the university decide to get rid of the football program? | `to emphasize academics over athletics` | `emphasize academics over athletics` | `wrong boundary` | Bỏ sót infinitive marker `to` ở đầu cụm mục đích. |
| Were the restored tapes able to have color added to them... or did they remain black and white? | `black and white` | `The restored video, remaining in black and white` | `wrong start` | Dự đoán `start` quá sớm, bao gồm cả mệnh đề chính thay vì chỉ tính từ trả lời. |
| What caused changes in the Amazon rainforest vegetation? | `the Last Glacial Maximum (LGM) and subsequent deglaciation` | `deglaciation` | `partial answer` | Bắt đầu trễ ở danh từ cuối cùng trong chuỗi nguyên nhân ghép `A and B`. |
| Other than the Ijssel, where does the water from the Pannerdens Kanaal redsitrubute? | `Nederrijn` | `the IJssel and Nederrijn` | `wrong start` | Câu hỏi có điều kiện loại trừ *"Other than the Ijssel"*, nhưng model vẫn gộp cả `the IJssel` vào span. |
| In which year was the Musical Instruments gallery closed? | `2010` | `25 February 2010` | `wrong boundary` | Câu hỏi chỉ hỏi năm (`In which year`), model trích xuất cả ngày tháng đầy đủ. |

### B. 5+ ví dụ Wrong End (đúng `start`, sai `end`)

| Question | Gold | Prediction | Error type | Explanation |
|:---|:---|:---|:---|:---|
| Classifying the stages of what is important to mapping aspects of the Amazon? | `tree growth` | `tree growth stages` | `wrong end` | Kéo dài `end` qua từ `stages` dù `stages` đã có trong câu hỏi. |
| The loss of biodiversity may be the result of what, according to environmentalists? | `destruction of the forest` | `destruction of the forest, and also about the release of the carbon contained within the vegetation, which could accelerate global warming` | `wrong end` | Không dừng lại ở dấu phẩy mà kéo dài hết cả mệnh đề bổ sung phía sau. |
| Many organizations have recently called for broader acceptance of which community? | `LGBT` | `LGBT community within the UMC` | `wrong boundary` | Kéo dài thêm cụm giới từ `community within the UMC`. |
| Where can you see greyhound racing in Newcastle? | `Brough Park` | `Brough Park in Byker` | `wrong end` | Gộp thêm địa danh cấp nhỏ hơn (`in Byker`) vào cuối span. |
| Whose theory did Tesla disagree with? | `Einstein's` | `Einstein's theory of relativity` | `wrong boundary` | Câu hỏi hỏi *Whose* (sở hữu của ai), nhưng model lấy cả cụm `Einstein's theory of relativity`. |

### C. 5+ ví dụ Wrong Span (sai cả `start` và `end`)

| Question | Gold | Prediction | Error type | Explanation |
|:---|:---|:---|:---|:---|
| What was the name of the story from the third Torchwood series? | `Children of Earth` | `Miracle Day` | `distractor` | `Miracle Day` là tên của series thứ tư xuất hiện gần đó, gây nhầm lẫn thứ tự series. |
| Who won the battle of Lake George? | `inconclusively, with both sides withdrawing from the field` | `Dieskau` | `question ambiguity` / `distractor` | Model kỳ vọng câu hỏi `Who` phải là tên người (`Dieskau`), trong khi đáp án thực tế là kết quả bất phân thắng bại. |
| The mountain ranges tail off into what kind of geographical formation? | `valleys` | `Transverse and Peninsular Ranges` | `distractor` | Nhầm sang tên dãy núi cụ thể thay vì loại địa hình (`valleys`). |
| At what speed did the turbine operate? | `16,000 rpm` | `100–5,000 hp` | `distractor` | Cùng là cặp số + đơn vị kỹ thuật trong đoạn văn, model chọn nhầm công suất (`hp`) thay vì tốc độ (`rpm`). |
| What sea bordered Genghis Khan's empire to the east when he died? | `Sea of Japan` | `Caspian Sea` | `distractor` | Trong câu *"stretched from the Caspian Sea to the Sea of Japan"*, có hai thực thể biển cạnh nhau nên model chọn nhầm thực thể đầu tiên. |

---

## 3. Thống kê Wrong Start vs Wrong End (Section 25)

Trên 1,000 mẫu kiểm thử (có 363 mẫu `EM = 0`):
- **`#wrong_start` (đúng `end`, sai `start`):** **69**
- **`#wrong_end` (đúng `start`, sai `end`):** **59**
- **`both_wrong` (sai cả hai hoặc lệch vùng):** **235**

### Giả thuyết về nguyên nhân:
1. **Tại sao `#wrong_start` (69) cao hơn nhẹ so với `#wrong_end` (59)?**
   - Trong tiếng Anh, phần **bắt đầu** của một cụm danh từ/cụm giới từ thường chứa các từ chức năng mơ hồ về ranh giới chú thích như mạo từ (`the`, `a`), giới từ (`to`, `in`, `on`), hoặc tính từ bổ nghĩa (`traditional Chinese`, `25 February`). Người gán nhãn SQuAD đôi khi giữ hoặc bỏ các từ chức năng đầu cụm, khiến phân phối xác suất `P(start)` bị phân tán hơn so với `P(end)` (vốn thường kết thúc rõ ràng tại danh từ chính hoặc dấu câu `.` / `,`).
2. **Tại sao `both_wrong` chiếm đa số (235)?**
   - Chủ yếu rơi vào lỗi **distractor** (chọn nhầm thực thể cùng loại trong cùng đoạn văn như `Caspian Sea` vs `Sea of Japan`, `Miracle Day` vs `Children of Earth`) hoặc câu trả lời dài (`7+ tokens`) khiến cả hai đầu span đều dịch chuyển.

---

## 4. Đối chiếu với Prediction trước thí nghiệm

| Prediction | Kết quả thực tế | Kết luận |
|:---|:---|:---|
| **P1 (Từ khóa giống nhau gây nhầm)** | Transformer đạt `73.55% F1` (vượt xa Baseline `18.42%`), nhưng lỗi `both_wrong` chủ yếu vẫn do distractor cùng loại. | **Đúng** |
| **P2 (Span dài khó dự đoán ranh giới hơn)** | Nhóm `2–3 tokens` đạt `EM=70.23%`, nhóm `7+ tokens` tụt xuống `EM=31.71%` (`F1=54.45%`). | **Đúng hoàn toàn** |
| **P3 (Context nhiều thông tin nhiễu)** | Nhiều câu hỏi có `EM=0` do chọn nhầm câu/thực thể gây nhiễu nằm ngay cạnh thông tin đúng. | **Đúng** |
| **P4 (Đảo thứ tự câu ảnh hưởng nhẹ–TB)** | Mô hình phụ thuộc vào ngữ cảnh lân cận và từ khóa câu hỏi (`HighOverlap` 78.6% F1 vs `LowOverlap` 60.7% F1). | **Phù hợp** |
