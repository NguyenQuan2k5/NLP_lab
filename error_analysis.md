# LAB 09 — Error Analysis & Context Analysis

## 1. Experiment 4 — Entity Type Analysis

Kết quả đánh giá theo từng loại thực thể trên tập **CoNLL-2003 Test** (từ [entity_metrics.csv](file:///d:/hus/NLP/lab9/entity_metrics.csv)):

| Entity | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `PER` | 0.9687 | 0.9579 | **0.9633** | 1615 |
| `LOC` | 0.9296 | 0.9358 | **0.9327** | 1666 |
| `ORG` | 0.8882 | 0.9181 | **0.9029** | 1661 |
| `MISC` | 0.7793 | 0.8248 | **0.8014** | 702 |

**Giải thích sự khác biệt giữa các loại thực thể:**
1. **Số lượng training examples:** `PER`, `LOC`, `ORG` có số lượng mẫu lớn và cân bằng (~1615–1666 thực thể trong tập test), trong khi `MISC` chỉ có `702` mẫu — ít hơn một nửa, khiến mô hình học ít mẫu đa dạng hơn.
2. **Lexical patterns:** Tên người (`PER`) thường có cấu trúc ổn định (Họ + Tên, viết hoa đầu từ, đi kèm chức danh hoặc động từ hành động). Địa danh (`LOC`) thường là danh sách đóng tương đối ổn định (tên quốc gia, thành phố). Ngược lại, `MISC` là lớp "tập hợp phần còn lại" (quốc tịch, tên giải đấu, ngôn ngữ, sự kiện, luật...) nên không có mẫu từ vựng đồng nhất.
3. **Ambiguity (Tính mơ hồ):** `ORG` và `LOC` thường xuyên giao thoa trong tin tức thể thao/chính trị (ví dụ `"Barcelona"`, `"NEW YORK"`, `"WASHINGTON"` vừa là tên thành phố `LOC`, vừa là tên đội bóng/tổ chức `ORG`).
4. **Context & Domain:** Tập test của CoNLL-2003 chứa nhiều tiêu đề viết hoa toàn bộ (`ALL CAPS`) và bảng tỉ số thể thao — khác với văn xuôi thông thường. Khi mất tín hiệu viết hoa chữ cái đầu (do toàn câu viết hoa), mô hình dễ nhầm lẫn `ORG`, `LOC` và `O`.
5. **Entity boundary:** Các thực thể `ORG` và `MISC` thường dài và chứa giới từ, dấu nháy hoặc năm (ví dụ `"AFRICAN CUP WINNERS ' CUP"`, `"1995 World Cup"`), làm tăng nguy cơ sai ranh giới so với `PER`/`LOC`.

---

## 2. Experiment 5 — Entity Length Analysis

Biểu đồ [entity_length_analysis.png](file:///d:/hus/NLP/lab9/entity_length_analysis.png) cho thấy hiệu năng entity-level F1 theo độ dài thực thể (1, 2, 3, 4+ tokens), đồng thời kiểm chứng **Prediction 2**:
- Các thực thể ngắn (1–2 tokens) chiếm đa số và đạt F1 cao hơn nhờ ít điểm gãy ranh giới.
- Các thực thể dài (3 và đặc biệt là 4+ tokens) có F1 giảm rõ rệt do tiêu chuẩn **exact span match**: chỉ cần lệch 1 token ở đầu hoặc cuối (ví dụ bỏ sót `"1995"` trong `"1995 World Cup"` hay tách `"National stadium"` thành `"National"`), toàn bộ thực thể bị tính là 1 FP + 1 FN.

---

## 3. Experiment 6 — Error Analysis

Dưới đây là phân tích 15 lỗi thực tế trích xuất từ tập **CoNLL-2003 Test** (5 False Positives, 5 False Negatives, 5 Boundary Errors):

### A. False Positives (5 mẫu)

| Text | Gold | Prediction | Error type | Explanation |
| :--- | :--- | :--- | :--- | :--- |
| `LUCKY` (trong *"SOCCER - JAPAN GET LUCKY WIN , CHINA IN SURPRISE DEFEAT ."*) | `O` | `LOC` | `spurious entity` / `domain shift` | Tiêu đề viết hoa toàn bộ (`ALL CAPS`) làm mất tín hiệu viết hoa của tên riêng; mô hình nhầm tính từ `LUCKY` thành thực thể. |
| `C` (trong *"...in a Group C championship match on Friday ."*) | `O` | `MISC` | `spurious entity` / `context-dependent entity` | Ký tự viết hoa đơn lẻ `"C"` sau `"Group"` dễ bị nhầm với tên giải đấu/hạng mục (`MISC`). |
| `AUSTRALIAN` (trong *"CRICKET - LARA SUFFERS MORE AUSTRALIAN TOUR MISERY ."*) | `O` | `LOC` | `spurious entity` / `wrong entity type` | Trong tiêu đề viết hoa, từ chỉ quốc tịch `"AUSTRALIAN"` bị nhận nhầm thành địa danh `LOC` (thường ở văn xuôi là `MISC` hoặc `O` tùy cụm). |
| `Contractors` (trong *"Contractors won 4-0 on aggregate ."*) | `O` | `ORG` | `ambiguous entity` / `spurious entity` | Đứng đầu câu (viết hoa) và đi trước động từ `"won 4-0"` nên ngữ cảnh giống hệt một đội bóng (`ORG`), dù thực tế trong câu này chỉ là danh từ chung. |
| `NFC` (trong *"...to clinch the first NFC playoff berth ."*) | `O` | `ORG` | `rare entity` / `spurious entity` | Từ viết tắt giải đấu thể thao Mỹ (`NFC` — National Football Conference) ít gặp trong train hoặc được gán không nhất quán với viết tắt tổ chức. |

### B. False Negatives (5 mẫu)

| Text | Gold | Prediction | Error type | Explanation |
| :--- | :--- | :--- | :--- | :--- |
| `ITALY` (trong *"RUGBY UNION - CUTTITTA BACK FOR ITALY AFTER A YEAR ."*) | `LOC` | `O` | `missing entity` / `domain shift` | Toàn bộ tiêu đề viết hoa (`ALL CAPS`) khiến mô hình không phân biệt được `ITALY` với các từ thông thường xung quanh (`BACK`, `FOR`, `YEAR`). |
| `CAMPESE` (trong *"RUGBY UNION - LITTLE TO MISS CAMPESE FAREWELL ."*) | `PER` | `O` | `rare entity` / `subword alignment` | Tên riêng hiếm (`CAMPESE`) trong câu `ALL CAPS` bị tách subword và thiếu tín hiệu chữ hoa thường nên mô hình bỏ sót thành `O`. |
| `WEST INDIES` (trong *"CRICKET - AUSTRALIA V WEST INDIES WORLD SERIES SCOREBOARD ."*) | `LOC` | `O` | `missing entity` / `domain shift` | Tiêu đề bảng tỉ số viết hoa toàn bộ làm mất đặc trưng hình thái của cụm địa danh/đội tuyển `WEST INDIES`. |
| `EAGLES` (trong *"NFL AMERICAN FOOTBALL-COLTS CLOBBER EAGLES TO STAY IN PLAYOFF HUNT ."*) | `ORG` | `O` | `ambiguous entity` / `domain shift` | Trong ngữ cảnh `ALL CAPS` và có từ ghép `FOOTBALL-COLTS`, từ `EAGLES` (danh từ chung số nhiều) bị mô hình bỏ qua thành `O`. |
| `PACE` (trong *"NCAA AMERICAN FOOTBALL-OHIO STATE 'S PACE FIRST REPEAT LOMBARDI AWARD WINNER ."*) | `PER` | `O` | `ambiguous entity` / `rare entity` | `PACE` trùng với danh từ thường tiếng Anh ("pace") lại nằm trong tiêu đề `ALL CAPS`, nên mô hình không nhận ra đây là tên cầu thủ (`PER`). |

### C. Boundary Errors (5 mẫu)

| Text | Gold | Prediction | Error type | Explanation |
| :--- | :--- | :--- | :--- | :--- |
| `1995 World Cup` (trong *"...after the 1995 World Cup..."*) | `1995 World Cup [MISC]` | `World Cup [MISC]` | `wrong boundary` | Mô hình nhận diện đúng `"World Cup"` là `MISC`, nhưng bỏ sót năm `"1995"` ở đầu span vì số năm thường được gán nhãn `O`. |
| `Melbourne Cricket Ground` (trong *"...at the Melbourne Cricket Ground on Friday ."*) | `Melbourne [LOC]` | `Melbourne Cricket Ground [LOC]` | `wrong boundary` | Mô hình gộp cả tên sân vận động (`Melbourne Cricket Ground`) thành một `LOC` dài, trong khi nhãn vàng của CoNLL-2003 chỉ gán `Melbourne [LOC]`. |
| `ENGLISH F.A. CUP` (trong *"SOCCER - ENGLISH F.A. CUP SECOND ROUND RESULT ."*) | `ENGLISH F.A. CUP [MISC]` | `ENGLISH [MISC]` + `F.A. CUP [MISC]` | `wrong boundary` | Mô hình tách nhầm 1 thực thể dài thành 2 thực thể `MISC` rời nhau do gán `B-MISC` cho `F.A.` thay vì `I-MISC`. |
| `National stadium` (trong *"...at the National stadium on Friday..."*) | `National stadium [LOC]` | `National [LOC]` | `wrong boundary` | Từ `"stadium"` viết thường khiến mô hình ngắt biên sớm sau `"National"` và gán `"stadium"` là `O`. |
| `NHL ICE HOCKEY` (trong *"NHL ICE HOCKEY - STANDINGS AFTER THURSDAY 'S GAMES ."*) | `NHL [ORG]` | `NHL ICE [MISC]` | `wrong boundary` + `wrong entity type` | Trong tiêu đề `ALL CAPS`, mô hình mở rộng nhầm sang từ `"ICE"` và đổi loại thực thể từ `ORG` sang `MISC`. |

---

## 4. Context Analysis (Cùng bề mặt từ — Khác loại thực thể)

Trong tập **CoNLL-2003 Test**, nhiều từ có cùng surface form nhưng mang nhãn thực thể hoàn toàn khác nhau tùy ngữ cảnh:

1. **`Barcelona`** (`LOC` vs. `ORG`):
   - `LOC`: *"FIFA 's players ' status committee , meeting in **Barcelona** , decided that..."* (chỉ thành phố diễn ra cuộc họp, đứng sau giới từ `"in"`).
   - `ORG`: *"**Barcelona** ( Spain ) 9 4 5 13"* (chỉ câu lạc bộ bóng đá trong bảng xếp hạng).
2. **`NEW YORK`** (`LOC` vs. `ORG`):
   - `LOC`: *"**NEW YORK** 1996-12-06"* (địa điểm phát hành bản tin).
   - `ORG`: *"**NEW YORK** 10 6 .625 3"* (đội thể thao trong bảng thống kê thắng/thua).
3. **`Victoria`** (`LOC` vs. `ORG`):
   - `LOC`: *"...the four-day Sheffield Shield match between Tasmania and **Victoria** at Bellerive Oval..."* (bang/địa danh).
   - `ORG`: *"...lead **Victoria** 's fightback in their Sheffield Shield match against Tasmania..."* (đội bóng cricket đại diện bang).

*(Ngoài ra còn có `WASHINGTON`, `BOSTON`, `MONTREAL`, `BUFFALO` đều xuất hiện với cả hai vai trò `LOC` và `ORG` và được mô hình `bert-base-cased` phân biệt chính xác trong phần lớn trường hợp.)*

**Vì sao Contextual Representation vượt trội hơn Static Embedding?**
- Với **static embedding** (LAB 03 như Word2Vec/GloVe), mỗi từ chỉ có **một vector cố định duy nhất** bất kể câu chứa nó là gì (`"Barcelona"` luôn có cùng một vector). Do đó, classifier không thể phân biệt `"in Barcelona"` (`LOC`) và `"Barcelona 9 4 5 13"` (`ORG`) nếu chỉ dựa vào vector của chính từ đó.
- Với **contextual representation** (LAB 08 → LAB 09), Transformer tính toán biểu diễn $h_t$ của mỗi token dựa trên **Self-Attention với toàn bộ câu**. Nhờ đó, `"Barcelona"` đứng sau `"meeting in"` nhận ngữ cảnh địa điểm (`LOC`), còn `"Barcelona"` đi kèm chuỗi số liệu bảng xếp hạng nhận ngữ cảnh tổ chức/đội bóng (`ORG`). Đây là lý do cốt lõi giúp token-level contextual prediction đạt bước nhảy vọt từ **0.6976** (Baseline) lên **0.9158** (Transformer) ở mức entity-level F1.
