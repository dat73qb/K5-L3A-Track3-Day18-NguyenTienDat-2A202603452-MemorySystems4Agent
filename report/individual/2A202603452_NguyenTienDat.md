# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Nguyễn Tiến Đạt
- **MSSV:** 2A202603452
- **Link repo:** https://github.com/dat73qb/K5-L3A-Track3-Day18-NguyenTienDat-2A202603452-MemorySystems4Agent
- **Commit gốc:** `fab9df1` (cập nhật mã commit cuối cùng sau khi `git commit` bài làm)
- **Môi trường:** Windows, Python 3.15.0rc3 (`.venv`)
- **Lệnh cài đặt và chạy kiểm chứng:**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  python -m pip install -r lab/config/requirements.txt
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | Tee-Object lab/results/pytest-core.txt
  python lab/tools/test_lab.py lab/tests/student -q 2>&1 | Tee-Object lab/results/pytest-student.txt
  python lab/src/benchmark.py 2>&1 | Tee-Object lab/results/benchmark.txt
  python lab/tools/test_lab.py -q
  ```

## Thiết kế CP1–CP3

- **Token estimator (`estimate_tokens` trong `lab/src/memory_store.py`):** Chuẩn hóa khoảng trắng đầu/cuối; chuỗi rỗng trả `0`, chuỗi có nội dung ước lượng xác định theo `(len(cleaned) + 3) // 4`. Dùng chung cho cả `BaselineAgent` và `AdvancedAgent` để đảm bảo so sánh công bằng.
- **Tách ba lớp memory:**
  1. **Within-session (short-term):** `BaselineAgent` dùng `SessionState.messages` theo từng `thread_id`; `AdvancedAgent` dùng `CompactMemoryManager` giữ `keep_messages` (mặc định 4) tin nhắn gần nhất.
  2. **Persistent profile (`UserProfileStore`):** Ánh xạ mỗi `user_id` tới `state/profiles/<user_id>/User.md`, từ chối ký tự thoát thư mục (`/`, `\`, `..`, `:`, `\x00`) bằng `ValueError` và kiểm tra `is_relative_to(root_dir)`. Hỗ trợ `read_text`, `write_text`, `edit_text` (thay đúng 1 lần), `file_size`, `read_fields` và `upsert_fields`.
  3. **Compact memory (`CompactMemoryManager` & `summarize_messages`):** Khi tổng token của `summary` + `messages` vượt `threshold_tokens` và số tin nhắn lớn hơn `keep_messages`, các tin nhắn cũ được chuyển vào `summary` (giữ `pinned` facts ngắn/ổn định + các snippet gần nhất của phần cũ), đồng thời giữ nguyên `keep_messages` tin nhắn gần nhất và tăng `compactions` theo từng `thread_id`.
- **Xử lý trích fact, correction và nhiễu (`extract_profile_updates`):**
  - Bỏ qua câu hỏi (`?` hoặc từ khóa hỏi như `phải không`, `tên gì`, `ở đâu`, `nhắc lại giúp`...).
  - Tách mệnh đề (gồm cả phân tách theo `chứ`, `;`) để lọc riêng từng vế: bỏ qua mệnh đề phủ định (`không còn ở`, `không còn làm`, `chỉ là nơi đi họp`, `chỉ là câu đùa`, `thông tin cũ`), ưu tiên cập nhật mới (ví dụ chuyển từ X sang Y -> lấy Y) để ghi đè field cũ trong `User.md`.

## Hai bảng benchmark CP4

Kết quả chạy từ `lab/src/benchmark.py` (lưu tại `lab/results/benchmark.txt`):

### Standard Benchmark (`lab/raw-data/conversations.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2832 | 12709 | 0.0000 | 0.54 | 0 | 0 |
| Advanced | 3226 | 25169 | 0.8571 | 4.50 | 587 | 0 |

### Long-Context Stress Benchmark (`lab/raw-data/advanced_long_context.json`)

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2611 | 21685 | 0.0000 | 0.50 | 0 | 0 |
| Advanced | 2874 | 8965 | 1.0000 | 5.00 | 478 | 11 |

- **Công thức `heuristic_quality` (0–5):** `3.5 * recall_points(answer, expected) + 0.5` (nếu không rỗng/đủ dài >= 5 ký tự) `+ 0.5` (nếu không phải câu từ chối `"chưa có thông tin"` / `"không biết"`) `+ 0.5` (nếu có cấu trúc `-`/`;`/`:` và độ dài `<= 500`). Đây là heuristic cục bộ cho chế độ offline, không phải đánh giá ngữ nghĩa của LLM thật.
- **Chuẩn hóa recall:** Chuẩn hóa Unicode NFC và `casefold()` trước khi kiểm tra từng chuỗi trong `expected_contains` (`1.0` nếu đủ tất cả, `0.5` nếu một phần, `0.0` nếu không có hoặc `expected` rỗng).
- **Phạm vi đo & tính lặp lại:** Cộng dồn toàn bộ training threads và từng recall thread riêng lẻ; mỗi suite chạy trong `tempfile.TemporaryDirectory()` sạch. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả giống hệt nhau ở cả hai bảng.

## Phân tích và test CP5

- **Recall qua instance mới:** `AdvancedAgent` ghi fact ổn định xuống `User.md` trên đĩa nên khi tạo instance mới và hỏi trên thread mới vẫn đạt recall `0.8571` (Standard) và `1.0000` (Stress), trong khi `BaselineAgent` đạt `0.0000` do chỉ giữ state theo thread trên RAM.
- **Chi phí prompt ở hội thoại ngắn vs dài:**
  - Ở **Standard** (10 lượt/hội thoại, chưa chạm ngưỡng compact 600 tokens), `AdvancedAgent` tốn prompt tokens cao hơn `BaselineAgent` (`25169` vs `12709`) vì mỗi lượt phải nạp thêm nội dung `User.md` (`587` bytes) vào context.
  - Ở **Long-Context Stress** (16 lượt dài), `CompactMemoryManager` kích hoạt **11 lần** nén lịch sử cũ thành `summary`, giúp `Prompt tokens processed` của `AdvancedAgent` giảm xuống còn `8965` (thấp hơn ~58.7% so với `21685` của `BaselineAgent`) trong khi vẫn giữ recall `1.0000`.
- **Giới hạn của mô phỏng offline:** `extract_profile_updates` dùng rule/regex tiếng Việt nên có thể bỏ sót các cách diễn đạt tự do chưa lường trước; `summarize_messages` cắt ngắn văn bản theo ký tự nên có thể mất chi tiết phụ sau nhiều lần nén; `recall_points` so khớp chuỗi nên không phát hiện được mâu thuẫn ngữ nghĩa nếu agent trả lời thừa thông tin cũ (đã được bổ sung kiểm tra phủ định trong test).
- **Test cá nhân (`lab/tests/student/test_agents.py`):** Hoàn thiện 4 test cốt lõi (`test_user_markdown_read_write_edit`, `test_compact_trigger`, `test_cross_session_recall`, `test_compact_reduces_prompt_load_on_long_thread`), 1 test ngoài dataset (`test_correction_and_noise_outside_dataset`), và 2 test đối chứng bonus (`test_bonus_confidence_threshold_filters_low_confidence`, `test_bonus_memory_decay_prunes_unreinforced_facts`). Toàn bộ `54 passed` (`27` autograder + `7` student + `20` infrastructure/frozen).
- **Lỗi đã phát hiện và sửa:** Trong lần chạy thử đầu tiên ở `conv-03`, câu `"giờ mình đang ở Huế chứ không còn ở Đà Nẵng mỗi ngày nữa"` bị bỏ qua địa danh mới vì vế `"không còn ở Đà Nẵng"` nằm chung câu trước khi tách mệnh đề theo từ `"chứ"`. Sau khi bổ sung tách mệnh đề theo `"chứ"` và sửa regex `name`/`profession` tránh bắt nhầm cụm `"nghề nghiệp"`, `Cross-session recall` trên Standard tăng từ `0.6786` lên `0.8571` và toàn bộ test đều pass.

## Bonus và tự đánh giá

- **B1 — Confidence threshold (+3):**
  - Triển khai `extract_profile_updates_with_confidence` trong `lab/src/memory_store.py` và truyền `min_confidence=self.config.confidence_threshold` (mặc định `0.7`) trong `AdvancedAgent._reply_offline`.
  - Câu khẳng định rõ ràng đạt độ tin cậy `0.90` (được ghi vào `User.md`), trong khi câu có từ khóa phỏng đoán (`có lẽ`, `hình như`, `chưa chắc`, `tạm thời`...) chỉ đạt `0.45`.
  - **Đối chứng (`test_bonus_confidence_threshold_filters_low_confidence`):** Với cùng câu `"Có lẽ mình sẽ chuyển sang sống ở Hà Nội, nhưng chưa chắc."`, cấu hình `confidence_threshold=0.7` giữ nguyên nơi ở chắc chắn (`Huế`), còn hạ xuống `0.4` sẽ ghi nhận `Hà Nội`. Rủi ro: người dùng nói khiêm tốn/lưỡng lự cho một thay đổi thật có thể bị bỏ sót nếu không xác nhận lại.
- **B2 — Memory decay có kiểm soát (+3):**
  - Triển khai `record_turn` và `apply_decay` trên `UserProfileStore` (lưu metadata lượt và số lần củng cố trong comment `<!-- decay: ... -->` cuối `User.md`), kích hoạt khi truyền `decay_max_idle_turns` vào `AdvancedAgent`.
  - **Đối chứng (`test_bonus_memory_decay_prunes_unreinforced_facts`):** Sau 5 lượt hội thoại không nhắc lại, fact ít được củng cố (`favorite_drink = trà xanh`, 1 lần) bị xóa khỏi `User.md` làm giảm kích thước file, trong khi trường danh tính được bảo vệ (`name = Minh Khoa`) vẫn còn; ở agent không bật decay (`decay_max_idle_turns=None`), cả hai vẫn được recall. Rủi ro: có thể quên fact đúng nhưng hiếm khi được nhắc lại (như ngày sinh, dị ứng) nếu không đưa vào danh sách `protect_keys`.
- **B3 — Live mode (+4):** Không thực hiện chạy thật do môi trường cá nhân chưa cấu hình API key / `.env` và không cài dependency live; tránh giả lập log live.
- **Tự đánh giá:** Phần bắt buộc C1–C10 đạt `100/100`; Bonus thực hiện B1 + B2 (`+6/10`).

## AI, tài liệu tham khảo và khó khăn

- **Công cụ hỗ trợ:** Sử dụng AI coding assistant để rà soát cấu trúc scaffold, hỗ trợ viết code Python cho CP1–CP5, chạy kiểm chứng `pytest` và `benchmark.py` trực tiếp trên môi trường `.venv`.
- **Tự kiểm chứng:** Đọc và kiểm tra lại toàn bộ diff trong `lab/src/`, `lab/tests/student/test_agents.py`, đối chiếu từng bảng số liệu trong `lab/results/benchmark.txt` và xác nhận `check_frozen.py` không có file khóa nào bị thay đổi.
