# Context hội thoại đa dạng

Bản cập nhật này cải thiện cách ứng dụng cung cấp và kiểm chứng context. Không huấn luyện lại trọng số model, không thêm provider, database hoặc memory xuyên tài khoản.

## Thay đổi chung

- Backend lấy tối đa 40 lượt đã kết thúc từ snapshot hội thoại hiện có, thay vì 10. Python chấp nhận tối đa 81 message cho planner, completion, NLU và agent. Vẫn giới hạn kích thước context: planner/completion mặc định 24 KiB, NLU 16 KiB, agent theo ngân sách hiện có.
- Message mang ID và thời điểm nhận để model phân biệt thời điểm của các cách nói tương đối. Không sửa câu gốc của khách thành một bản tóm tắt do AI suy đoán.
- Tham chiếu xe và ngày gợi ý được gửi riêng, giữ thứ tự hiển thị, ID, tên xe, thông tin giá lịch sử và nguồn message. Khi rút gọn câu trả lời cũ, model vẫn đọc được danh sách xe để giải quyết “chiếc thứ tư/thứ năm”. Giữ tối đa tám nhóm tham chiếu và 20 mục mỗi nhóm; dữ liệu này không chứng minh giá/lịch trống hiện tại.
- Giữ câu trả lời/câu hỏi gần nhất để hiểu “đúng rồi”, “không”, “con đó”. Giữ yêu cầu ban đầu ngắn khi có thể, luôn giữ nguyên tin mới nhất. Khi vượt ngân sách vẫn phải loại bỏ context cũ; không có cam kết nhớ vô hạn.
- Dùng chung quy tắc về đổi từng trường, phủ định, reset, quay lại chủ đề, so sánh, ngân sách tổng/ngày và ngày/giờ. appliedFilters của một lần tra cứu không được biến thành yêu cầu khách đã xác nhận.
- Cho phép bằng chứng riêng của giờ nhận/trả từ câu khách đã nói trước đó khi chỉ đổi ngày. Không lấy giờ do AI/RAG tự gợi ý làm bằng chứng khách đã cung cấp.
- Một yêu cầu cần hỏi rõ không bắt buộc có từ khóa tìm kiếm. Câu hỏi làm rõ không bị đưa đi tìm CMS; chữ số trong câu hỏi chỉ được lặp lại khi có trong lời khách. Quyền, quote, xác nhận và nghiệp vụ vẫn do Backend kiểm soát.

## Kiểm thử

`tests/fixtures/assistant_context_scenarios.json`: 32 tình huống viết riêng thuộc 15 nhóm, bao gồm sửa yêu cầu, tiếng lóng, ngân sách, tham chiếu thứ tự, phủ định, so sánh, quay lại chủ đề, grounding, mixed intent, ngày, mơ hồ, reset, câu trả lời ngắn, chọn xe và hội thoại dài.

Từ thư mục MoveVN-Python:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_context.py
.\.venv\Scripts\python.exe scripts/evaluate_context.py --live --family long_context --limit 2 --output docs/context-evaluation.json
```

Lệnh đầu chỉ kiểm tra corpus/contract, không đánh giá chất lượng model. `--live` gọi planner Python đang chạy, dùng model đang cấu hình và có thể tiêu tốn quota. Không thực thi tool xe/booking/thanh toán, không tạo giao dịch. Điểm là invariant cụ thể của planner, chưa đo naturalness hoặc tỷ lệ hoàn thành nghiệp vụ thực tế.

Kết quả đã chạy:

- Python: 263 test đạt, gồm context packing, giữ nguyên tin mới, giữ mục 4/5, mốc thời gian từng message, chuyển ngày nhưng giữ giờ có bằng chứng, chống lấy tham chiếu từ lời khách và các test cũ.
- Backend: 83 test liên quan đạt; có chuỗi hơn 10 lượt và câu hỏi có ngày do khách cung cấp; số tự bịa không được hiển thị.
- `context-live-evaluation.json`: tám tình huống chọn để kiểm tra bằng model thật đều đạt ở lượt cuối. File giữ cả attempts trước đó có rate limit và lỗi clarification được phát hiện/sửa. Đây là mẫu nhỏ có thử lại, không phải 8/8 first-pass, không chứng minh toàn bộ 32 tình huống hoặc đạt SLO production.
- Với “đổi sang ngày 8”, model thật hỏi: “Bạn muốn đổi ngày nhận xe sang ngày 8/11 hay muốn đổi ngày trả xe sang ngày 8/11?”

## Nạp bản mới

Restart Python đang dùng trước, rồi restart Backend, sau đó tải lại Web. Reader Python mới cần có trước khi Backend gửi metadata/lịch sử dài hơn. Không cần migration, không thay đổi cấu hình Admin và không tự khởi động thêm server.

## Kiểm tra bổ sung input/output và UI

- Compaction ưu tiên message đang được provenance state tham chiếu; giữ đầu/cuối câu hỏi gần nhất. Khi buộc bỏ lời khách, gửi `omittedCustomerTurns` để model không xem context thiếu là reset yêu cầu.
- Mã nhiên liệu/hộp số được chuẩn hóa tại schema; optional null của read filters không gửi sang tool C#. Tham số không hợp lệ bị từ chối, không âm thầm mở rộng điều kiện.
- Kiểm tra thông số định lượng với catalog tool hiện tại; tối đa một repair rồi trả lời thiếu dữ liệu trung thực. Backend áp dụng kiểm tra bổ sung. Đây là kiểm tra đại lượng có giới hạn, chưa chứng minh mọi ý nghĩa hoặc thuộc tính trong lời văn.
- Evaluator trả exit code 1 khi sai/mất mẫu và yêu cầu intent CLARIFICATION thực sự; không cho OUT_OF_SCOPE + tools rỗng vượt gate.
- Lần chạy cuối: 293 test Python đạt. `chat-quality-final-evaluation.json`: 32/32 planner; completion 3/4 sau sửa tiêu chí chấm outage (bộ chấm đầu cho qua câu “không tìm thấy xe” khi tra cứu lỗi). `chat-quality-live-evaluation.json` giữ baseline 27/32 planner và 2/4 completion sau chấm lại, cả output/verdict gốc vẫn lưu. Các file recheck giữ cả lần chưa đạt; không đổi kết quả cũ thành đạt bằng retry.
- Lượt output sau sửa đường unavailable: `chat-quality-output-final.json` có hai ca đạt và hai ca gọi model hết deadline 22 giây. Outage dùng câu trả lời tất định, 0 model calls; mixed policy/outage có kiểm tra riêng. Provider reliability chưa được chứng minh; không thể gọi đây là chứng nhận toàn bộ case đạt hoặc đủ gate production.
- Chi tiết thay đổi Web/Mobile/Backend, test và giới hạn: `MoveVN-Backend/docs/chatbot-quality-review.md`.
