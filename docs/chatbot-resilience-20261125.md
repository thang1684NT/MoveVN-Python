# Kiểm thử độ bền chatbot — 25/11/2026

## Phạm vi

Kiểm tra đầu vào người dùng, lỗi phản hồi từ AI, khôi phục ở lượt tiếp theo và xử lý dữ liệu trả về trên web/mobile. Bộ chạy live dùng AI/catalog thật qua `AssistantLatencyProbe`; hội thoại và người dùng tổng hợp nằm trong bộ nhớ. PostgreSQL được mở ở chế độ chỉ đọc. Không tạo booking thật, không sửa cấu hình/model/key trong cơ sở dữ liệu.

## Lỗi đã xử lý

- Unicode UTF-16 không hợp lệ từng gây `ArgumentException` khi chuẩn hóa. Backend chuyển thành lỗi nhập liệu có kiểm soát; tin tiếp theo trong cùng hội thoại vẫn hoàn tất.
- JSON từ nhà cung cấp lồng quá sâu và `total_tokens = Infinity` từng khiến API Python trả HTTP 500. Các lỗi được chuyển thành `AI_INVALID_RESPONSE` hoặc mã lỗi nhà cung cấp tương ứng; nhánh fallback đã cấu hình vẫn chạy được.
- Thẻ xe chứa `items` lồng quá sâu từng gây `RangeError` trên cả web và mobile. Bộ giải mã giới hạn độ sâu trước khi giao diện sử dụng dữ liệu.
- Giá âm từng bị nhận thành mức giá dương. Bằng chứng về giá giữ lại dấu âm, đồng thời vẫn chấp nhận dấu gạch nối trong khoảng giá như `500k - 1500k`.
- Phép nhân số tiền rất lớn với đơn vị triệu có thể tràn `decimal` ở ba vị trí: quan sát tin nhắn, xác minh bộ lọc và kiểm tra giá trong câu trả lời. Các vị trí này kiểm tra giới hạn trước khi nhân.
- Ngân sách `1,5 triệu/ngày` được lưu thành `1500000.0` và bị schema Money số nguyên của Python từ chối trước khi gọi AI. Backend gửi những số tiền có giá trị nguyên bằng JSON integer; cả giá tối thiểu, giá tối đa và ngân sách chuyến đi có test hợp đồng này.
- Mobile hiển thị chi tiết lỗi validation khác web. Mobile dùng cùng hành vi mặc định của web; chi tiết validation chỉ được hiển thị khi bên gọi yêu cầu ngữ cảnh biểu mẫu.

Mỗi lỗi có test hồi quy. Các thay đổi có sẵn khác trong workspace được giữ nguyên.

## Kết quả chạy AI thật ban đầu

[Báo cáo từng lượt](../artifacts/chatbot-resilience-live-20261125.md) · [Dữ liệu đầy đủ](../artifacts/chatbot-resilience-live-20261125.json)

43 kịch bản, 77 lượt, nghỉ 6 giây giữa các kịch bản, không tự thử lại lượt thất bại. Bản chạy này diễn ra trước các sửa đổi về số tiền; dữ liệu gốc được giữ nguyên.

| Chỉ số | Kết quả |
|---|---:|
| Hai dịch vụ trả health 200 sau kịch bản | 43/43 |
| Lượt hoàn tất với nội dung không trống | 48/77 |
| Từ chối đầu vào không hợp lệ đúng kỳ vọng | 5/77 |
| Lượt lỗi AI | 24/77 |
| Trong đó `AI_RATE_LIMITED` | 23 |
| Trong đó `AI_PROVIDER_ERROR` | 1 |
| Đạt tất cả điều kiện tự động của kịch bản | 47/77 |
| Lượt cuối hội thoại nhiều lượt có câu trả lời | 22/30 |

Không ghi nhận dịch vụ bị sập trong lần chạy này. Health thành công không đồng nghĩa mọi câu hỏi đều được trả lời: 5 lượt trả lời một phần vẫn bị đánh trượt. Các điều kiện kiểm tra còn phát hiện nguồn chính sách thiếu và ngôn ngữ trả lời chưa đúng. p95 của riêng các lượt hoàn tất là 5,057 giây, có tính lời chào và phản hồi dự phòng; không phải p95 của toàn bộ yêu cầu hay độ trễ trên điện thoại.

Lần kiểm tra lại nhóm số tiền được lưu riêng ở [numeric recheck](../artifacts/chatbot-resilience-numeric-recheck-20261125.md). Lần này xác nhận ca giá âm đã qua và phát hiện thêm vị trí tràn số trong bước quan sát tin nhắn trước khi gọi AI. Sau đó vị trí này cùng bộ kiểm tra giá đã được bổ sung giới hạn. [Lần kiểm tra tiếp theo](../artifacts/chatbot-resilience-numeric-final-20261125.md) xác nhận ngân sách cực lớn có phản hồi, đồng thời tái hiện lỗi hợp đồng `1500000.0` và một lượt giá âm trả lời một phần. Các kết quả này được giữ nguyên; artifact `chatbot-resilience-fixed-20261125` dành cho lần kiểm tra sau sửa hợp đồng số tiền.

[Kiểm tra sau sửa](../artifacts/chatbot-resilience-fixed-20261125.md) · [JSON đầy đủ](../artifacts/chatbot-resilience-fixed-20261125.json): 4 kịch bản/6 lượt, nghỉ 15 giây giữa các kịch bản. Cả 6 lượt có phản hồi không trống, không còn lỗi `AI_PROCESSING_ERROR` hoặc lỗi truyền định dạng số tiền. Hai lượt giá âm và ngân sách thập phân vẫn có outcome `partial`, nên chỉ 4/6 lượt qua toàn bộ điều kiện chất lượng. Hai dịch vụ trả health 200 sau cả 4 kịch bản. Đây là kiểm tra lại có chọn lọc, không thay thế kết quả 77 lượt ban đầu.

## Kiểm tra tự động

- Python: 337 test đã qua, gồm kiểm tra lỗi nhà cung cấp, lỗi mạng, fallback, schema và benchmark.
- Backend: 507 test đã qua; log nằm ở `MoveVN-Backend/tools/AssistantLatencyProbe/robustness-tests-20261125.log`. 31 test tích hợp cần PostgreSQL/MongoDB kiểm thử riêng bị bỏ qua.
- Mobile và kiểm tra tương thích web: 191 test đã qua trong 10 tệp.
- Node test phía web: 10 test đã qua.
- Tổng số test tự động đã qua: 1.045, không cộng lặp các lần chạy kiểm tra lại.
- Kiểm tra kiểu dữ liệu của web và mobile đều qua.
- Một test chạy đồng thời 24 yêu cầu với AI giả lập: 12 yêu cầu tốt trả 200, 12 phản hồi hỏng trả lỗi 502 có kiểm soát; yêu cầu tiếp theo trả 200. Đây là kiểm tra cách ly lỗi trong tiến trình, không phải đo tải nhà cung cấp AI thật.

## Chạy lại

Khởi động probe theo `MoveVN-Backend/tools/AssistantLatencyProbe/README.md` và Python với `AI_RUNTIME_CONFIG_BASE_URL=http://127.0.0.1:5171`.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/benchmark_chatbot_resilience.py --pace 15 --output artifacts/chatbot-resilience-new-run.json
.\.venv\Scripts\python.exe -X utf8 -m pytest tests/test_chatbot_resilience.py tests/test_chatbot_resilience_benchmark.py -q
```

Bộ fixture hiện có thêm ca ngân sách cực lớn, nên số ca ở lần chạy mới có thể khác bản đầu 43 ca. `--cases` chọn nhóm cần kiểm tra lại. Dùng tên artifact mới để giữ lịch sử thất bại. Pacing không bảo đảm tránh hạn mức token/ngày của nhà cung cấp.

Kết quả live không bao gồm hàng đợi production, MongoDB/Redis thật, SignalR hay thao tác trên giao diện thiết bị thật. Chưa thể kết luận mọi câu hỏi đều thành công khi các lượt lỗi quota và điều kiện chất lượng trên vẫn tồn tại.
