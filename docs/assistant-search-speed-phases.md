# Tối ưu tìm xe chatbot theo phase

Embedding vẫn là bước bắt buộc trước truy vấn vector ở cả ba phase. Không thay
đổi Admin task config, model embedding, dữ liệu xe hoặc luồng đặt xe.

## Phase 1 — Đo từng bước

Log `vehicle_search_timing` có request ID, trạng thái, tổng thời gian và thời gian
`parse` (nếu có), `embedding`, `database`, `rerank`. Không ghi câu hỏi hoặc API key.
Response nội bộ có `provider_trace.request_id` và `provider_trace.timings_ms`.

Kiểm tra:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_vehicle_search_speed.py -k "timing or failed_stage" -q
```

Đối chiếu một lần tìm kiếm bằng cùng request ID. Hai dòng HTTP 200 riêng lẻ chưa
đủ chứng minh chatbot tìm hai lần. Thời gian `/assistant/plan` và bước sinh câu
trả lời nằm ngoài phép đo search này.

## Phase 2 — Chọn cách rerank

Mặc định `AI_VEHICLE_RERANK_MODE=adaptive`:

- Câu chỉ gồm yêu cầu tìm xe, điều kiện phổ biến, tên xe/khu vực đã biết: dùng
  điểm vector + bộ lọc + điểm khớp từ, không gọi LLM rerank.
- Từ ngữ chưa nhận diện, ưu tiên, so sánh, phủ định: giữ LLM theo Admin config.
- Mỗi lượt gọi LLM có tối đa `AI_VEHICLE_RERANK_TIMEOUT_SECONDS=10` giây,
  không chia nhỏ theo số key. Timeout hoặc lỗi provider sẽ thử key/config tiếp theo;
  khi hết chuỗi hoặc hết ngân sách `REQUEST_TIMEOUT_SECONDS`, dùng điểm vector và bộ lọc.
  Timeout ngắn hơn được đặt trong Admin vẫn được tôn trọng.
- Không có xe ứng viên: trả rỗng, không gọi LLM.

Đây là nhận diện bảo thủ bằng từ vựng; câu đơn giản dùng cách diễn đạt lạ có thể
vẫn đi qua LLM. Khi fallback, chất lượng xếp hạng cho sở thích phức tạp có thể giảm.

Test các câu này trong chatbot sau khi khởi động lại Python:

| Câu hỏi | Kỳ vọng |
| --- | --- |
| Tìm xe ô tô | `rerank_mode=rule_based`, vẫn có bước embedding |
| Tìm xe Toyota 7 chỗ dưới 1 triệu tại Đà Nẵng | Nhánh đơn giản khi tên Toyota có trong ứng viên; xe không vượt bộ lọc |
| Find automatic 7 seats under 1000000 in Da Nang | Nhánh đơn giản nếu parser cung cấp đúng bộ lọc |
| Xe cho gia đình, ưu tiên tiết kiệm xăng và đi đèo tốt | Thử LLM; `llm` hoặc `rule_based_timeout/fallback` |
| Tìm xe không phải Toyota | Không phân loại thành câu đơn giản |

Không coi log `rule_based_timeout` là xác nhận yêu cầu sở thích/phủ định đã được
đáp ứng đầy đủ. Kiểm tra kết quả và phản hồi cuối trước khi đánh giá chất lượng.

Luôn thử LLM: `AI_VEHICLE_RERANK_MODE=llm`; timeout mỗi lượt mặc định là `10` giây.
`rule_based` ép tắt LLM rerank. Admin provider `rule_based` luôn được tôn trọng.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_vehicle_search_speed.py tests/test_ai_rerank_fallback.py -k "not timing and not failed_stage" -q
```

## Phase 3 — Cache vector embedding

Mặc định cache trong mỗi Python process: 256 vector, TTL 600 giây, loại mục ít
được dùng nhất. Khóa phân biệt nguyên văn nội dung, provider, model, số chiều,
endpoint và hash credential. Không lưu câu hỏi/key nguyên văn trong cache key.
Lỗi embedding không được cache; caller nhận bản sao vector để tránh sửa cache.

Tìm cùng câu hai lần: `embedding_cache=miss` rồi `hit`. Cả hai lần vẫn truy vấn
database mới; không cache giá, lịch trống hay danh sách xe. Cache không dùng chung
giữa worker và mất khi restart; request đồng thời lúc cache trống có thể cùng gọi
provider. Tắt bằng `AI_EMBEDDING_CACHE_MAX_ENTRIES=0`.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_embedding_cache.py tests/test_vehicle_search_speed.py tests/test_ai_rerank_fallback.py tests/test_vehicle_embedding_service.py -q
```

## Smoke test dữ liệu thật

Backend cần đang chạy để cấp Admin runtime config. Script đọc source mới trực
tiếp, không mở thêm server hoặc thay config Admin. Script gọi provider và database;
`--baseline` thêm một lượt thử LLM rerank. Không đo planner hoặc sinh câu trả lời.

```powershell
.\.venv\Scripts\python.exe scripts/check_vehicle_search_speed.py --baseline
```

So sánh `baseline`, `adaptive_cold`, `adaptive_warm`, danh sách ID, timings và mode.
Không hứa một mức giảm thời gian cố định; DB/network/provider có dao động. Rerank
khác cách có thể đổi thứ tự xe nên cần đánh giá mức phù hợp bằng tay.

Mẫu đo thực tế ngày 20/11/2026, một lượt chạy với câu “Tìm xe ô tô”, giới hạn 5 xe:

| Chế độ | Tổng | Embedding | Database | Rerank |
| --- | ---: | ---: | ---: | ---: |
| LLM, không cache | 9.905 ms | 1.569 ms | 2.118 ms | 6.217 ms |
| Adaptive, cache miss | 4.262 ms | 806 ms | 3.452 ms | 3 ms |
| Adaptive, cache hit | 3.262 ms | <1 ms | 3.261 ms | <1 ms |

Mọi lượt đều báo `pgvector`, model `gemini-embedding-2`, cùng tập 5 ID
`13, 14, 17, 23, 24`; thứ tự LLM khác thứ tự rule-based. Đây là một mẫu search,
không phải benchmark toàn chatbot hoặc xác nhận chất lượng cho mọi câu hỏi.

Kiểm tra hồi quy rộng hơn hiện có một test không khớp sửa đổi local có từ trước:
`test_ai_task_fallback.py::test_other_errors_do_not_fallback[AI_REQUEST_REJECTED]`.
Test yêu cầu dừng ngay nhưng local `ai_task_executor.py` đã cho phép fallback khi
provider từ chối request. Không sửa cơ chế đó trong các phase này.

Để kiểm tra qua HTTP/chatbot, restart Python server hiện tại sau khi sửa code.
Không mở thêm backend vì có thể trùng cổng 5171.

## Phần còn ngoài phạm vi

Planner vẫn có thể timeout hoặc gặp provider 400 rồi thử key khác. Các phase trên
chỉ tối ưu tìm xe; cần chẩn đoán riêng mã lỗi provider để rút ngắn planner. Không
thay đổi các file assistant đang có sửa đổi local.
