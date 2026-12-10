# MoveVN AI Verification Service

Internal FastAPI service for OCR, image quality, and face matching.

## Deploy Azure App Service

Push vào `main` hoặc chạy thủ công workflow **Deploy Python to Azure** để build
Docker image, push lên GHCR và deploy vào App Service `movevnpython`.
Image có hai tag: `latest` và SHA commit; Azure chạy tag SHA của lần deploy.
Workflow kết thúc bằng việc đợi `GET /health` trả `status: ok`.

### Thiết lập một lần trước khi push workflow

1. Repo GitHub `thang1684NT/MoveVN-Python` > **Settings > Secrets and variables >
   Actions**: giữ ba secret OIDC mà Azure Deployment Center đã tạo:
   - `AZUREAPPSERVICE_CLIENTID_DBFC969E18994F449D8F18E28103C7B4`
   - `AZUREAPPSERVICE_TENANTID_9E653E64CED94425B1F00B9A3E584561`
   - `AZUREAPPSERVICE_SUBSCRIPTIONID_6E6CE86BFC25473C8DD9768326261A72`

   `GITHUB_TOKEN` có sẵn trong Actions để push GHCR. Workflow đăng nhập Azure
   bằng OIDC; federation cần cho phép repo này deploy từ nhánh `main`.
2. Chuẩn bị quyền **Azure pull image từ GHCR**. Package mới trên GHCR mặc định
   là private. Tạo GitHub PAT classic với scope `read:packages`, thuộc tài khoản
   có quyền đọc package. Lưu token trong cấu hình registry của Azure, không
   đưa token vào source hoặc workflow. Token này riêng với `GITHUB_TOKEN`
   chỉ tồn tại trong mỗi lần chạy Actions.
3. App hiện là **Code / Python 3.12**. Chuyển app hiện có sang **custom container
   (classic Docker)** để dùng cùng kiểu deploy với backend. Trong Azure Cloud
   Shell, chọn **Bash**, chạy:

   ```bash
   az webapp config container set \
     --resource-group movevn \
     --name movevnpython \
     --container-image-name ghcr.io/thang1684nt/movevn-python:latest \
     --container-registry-url https://ghcr.io
   ```

   Trong **Deployment Center > Settings**, kiểm tra registry `https://ghcr.io`,
   image `thang1684nt/movevn-python`, tag `latest`; điền GitHub username và PAT
   `read:packages` vào thông tin xác thực registry. Giữ workflow trong repo khi
   thay cấu hình container, tránh tạo thêm workflow deploy Code. Nếu chưa có
   image lần đầu, app chỉ khởi động được sau khi workflow push image lên GHCR.
4. Trong **Settings > Environment variables > App settings**, đặt các biến
   dưới đây rồi Apply. Giữ **Always On = On** và để trống Startup Command để
   container dùng `CMD` trong Dockerfile.

   | Biến | Giá trị |
   | --- | --- |
   | `WEBSITES_PORT` | `8000` |
   | `WEBSITES_CONTAINER_START_TIME_LIMIT` | `1800` |
   | `INTERNAL_API_KEY` | Cùng giá trị `AI_VERIFICATION_API_KEY` của backend |
   | `AI_RUNTIME_CONFIG_BASE_URL` | URL HTTPS backend .NET, không thêm `/api` |
   | `AI_RUNTIME_CONFIG_API_KEY` | Khóa gọi runtime-config backend; thường cùng khóa nội bộ |
   | `AI_SEARCH_DB_CONNECTION` | Chuỗi PostgreSQL cho AI search đang dùng trên Render |

   Chuyển các biến OCR/provider/embedding đang dùng trên Render sang app này.
   Xóa `SCM_DO_BUILD_DURING_DEPLOYMENT` và `ENABLE_ORYX_BUILD` nếu có vì dependency
   đã được cài trong image. `WEBSITES_PORT` áp dụng cho classic Docker; sidecar
   dùng target port `8000` và cần luồng deploy tương ứng.

### Phát hành và kết nối backend

1. Commit và push vào `main`. GitHub > **Actions > Deploy Python to Azure** sẽ
   build/push `ghcr.io/thang1684nt/movevn-python` và deploy tag SHA. Workflow giữ
   tên file `main_movevnpython.yml` để thay workflow Code do Portal tạo.
2. Kiểm tra bước health và mở `https://<default-domain-của-app>/health`. Lấy
   **Default domain** từ Azure Overview, vì hostname có thể có hậu tố ngẫu nhiên.
3. Trên app backend .NET, cập nhật các URL gọi Python sang URL HTTPS mới:
   `AI_VERIFICATION_BASE_URL`, `AI_SEARCH_BASE_URL`, `PYTHON_API_BASE_URL`, và
   `Assistant__BaseUrl` nếu đang được cấu hình. Đặt `AI_VERIFICATION_API_KEY`
   và `AI_SEARCH_API_KEY` bằng `INTERNAL_API_KEY` của Python; kiểm tra thêm
   `Assistant__ApiKey` nếu backend có khóa assistant riêng.
4. Thử OCR, AI search và chatbot qua backend. `/health` xác nhận Python phản
   hồi HTTP; kiểm tra chức năng mới xác nhận DB, model OCR và provider AI.
5. Các lần sau chỉ cần push/merge `main`. Khi cần rollback, chọn tag SHA của
   bản đã chạy ổn trong Deployment Center.

Tham khảo: [Azure container GitHub Actions](https://learn.microsoft.com/en-us/azure/app-service/deploy-container-github-action)
và [cấu hình custom container](https://learn.microsoft.com/en-us/azure/app-service/configure-custom-container).

## APIs

```text
GET  /health
POST /image/quality-check
POST /verify/national-id
POST /verify/national-id-file
POST /verify/driver-license
POST /verify/vehicle-registration
POST /verify/driver-license-yolo-vietocr
POST /verify/vehicle-registration-yolo-vietocr
POST /face/enroll
POST /face/match-document
```

All non-health endpoints require:

```text
X-API-Key: dev-ai-verification-key
```

Example vehicle registration request (multipart form):

```powershell
curl.exe -X POST http://127.0.0.1:8001/verify/vehicle-registration `
  -H "X-API-Key: dev-ai-verification-key" `
  -F "file=@C:/Users/LEGION/Pictures/WinnerX.png" `
  -F "expectedVehicleType=Motorbike" `
  -F "expectedLicensePlate=59X1-12345" `
  -F "expectedBrand=Honda" `
  -F "expectedModel=Air Blade 125"
```

`expectedLicensePlate`, `expectedBrand`, and `expectedModel` are optional. Model matching is base-name tolerant, so an OCR result like
`Air Blade` can match catalog model names such as `Air Blade 125`, `Air Blade 150`, or `Air Blade 160`.

Example national ID front request:

```json
{
  "fullname": "Nguyen Nam Thang",
  "frontImageUrl": "sample_images/cccd/cccd.png"
}
```

Optional YOLOv5 + VietOCR endpoints use the same request and response schemas as the main verification endpoints:

```text
POST /verify/driver-license-yolo-vietocr
POST /verify/vehicle-registration-yolo-vietocr
```

Enable them only after placing trained YOLOv5 field-detection weights on the service machine:

```env
YOLO_VIETOCR_ENABLED=true
YOLO_VIETOCR_YOLOV5_REPO=ultralytics/yolov5
YOLO_VIETOCR_DRIVER_LICENSE_WEIGHTS=models/gplx_yolov5.pt
YOLO_VIETOCR_VEHICLE_REGISTRATION_WEIGHTS=models/cavet_yolov5.pt
YOLO_VIETOCR_CONFIDENCE_THRESHOLD=0.35
```

Suggested YOLO labels:

```text
Driver license: full_name, license_number, date_of_birth, license_class, issue_date, expiry_date
Vehicle registration: license_plate, owner_name, brand, model, engine_number, chassis_number, vehicle_type
```

## Run

```powershell
cd MoveVN-Python
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Keep this service running while using the backend CCCD upload flow. The backend
defaults to `http://127.0.0.1:8001` (`AI_VERIFICATION_BASE_URL`); set
`INTERNAL_API_KEY` in this service's `.env` to the same value as the backend's
`AI_VERIFICATION_API_KEY`. Confirm startup at `http://127.0.0.1:8001/health`.

## Test Images

Put local images into:

```text
sample_images/
  driver_license/
  vehicle_registration/
  face/
```

For vehicle registration, upload the image as `file`. The other URL-based endpoints still accept a local
file path in their image URL fields. The backend downloads stored vehicle document URLs and forwards the
image as multipart data to the vehicle registration endpoint.

## OCR Scope

- Driver license OCR with PaddleOCR PP-OCRv6.
- Optional driver license field OCR with YOLOv5 + VietOCR.
- National ID front OCR for basic CCCD fields.
- Driver license classification: `Motorbike` vs `Car`.
- License class verification.
- Vehicle registration OCR for motorbike/car registration only.
- Optional vehicle registration field OCR with YOLOv5 + VietOCR.
- No OCR for inspection or insurance documents in this phase.

## Face Scope

The API contract is ready for:

- Selfie vs CCCD face enrollment.
- Enrolled selfie vs document face matching.

The current implementation has an OpenCV fallback so endpoints are runnable early. Replace the fallback in
`app/services/face_service.py` with InsightFace SCRFD + ArcFace for production accuracy.

## Kết nối Cerebras với chatbot và AI Search

1. Tạo API key trong Cerebras Cloud cho project bạn dùng. Hướng dẫn chính thức:
   [Cerebras API keys](https://inference-docs.cerebras.ai/console/api-keys).
2. Trong **Admin → Hệ thống AI → Nhà cung cấp**, chọn **Thêm Cerebras** rồi lưu.
   Preset điền `code=cerebras`, `name=Cerebras`, `baseUrl=https://api.cerebras.ai/v1`.
3. Vào **Model**, chọn **Thêm Qwen 3.8 27B** và/hoặc **Thêm GPT OSS 120B**, rồi lưu.
   Mã model tương ứng là `qwen-3.8-27b` và `gpt-oss-120b`. Cả hai preset dùng loại
   `chat`, bật JSON, Tools và Streaming. Mã model Cerebras không có tiền tố `openai/`.
4. Vào **API key**, tạo key thuộc provider Cerebras, nhập API key vừa tạo, bật key,
   đặt priority `1`. Model và key Cerebras được lấy từ cấu hình Admin.
5. Trong **Định tuyến**, thêm/sửa config cho `vehicle_chatbot`, `query_parser` và
   `vehicle_reranker`: chọn Cerebras, chọn model, key hoặc Auto theo priority, bật
   config. Có thể bắt đầu với temperature `0.1`, top-p `1`, max tokens `1500`,
   `response_format=json_object`, timeout `30` giây.
6. Với chatbot, **Dùng cùng model hoàn tất** dùng một model cho cả hai vai trò.
   Bạn cũng có thể chọn Qwen làm model lập bước và OSS 120B làm model hoàn tất;
   cả hai model phải thuộc cùng provider Cerebras.
7. Muốn dự phòng giữa hai model, tạo config thứ hai cho cùng tác vụ với priority
   `2`. Hệ thống thử các key của config đầu trước khi chuyển config tiếp theo.
8. Khởi động lại backend/Python sau khi cập nhật code, tải lại frontend, rồi lưu
   và bấm **Test**. **Test fallback** dùng được khi có config dự phòng đang bật.
   Log thành công phải có `provider=cerebras`, `task_config_id` và `api_key_id`.

Qwen 3.8 dùng `reasoning_effort=none` để ưu tiên phản hồi nhanh. GPT OSS 120B dùng
`reasoning_effort=low` vì Cerebras không hỗ trợ `none` cho model này. Các request
JSON/tool calling dùng `stream=false`. Rerank có timeout tối đa 10 giây mỗi lượt,
trong ngân sách tổng của request; timeout ngắn hơn trong Admin vẫn được tôn trọng.

Giữ nguyên cấu hình **embedding** đang dùng để khớp vector đã lưu; hai model trên
được dùng cho chatbot, phân tích truy vấn và rerank. `AI_RUNTIME_CONFIG_BASE_URL`
phải trỏ đến backend mà Python truy cập được để lấy cấu hình Admin.

Tài liệu API: [OpenAI compatibility](https://inference-docs.cerebras.ai/resources/openai),
[reasoning](https://inference-docs.cerebras.ai/capabilities/reasoning).

## Giảm lượt gọi và token chatbot

Câu hỏi về quy trình thuê xe, đăng ký chủ xe và đăng xe được nhận diện thành ba
nhóm hướng dẫn riêng. Các cách hỏi tương đương dùng cùng truy vấn CMS; tài liệu
đúng chủ đề được ưu tiên theo tiêu đề. Nội dung CMS dạng JSON/richtext/accordion
được đọc thành văn bản cho model, còn snapshot gốc vẫn giữ để kiểm tra trích dẫn.
Số thứ tự bước không bị coi là phí/thời hạn; câu điều kiện mô tả quy trình không
bị coi là xác nhận đã thực hiện giao dịch. Câu hướng dẫn không bị thay bằng lời
nhắc tìm xe và không bị ép trả lời câu hỏi ngày/ngân sách của lượt tìm xe trước.
Backend dùng phiên bản cache mới để không phục vụ lại câu trả lời sai từ bản cũ.

- Câu chính sách rõ ràng, không kèm tìm xe/đơn thuê và không có câu hỏi đang chờ
  xử lý, được lập kế hoạch bằng luật tại `/assistant/plan`; không gọi model cho bước này.
  Câu nhiều ý, yêu cầu dữ liệu đang thay đổi hoặc tham chiếu chưa rõ vẫn dùng planner.
- Python sinh và xác minh câu trả lời chính sách. Header nội bộ
  `X-Assistant-Verified-Digest` gắn kết quả với đúng nội dung, phiên bản, đoạn trích,
  hash và phạm vi/hiệu lực của nguồn. Backend kiểm tra lại nguồn CMS, chỉ dùng lại
  khi dấu xác nhận khớp. Thiếu header hoặc nội dung/nguồn thay đổi thì vẫn xác minh.
  Nội dung sau ghép câu hỏi hoặc đổi ngôn ngữ cũng phải được kiểm tra lại nếu khác.
- Model nhận nguồn sát chủ đề, bỏ bản trùng và metadata vận chuyển. Giữ nguyên
  toàn bộ đoạn trích, điều kiện, ngoại lệ và phạm vi áp dụng. Các chunk cùng chính
  sách được giữ/bỏ theo nhóm; quá lớn để giữ đủ bằng chứng thì trả lỗi kích thước.
- Mỗi HTTP call tới model có log `ai_model_call`: `turn_id`, `stage`, `reason`,
  provider/model, attempt, thời gian, input/output/total/cached/reasoning token.
  Các lý do gồm initial, fallback, schema_repair, source_repair, citation_repair,
  input_size_repair, evidence_repair, verification_repair và answer_changed.
  Không ghi câu hỏi, đoạn trích, API key hay nội dung trả lời vào log.
  Token thiếu được đánh dấu chưa đo đủ; không coi là model miễn phí/không dùng token.

Triển khai cả backend và Python để bỏ lượt verify trùng; bản cũ thiếu header vẫn
được xác minh theo luồng cũ. Test tiếp tục nằm trong Git, `tests/` được loại khỏi
Docker image bằng `.dockerignore`.

So sánh Qwen/OSS bằng cùng bộ câu hỏi VI/EN có sẵn, không thay cấu hình Admin:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_assistant_bilingual.py --live-output --compare-cerebras --case cancellation_policy --case browse_model --limit 4 --report ..\.test-artifacts\cerebras-comparison.json
```

Lệnh trên gọi API thật bằng cấu hình Cerebras trong Admin và có phát sinh token.
Report lưu chất lượng theo các kiểm tra có sẵn, thời gian, số lượt và token từng
bước, kể cả repair/fallback. Chạy không có `--live-output` chỉ kiểm tra fixture
offline, không đo chất lượng hoặc token model. Chưa tự đổi model cho từng vai trò;
cần xem kết quả thực tế và đơn giá tài khoản trước khi quyết định.
# Chatbot scope and bounded verification

The assistant can give general vehicle/rental advice (including initial breakdown
guidance) without a CMS article. Platform commitments, policy, contacts and live
business facts still require authoritative CMS/tool evidence. Both legacy and native
prompts share this scope; cars and motorbikes are supported by catalog search.

Standalone policy questions use the latest question instead of an unrelated pending
search. `GENERAL_ADVICE` skips policy retrieval. Policy completion shares one rewrite
allowance across citations, JSON and evidence problems; the final verifier receives
the latest question and applicable tool facts. The trusted receipt binds question,
final content and source snapshots. Safe server-generated fallbacks are marked by an
internal header to avoid verifying the same refusal again.

Internal `X-Assistant-Calls-Remaining` caps physical chat POSTs, including fallback and
repairs. Responses, including errors, expose `X-Assistant-Model-Calls` alongside usage.
AI Search shares these limits only when called as part of an assistant turn; normal
standalone search is unchanged. Embedding tokens are outside the chat-token proxy.
Logs include provider `finish_reason`; verification now allows up to 1,200 completion
tokens (subject to Admin's smaller configured limit) so reasoning does not exhaust
a 300-token budget before producing verdict JSON.

`scripts/compare_assistant_conversations.py` compares a baseline checkout and current
Python on identical authorized conversation/CMS snapshots and one Admin Cerebras
profile. Credentials pass through worker stdin and are excluded from reports. It
does not execute business tools or measure browser/backend/embedding latency. Review
full answers against sources; passing mocked checks or keyword checks is not a
production answer-quality score.
