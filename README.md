# Dịch vụ AI luyện tập

Model thích nghi + Target Correctness (mục tiêu 0.70). Spring Boot gọi dịch vụ nội bộ;
Unity/Learner tiếp tục xác thực qua JWT Bearer của backend.

## Cấu hình được chọn simpleKT và TC 70%

`scripts/start-ai.ps1 -Experimental` nạp gói Dequeue mở rộng cùng các gói Bubble
và Stack/Queue qua `registry.queue-local.json` khi cả ba manifest có ở vị trí
mặc định. Registry này nạp thêm model 31 bài nếu có manifest cục bộ.
Nếu chưa có gói Dequeue mở rộng, `registry.local.json` định tuyến hai gói cũ.
Các model có kiến trúc
`simplekt`, chạy ONNX Runtime; policy chọn bài có xác suất trả lời đúng gần
`0.70` nhất. Bản logistic Bubble bên dưới là thí nghiệm đối chứng, không phải
model mặc định cho cấu hình này.

Gói Dequeue mở rộng nằm tại `.runtime/queue-dequeue-v3/onnx/manifest.json`.
Nó dự đoán xác suất làm đúng thao tác đầu tiên của đề 4, 5 và 6 thẻ. Bản
thử nghiệm dùng các lượt Queue đã chấm cùng dữ liệu mô phỏng cho các độ dài
mới. Manifest ghi riêng nguồn dữ liệu và trạng thái đánh giá.

Model 31 bài nằm tại `.runtime/map-exercises-v1/serving/manifest.json`. Dùng
`research/prepare_map_exercise_pilot.py` với danh mục
`../AlgoVenture_Backend/src/main/resources/map-next-play.json` và bản xuất lượt
chơi đã được máy chủ chấm. Chuẩn bị dataset bằng `prepare_game_dataset.py`
với `--simulated-map-exercise`, rồi dùng luồng train và xuất ONNX
`--experimental`. Nhãn cho bàn mới có phản hồi mô phỏng. Manifest ghi nguồn
dữ liệu để phân biệt kết quả kiểm thử kỹ thuật và đánh giá xác suất trên người học.

```powershell
# Từ thư mục AlgoVenture_AI, chạy ngầm và ghi log/PID vào .runtime.
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-ai.ps1 -Experimental -Background
Invoke-RestMethod http://127.0.0.1:8000/health
```

`-Background` chờ AI nạp được model đã cấu hình rồi báo sẵn sàng. PID và đường dẫn log nằm trong `.runtime/active-ai-service.json`. Gọi lại cùng cấu hình sẽ giữ nguyên tiến trình AI đang khỏe.

Backend cần các giá trị sau trong `.env`, rồi khởi động lại sau khi build:

```properties
AI_SERVICE_URL=http://127.0.0.1:8000
AI_EXPECTED_MODEL_ARCHITECTURE=simplekt
AI_BUBBLE_FEATURE_MODEL_ENABLED=false
AI_BUBBLE_HISTORY_SCOPE=minigame
```

Health phải có `models[].architecture: simplekt`, `inferenceReady: true`,
`policyVersion: target-correctness-v1:0.70` và `targetCorrectness: 0.70`.
Backend kiểm tra kiến trúc và policy trước khi nhận đề xuất. Request dùng
`historyScope: minigame`: các câu trả lời đầu tiên được server chấm trong
minigame Bubble, theo đúng phạm vi dữ liệu huấn luyện. Request gửi snapshot
`before` và hash bàn chơi cho cả lịch sử lẫn bài ứng viên; AI kiểm tra hash rồi
chuyển thành loại câu hỏi `bubble-task-type-v1` đã huấn luyện. Mảng ngẫu nhiên
mới có cùng cấu trúc được dùng mà không gán nhầm mã câu hỏi hoặc tạo embedding giả.

Artifact mới đã huấn luyện simpleKT trên 19 learner (557 quan sát), chọn checkpoint
bằng validation của 4 learner qua ba seed cố định; kiểm tra hồi cứu trên 3 learner
và kiểm tra riêng learner mới. Bộ public-dataset research được giữ nguyên.
`deploymentPurpose: experimental_game_training`, `qualityValidated: false`:
mẫu game còn nhỏ và kết quả learner mới chưa tốt hơn baseline, nên chưa công bố
chất lượng thích nghi được xác nhận. Xem kết quả và lệnh tái tạo trong
[research/GAME_SIMPLEKT_V2.md](research/GAME_SIMPLEKT_V2.md); trọng số không được commit.

Trong Unity, mở **Thông báo → Bài luyện bổ trợ · AI**. Có thể xem dữ liệu luyện tập,
yêu cầu đề xuất và mở bài được chọn; lượt chơi giữ `exerciseId`/`recommendationId`.
Người mới cần chơi minigame Bubble trước; nút vào minigame và các bài tự luyện có
sẵn trong màn hình này. Bài tự luyện vẫn được ghi nhận nhưng không thay cho lịch
sử minigame của model. Thống kê đúng/sai quan sát và xác suất dự đoán được hiển thị
riêng, không gọi chúng là phần trăm thành thạo đã được chứng minh.

Phạm vi hiện tại là xác suất đúng ở cơ hội đổi chỗ đầu tiên của bài Bubble.
Không diễn giải thành xác suất qua cả màn, mức thành thạo toàn môn, hoặc độ
chính xác 70% của model. Ba bài thư viện thông thường có 5/7/8 giá trị khác
nhau, đúng miền dữ liệu. Bài cũ được giữ để đọc lịch sử/lượt chơi đã lưu,
nhưng không đưa vào ngân hàng đề xuất mới. Model dự đoán qua cả màn cho 13
bài có lựa chọn Thường/Khó được mô tả ở mục tiếp theo về artifact.

Với đề chơi lại tự động, Backend có thể ưu tiên ôn nửa trái hoặc nửa phải
của lượt quét. Backend xem 24 phản hồi đầu tiên gần nhất thuộc miền model,
đã được chấm và có cờ xác minh trong minigame Bubble tăng dần. Một nửa cần
ít nhất hai lỗi và tỷ lệ lỗi ít nhất một phần ba để được xét. Khi cả hai
nửa đạt điều kiện, Backend ưu tiên tỷ lệ lỗi cao hơn. Nếu hòa, vẫn chọn đề
theo cách thông thường.

Backend lọc đề theo nửa cần ôn và giới hạn độ khó của lượt chơi. Dịch vụ AI
chỉ chấm các loại bàn có trong vocabulary, rồi chọn xác suất gần 0,70 nhất.
Nếu nhóm cần ôn không có đề được model hỗ trợ, Backend dùng lại bộ ba đề
thông thường. Unity chỉ hiện lý do ôn nửa trái hoặc nửa phải khi đề được
chọn từ nhóm tương ứng.

## Trạng thái triển khai

- API hỗ trợ định tuyến nhiều artifact bằng registry, theo `lessonId`,
  `encodingVersion` và `predictionTarget`. Không tự dùng model Bubble cho game khác.
- Contract non-Bubble là `game-state-v1` / `next_action`; history cần nhãn
  first-response đã được backend chấm. Contract Bubble cũ vẫn hoạt động.
- `/health.models` công khai contract, lesson coverage, vocab size và trạng thái
  từng model. Coverage cấu hình không đồng nghĩa model đã đạt chất lượng.

- Có API FastAPI, loader ONNX, kiểm tra manifest/hash/vocab và policy chọn bài.
- Có ngân hàng ba bài Bubble, API lưu đề xuất, giao diện Game và log bài bổ trợ.
- Instructor xem evidence thuộc lớp, tách minigame và bài bổ trợ.
- **Chưa có artifact simpleKT đã đánh giá chất lượng cho kỹ năng Bubble.** Không tự gắn
  các số KC của CSEDM/ASSIST vào `bubble.next_swap.v1`. Dịch vụ trả
  `model_not_ready` và không tạo xác suất hoặc bài đề xuất giả.
- Có **chế độ thử nghiệm** chạy checkpoint Bubble qua ONNX, đã đánh giá hồi cứu
  và learner mới nhưng chưa đủ bằng chứng chất lượng; Game hiển thị nhãn AI thử nghiệm.
- Các bài hiện tại là biến thể minigame Bubble dùng cùng engine/recorder. Chưa có
  dạng bài bổ trợ viết code, câu hỏi độ phức tạp hoặc sinh nội dung tự do.

## Chạy Windows

Đặt `AlgoVenture_AI` cùng cấp với `AlgoVenture_Backend` và `AlgoVenture_Unity` khi làm việc local. Từ thư mục gốc của `AlgoVenture_AI`, chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-ai.ps1
```

Để Backend gọi AI, mở terminal ở thư mục gốc `AlgoVenture_Backend` và đặt biến trước khi khởi động theo [README Backend](../AlgoVenture_Backend/README.md). Cũng có thể đặt `AI_SERVICE_URL` trong file `.env` của Backend.

```powershell
$env:AI_SERVICE_URL='http://127.0.0.1:8000'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
```

Nếu chạy Backend bằng nút Run trong IDE, đặt cùng biến `AI_SERVICE_URL` trong cấu hình Run của IDE.

Backend vẫn chạy được nếu bỏ biến này hoặc service tắt. Không xuất cổng AI ra
Internet; endpoint này dành cho backend tin cậy và không xử lý tài khoản/token.
Swagger nội bộ của AI ở `/docs`, health ở `/health`.

## Nạp artifact

### Chọn Thường hoặc Khó sau khi qua Dễ

`POST /v1/completion/recommendation` dùng model logistic 27 đặc trưng để tính xác suất qua cả màn cho từng mức. Model chọn mức gần mục tiêu 70% nhất. Khi hai mức cách mục tiêu bằng nhau, model chọn Thường.

Khi chạy `scripts/start-ai.ps1 -Experimental -Background`, script tìm artifact ngày 30/11/2026 tại `.runtime/game-completion-20261130-214532/action-history/model.json`. Có thể chỉ định đường dẫn bằng `-CompletionModel` hoặc `AI_GAME_COMPLETION_MODEL`. Kiểm tra `/health` để xem `completionModelStatus`, `completionModelVersion`, SHA-256 và 13 mã bài được hỗ trợ. Artifact ngày 30/11 mang phiên bản `attempt-pass-64159accdc52`.

Backend gửi toàn bộ các lượt có kết quả qua/hết giờ đã xác minh thuộc 13 bài, theo thứ tự máy chủ biết kết quả tại thời điểm xác nhận qua Dễ. Lượt cuối là lượt Dễ vừa qua ở bài đang chọn. `elapsedFraction` là tỷ số thời gian chơi trên giới hạn của đề, tối đa 1. Gửi `null` khi thiếu thời gian. Các bộ đếm phản hồi đầu chỉ tính các thao tác đã chấm trên đề máy chủ.

```json
{"schemaVersion":1,"lessonId":"bubble","history":[{"lessonId":"bubble","difficulty":"easy","verifiedPassed":true,"verifiedMistakes":2,"verifiedFirstCorrect":6,"verifiedFirstIncorrect":2,"elapsedFraction":0.5}]}
```

Với ví dụ này, bản ngày 30/11 trả `status=ready`, `predictionTarget=attempt_pass`, `mediumProbability≈0.99432335`, `hardProbability≈0.99573048` và `recommendedDifficulty=medium`. Hai xác suất được tính cho cùng lịch sử. Trên tập kiểm thử của model, 825/827 lượt qua màn, chỉ 2 lượt hết giờ. Việc kiểm chứng dự đoán quanh 70% còn hạn chế.

### Dự đoán vượt qua màn Bubble Sort

`POST /v1/bubble/pass-probabilities` nhận lịch sử tối đa 20 lượt minigame đã
kết thúc và trả xác suất qua màn Thường và Khó. Backend chọn xác suất gần 0,70
nhất. Khi chưa có model, endpoint trả `model_not_ready` và Game gợi ý theo
kết quả lượt chơi, ví dụ qua Dễ thì thử Thường, hết giờ ở Dễ thì xem demo
và chơi lại Dễ.

Đặt `AI_BUBBLE_COMPLETION_MODEL` trỏ tới artifact riêng với
`predictionTarget: bubble_level_completion`, `schemaVersion: 1`, `modelVersion`,
`featureNames` theo `bubble_completion.py`, `coefficients`, `intercept` và
bằng chứng đánh giá chia theo người học. Cần cả kết quả hoàn thành lẫn hết giờ
ở Thường và Khó trong tập đánh giá. Model chỉ nạp khi bật thử nghiệm.
Artifact dự đoán bước đổi chỗ có mục tiêu khác và không dùng cho endpoint này.

### Thí nghiệm đối chứng logistic Bubble từ log minigame (2026-11-17)

Model thử nghiệm mới là **logistic regression C=1**, dùng 29 đặc trưng bàn chơi
và 6 đặc trưng từ các câu trả lời trước đó. Model được chọn bằng validation BCE;
không phải checkpoint simpleKT cũ. Xem số liệu và giới hạn đánh giá trong
[báo cáo nghiên cứu](research/bubble-minigame-feature-results.json).

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-ai.ps1 -Manifest .\.runtime\ai-research\bubble-serving-20261117\manifest.json -Experimental
```

Chỉ khi chủ động chạy đối chứng logistic, đặt ba dòng sau trong `.env` Backend
rồi khởi động lại Backend đã build. Khi quay lại simpleKT, dùng cấu hình ở đầu tài liệu.

```properties
AI_SERVICE_URL=http://127.0.0.1:8000
AI_EXPECTED_MODEL_ARCHITECTURE=bubble-logistic-features-v1
AI_BUBBLE_FEATURE_MODEL_ENABLED=true
```

Backend chỉ lấy các first response của **minigame Bubble**, lọc trước giới hạn
2.000 quan sát và giữ thứ tự thời gian. Request gửi `historyScope: "minigame"`
và `candidates[].before` chứa `items: [{value: ...}]`, `pair`, `end`, `pass`.
AI kiểm tra hash bàn chơi và tính đặc trưng dùng cùng mã nguồn với lúc train.
Board mới không cần xuất hiện trong vocabulary. Không gửi nhãn của candidate.

Health phải báo `experimental_ready`, `inferenceReady: true`,
`qualityValidated: false`. Model và bằng chứng kiểm tra kỹ thuật được ràng buộc
bằng SHA256; không bật `AI_ALLOW_TEST_ARTIFACTS`. Các trọng số chỉ nằm trong
`.runtime`, không commit. Đóng gói lại bằng `research/package_bubble_linear.py`
sau khi thay mã serving; không tự sửa hash để bỏ qua kiểm tra.

Trong Game: **Bài luyện bổ trợ → Bubble Sort → Xem đề xuất cho tôi**.
Model ước lượng khả năng đúng ở cơ hội đổi chỗ đầu tiên, rồi chọn bài có xác suất
gần 0,70 nhất; không dự đoán độ đúng của toàn bài. Chất lượng chọn bài bổ trợ
chưa được xác nhận bằng dữ liệu bổ trợ, nên giao diện giữ nhãn **AI thử nghiệm**.
Log mới thay đổi đầu vào, không tự train lại model.

### Registry nhiều model

`AI_MODEL_REGISTRY` trỏ tới file có cấu trúc như `model-registry.example.json`.
Mỗi entry gồm `id`, `manifestPath` (tương đối với registry hoặc tuyệt đối) và
`lessonIds`. Manifest generic cần khai báo `lessonIds`; registry chỉ được thu hẹp
coverage đã khai báo. Hai model không được tranh cùng contract/lesson.
`AI_MODEL_MANIFEST` vẫn dùng được cho một model, với Bubble là mặc định cũ;
khi có registry thì registry được ưu tiên.

Từ thư mục gốc `AlgoVenture_AI`:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-ai.ps1 -Registry .\model-registry.example.json -Experimental
```

Request thêm `lessonId` tùy chọn. Contract/lesson chưa có model trả
`model_not_ready` và lý do `unsupported_model_contract`/`unsupported_lesson`,
không tạo xác suất giả. Artifact đã cấu hình nhưng chưa nạp được cũng không
fallback sang kỹ năng khác. Log mới chỉ thay history đầu vào, không tự training.

### Kiểm thử đường truyền 34 lesson bằng ONNX

`tests/create_transport_artifact.py` tạo model ONNX **hằng số chỉ dành cho test**,
architecture `synthetic-simplekt-contract`; đây không phải simpleKT đã huấn luyện.
Fixture kiểm tra shape, vocab, routing và HTTP, không đánh giá người học.
Chạy generator bằng môi trường research có `onnx`/`onnxruntime`, output phải là
thư mục mới. Có thể truyền `--catalog` và `--observations` của môi trường test để
kiểm tra đúng question IDs backend tạo.

Artifact này chỉ nạp khi bật cả `AI_ALLOW_EXPERIMENTAL=true` và
`AI_ALLOW_TEST_ARTIFACTS=true` (script: `-Experimental -TestArtifacts`). Health và
response luôn có `testOnly=true`, reason `synthetic_transport_test`. Không bật cờ
test trong dịch vụ phục vụ người học. Không có model đa game đã kiểm chứng được
tạo ra từ fixture này.

Backend cũng từ chối response test nếu không bật riêng
`app.ai.allow-test-artifacts=true`. Để kiểm tra cả contract Bubble cũ qua TCP,
tạo artifact thứ hai với `--encoding-version bubble-board-v1
--prediction-target first_swap_opportunity` và catalog/history Bubble thật của
DB test; ghép hai entry với ID khác nhau vào registry test.

Đặt `AI_TEST_ALLGAME_REGISTRY` khi chạy unittest để chạy 34 trường hợp HTTP/ONNX
trong FastAPI TestClient; `AI_TEST_MANIFEST` chạy kiểm thử artifact Bubble thật.

### Chế độ dev thử nghiệm qua Backend

Chạy hai terminal từ thư mục gốc của từng repo:

```powershell
# Terminal 1: AlgoVenture_AI (http://127.0.0.1:8000)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-ai.ps1 -Experimental
# Terminal 2: AlgoVenture_Backend (http://127.0.0.1:8081)
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1 -SkipBuild -ExperimentalAi
```

Sau khi sửa Java, chạy `.\mvnw.cmd package` bằng JDK 21 trong repo [AlgoVenture_Backend](../AlgoVenture_Backend/README.md) để build lại JAR, với PostgreSQL test riêng theo hướng dẫn của Backend.
Trên Windows, dừng backend cũ trước bước package để tránh jar bị khóa.
Unity kết nối Backend ở `http://127.0.0.1:8081`; mở Thông báo rồi chọn Bài luyện
bổ trợ · AI. Tài khoản chưa có history phù hợp được hướng dẫn chơi minigame Bubble.

Artifact dev nằm tại `.runtime/ai-research/game-simplekt-v2-serving/manifest.json`, không
commit trọng số. Nếu clone mới/chưa có artifact, xem lệnh export và yêu cầu
checkpoint ở [research/GAME_SIMPLEKT_V2.md](research/GAME_SIMPLEKT_V2.md).
Health AI trả `experimental_ready`.

Manifest dev dùng `deploymentMode: experimental`, `validation.status: deferred`,
kèm báo cáo kiểm tra kỹ thuật và hash. Loader chỉ nhận khi
`AI_ALLOW_EXPERIMENTAL=true` (script đặt khi có `-Experimental`). Không gán
`validation.status=passed` cho checkpoint này. Bỏ opt-in thì artifact bị từ chối.

Dev chỉ dùng những board đã có trong vocab để dựng lịch sử rút gọn; số log bỏ qua
được gửi qua backend và hiển thị cạnh bài đề xuất (`historyUsed`, `historySkipped`).
Không có history phù hợp trả `no_known_history`; candidate chưa biết vẫn bị từ chối.
Chế độ đã đánh giá giữ nguyên hành vi từ chối history ngoài vocab.
Checkpoint hiện cố định: log mới đổi đầu vào đề xuất, không tự huấn luyện lại trọng số.

### Artifact đã đánh giá

Đặt `AI_MODEL_MANIFEST` thành đường dẫn tuyệt đối tới manifest trước khi chạy AI.
Ví dụ cấu trúc ở `manifest.example.json`, với trạng thái validation chưa đạt để
tránh vô tình bật model. Model ONNX phải nằm cùng thư mục manifest. Không có
trọng số mẫu được phân phối cùng code.

Contract artifact:

- `architecture: simplekt`, `encodingVersion: bubble-board-v1`.
- `predictionTarget: first_swap_opportunity`: xác suất trả lời đúng lần đầu cho
  cơ hội đổi chỗ đầu tiên của bài ứng viên; không là xác suất đúng toàn bài.
- Vocab câu hỏi ánh xạ board key sang index; vocab KC có `bubble.next_swap.v1`.
- `sequenceLength`: chiều dài gồm lịch sử và candidate, từ 2 đến 512.
- ONNX nhận sáu tensor int64 `[batch, history_length]`: `qseqs`, `cseqs`,
  `rseqs`, `shft_qseqs`, `shft_cseqs`, `shft_rseqs`. Dùng chiều batch/time động.
- Đầu ra đã sigmoid có shape `[batch, history_length + 1]`. Chọn cột cuối.
- Candidate response placeholder là 0; validation phải kiểm tra thay placeholder
  không ảnh hưởng xác suất candidate (causal masking).
- Manifest có phiên bản, SHA256 model và tham chiếu bằng chứng validation.
  Trường `passed` là xác nhận của người đóng gói artifact, không thay thế audit.

Board key do backend tạo: SHA256 UTF-8 của chuỗi
`values_comma_separated|pair|end|pass`, tiền tố `bubble-board-v1:`.
Values là thứ tự mảng tại cơ hội thao tác, không dùng vị trí ID của phần tử.
Mỗi lần sai rồi sửa cùng cơ hội chỉ lấy response đầu tiên. Lịch sử qua nhiều
lượt được sắp theo thời điểm server nhận lượt, tie-break attempt ID, rồi sequence;
không coi đây là thời gian thực của các thiết bị offline.

Vocab ngoài phạm vi trả `unmapped_game_items`; không âm thầm đổi OOV thành KC
khác hoặc dùng checkpoint CSEDM để tuyên bố dự đoán cho Game. Chọn/huấn luyện
artifact cho miền Game là bước tiếp theo, không thay đổi lựa chọn kiến trúc/policy.

## API qua Spring Boot

- `GET /api/game/me/practice/exercises?assignmentId=...&lessonId=...`: bài/trạng thái
  đang mở, tùy ngữ cảnh; bỏ `lessonId` vẫn chọn Bubble.
- `POST /api/game/me/practice/recommendations`: `{clientRequestId, assignmentId?, lessonId?}`.
  Server đọc lịch sử thật; client không gửi prediction/response đáng tin cậy.
- Bubble có `candidateKind: playable_exercise`. Các game khác dùng
  `candidateKind: review_state`: `questionId` và snapshot/prefix đúng trạng thái
  backend từng chấm, có `stage`, `inputSnapshot`, `acceptedActions`,
  `inputVerified`, `inputProvenance`. Đây là đánh giá thao tác tiếp theo ở một
  trạng thái, chưa phải bộ sinh bài chơi lại; UI không mở minigame Bubble cho nó.
- Lịch sử generic chỉ lấy first response có `serverVerified: true`, đúng lesson,
  encoding, target và KC. `inputVerified: false` vẫn có thể được server chấm toán
  học; provenance cho biết initial board do client cung cấp và đã qua validation.
- Cùng request ID và ngữ cảnh trả cùng response đã lưu. Muốn tính lại sau lượt
  luyện mới hoặc service phục hồi, dùng request ID mới.
- `ready` có ID bài, xác suất, phiên bản model/policy; các trạng thái còn lại
  không trả bài hoặc xác suất giả. Chưa đủ lịch sử và lỗi dịch vụ được tách riêng.
- `GET /api/instructor/classes/{id}/practice`: evidence của học viên đang thuộc
  lớp, chỉ gồm lượt gắn assignment của lớp đó. Không công bố free-practice log
  qua endpoint lớp và không gọi tỉ lệ đúng quan sát là mastery.

Log bài bổ trợ giữ nguyên source `map|classroom`, thêm `activity: supplementary`,
`exerciseId` và `recommendationId` nếu do AI chọn. Snapshot cũ không bị đổi shape;
metadata đã nhận vẫn bất biến. Bài bổ trợ lưu log nhưng UI không gửi completion
để tự hoàn thành challenge set hay trao điểm bản đồ.

## Kiểm tra

Backend: chạy `.\mvnw.cmd test` trong repo [AlgoVenture_Backend](../AlgoVenture_Backend/README.md), với PostgreSQL test riêng theo hướng dẫn của repo; không trỏ test suite vào database đang sử dụng.
Unity: chạy các bộ EditMode/PlayMode theo [README Unity](../AlgoVenture_Unity/README.md).
Kiểm thử bằng API/model response giả lập không chứng minh chất lượng model thật.
Test backend dùng gateway mock để kiểm tra contract,
idempotency, quyền truy cập và provenance. Test service kiểm tra policy, encoding,
shape và trạng thái chưa sẵn sàng. Các test này không xác nhận độ chính xác dự đoán
trên người học mới hoặc chất lượng model đa game.

Tài liệu API thư viện: [FastAPI](https://fastapi.tiangolo.com/tutorial/body-nested-models/)
và [ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html).

## Checkpoint research và dữ liệu huấn luyện Game

Đã tái lập cả 5 checkpoint simpleKT CSEDM và xuất ONNX, đối chiếu từng xác suất
trên 4.683 test predictions/fold. Công cụ, kết quả kiểm chứng và bộ xuất log
Game nằm tại [research/README.md](research/README.md). Artifact CSEDM chưa
tương thích vocab/target Game, nên không được dùng làm manifest phục vụ Bubble.
