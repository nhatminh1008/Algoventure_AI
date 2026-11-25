# Kiểm chứng checkpoint và chuẩn bị dữ liệu Game

## Thử nghiệm chỉ dùng minigame Bubble — 17/11/2026

Nhánh research mới dùng **trạng thái trước thao tác và lịch sử trả lời đã có**,
không dùng board hash làm embedding. `bubble_state_features.py` tạo 29 đặc trưng
bàn (thứ hạng giá trị, vị trí, nghịch thế, trùng số…) và 6 đặc trưng lịch sử nhân
quả. Board chưa gặp vẫn được biểu diễn; đáp án hiện tại, hành động đã chọn,
trạng thái sau thao tác và thông tin tương lai không được đưa vào đầu vào.

`prepare_bubble_features.py` đọc DB trong giao dịch chỉ đọc để bổ sung `before`
vào snapshot đã chốt. Nó đối chiếu HMAC learner/attempt/sequence, nhãn và hash
bàn, giữ nguyên người học/thứ tự/nhãn của các tập. Key riêng và dữ liệu từng
người nằm trong `.runtime`, không commit. Dependency đọc DB nằm trong
`requirements-pilot.txt`; training dùng môi trường research riêng.

Ví dụ từ gốc repo, thay đường dẫn snapshot/output bằng thư mục của lượt chạy:

```powershell
.\.venv\Scripts\python.exe research\prepare_bubble_features.py `
  --snapshot .runtime\ai-research\bubble-minigame\snapshots\20261116-235344-656505 `
  --key .runtime\ai-research\bubble-minigame\pseudonym.key `
  --output .runtime\ai-research\bubble-minigame\features-new

.\.runtime\ai-research-venv\Scripts\python.exe research\train_bubble_features.py `
  --dataset .runtime\ai-research\bubble-minigame\features-new `
  --archive 'C:\Users\Nhat Minh\Desktop\DOCUMENT\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip' `
  --output .runtime\ai-research\experiments\bubble-features-new --experimental
```

Trainer giữ attention nhân quả simpleKT đã pin, giảm về 32 dimensions/1 block,
thêm nhánh tuyến tính trực tiếp từ đặc trưng và khởi tạo theo tỷ lệ đúng train.
Hai cấu hình dropout 0.10/0.25, seed 42, AdamW 0.001, weight decay 0.01;
tối thiểu 15/tối đa 60 epoch, patience 5. Chọn checkpoint bằng BCE validation,
kể cả epoch 0; trainer không mở `test.jsonl`. Source, cấu hình, hash và đường
loss được lưu trong từng experiment để tái lập.

`evaluate_bubble_features.py` đối chiếu model với tỷ lệ đúng train, prior lịch
sử và logistic regression L2 `C=1`. Cần protocol và `final-selection-plan.json`
được chốt trước đánh giá; hệ số logistic chỉ fit trên train. Threshold báo cáo
là 0.5, không chỉnh theo test. Các file `evaluation.json`, `test-predictions.jsonl`
và `structural-logistic-model.json` lưu kết quả/đầu ra. `bubble_linear_model.py`
cung cấp `predict_probabilities` và `predict_next` để nạp artifact JSON này.

Ở lượt chạy hiện tại, logistic 35 đặc trưng có validation BCE thấp nhất nên
được chọn làm **ứng viên research tạm thời**, thay vì mặc định model sâu hơn
phải tốt hơn. Xem [kết quả tổng hợp](bubble-minigame-feature-results.json).
Test chỉ có 3 tài khoản/99 targets/8 nhãn sai và đã được xem trước lần cải tiến;
so sánh này là retrospective, cần người học mới để xác nhận độc lập. BCE/Brier
giảm nhưng AUC cũng giảm, và chưa phát hiện nhãn sai ở threshold 0.5.

Đây là contract research mới; artifact feature/simpleKT hoặc logistic **chưa
tương thích loader ONNX đang phục vụ Game**. Không thay registry, policy Target
Correctness hay bật model trong service từ kết quả này.

Kiểm tra đầy đủ, gồm các test cần source archive:

```powershell
$env:BUBBLE_SIMPLEKT_ARCHIVE = 'C:\Users\Nhat Minh\Desktop\DOCUMENT\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip'
.\.runtime\ai-research-venv\Scripts\python.exe -m unittest discover -s research -p 'test_*.py' -v
```

## Hồ sơ kiểm chứng trước đó

Ngày kiểm tra: 03/11/2026. Giữ lựa chọn **simpleKT + Target Correctness 0.70**.

## Đã kiểm chứng

`audit_csedm.py` kiểm tra SHA-256 của archive frozen và cả 5 checkpoint;
nạp đúng source/config/vocab trong archive, `load_state_dict(strict=True)`;
chạy CPU và xuất ONNX với 6 đầu vào int64 giống contract của service.

Source gốc tạo attention mask bằng NumPy. Bản xuất thay riêng bước tạo mask
bằng `torch.arange` để độ dài chuỗi thay đổi được. Không sửa trọng số hoặc
archive gốc. So sánh bản gốc, bản portable và ONNX trên toàn bộ test;
kiểm tra thêm 5 cặp batch/độ dài (history 1, 2, 5, 17, 199). Đổi response
của câu hiện tại không được làm đổi prediction của câu đó hoặc quá khứ.
Fixtures ngẫu nhiên chỉ phục vụ kiểm tra kỹ thuật, không dùng huấn luyện.

Kết quả lưu trong [csedm-audit.json](csedm-audit.json):

| Fold | Số dự đoán test | AUC ONNX | Accuracy ONNX |
| --- | ---: | ---: | ---: |
| 0 | 4683 | 0.807089 | 0.760624 |
| 1 | 4683 | 0.806093 | 0.760196 |
| 2 | 4683 | 0.805345 | 0.759129 |
| 3 | 4683 | 0.805853 | 0.765535 |
| 4 | 4683 | 0.806235 | 0.761905 |

Mỗi fold dùng cùng tập test; không cộng lại thành 23.415 mẫu độc lập.
Sai lệch lớn nhất so với xác suất research đã lưu: 7.16e-7.
Sai lệch lớn nhất giữa bản gốc/portable/ONNX và các fixture: 1.17e-6,
thấp hơn ngưỡng kiểm tra 2e-5. Nhãn và thứ tự dự đoán khớp reference.
Đây là tái lập dự đoán CSEDM, không chứng minh hiệu quả học tập trong Game.

## Chạy lại

Cài `requirements.txt` trong môi trường research riêng (Python 3.11).
Môi trường đã chạy tại repo là `.runtime/ai-research-venv`, dùng PyTorch CPU
có sẵn qua `--system-site-packages`. Service FastAPI vẫn dùng môi trường riêng.

Từ thư mục gốc AlgoVenture_AI, tạo môi trường research bằng PowerShell:

```powershell
python -m venv .runtime/ai-research-venv
& .runtime/ai-research-venv/Scripts/python.exe -m pip install -r research/requirements.txt
```

Chạy kiểm chứng checkpoint:

```powershell
& .runtime/ai-research-venv/Scripts/python.exe research/audit_csedm.py `
  --archive 'C:\Users\Nhat Minh\Desktop\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip' `
  --output .runtime/ai-research/csedm
```

ONNX và vocab nằm trong `.runtime/ai-research/csedm/fold0` đến `fold4`.
Không tạo manifest triển khai Game. Export dùng TorchScript ONNX exporter
`dynamo=False` (có cảnh báo deprecated); các kiểm tra parity và shape là bắt buộc
khi đổi exporter hoặc dependency. Summary được đặt `running` trước mỗi lần chạy;
chỉ có `passed` khi cả 5 fold hoàn tất.

## Đợt chạy thử 12 học viên với ba bài Bubble

Mỗi học viên dùng một tài khoản Learner riêng. Vào **Luyện bổ trợ → Bubble**,
chọn bài thủ công theo thứ tự được phân, chơi mỗi bài một lượt rồi đồng bộ trước
khi mở bài tiếp theo. Ghi lại giờ bắt đầu đợt. A là **Đổi chỗ cơ bản**, B là
**Các số bằng nhau**, C là **Thử thách số âm**.

| Suất | Thứ tự |
| --- | --- |
| P01–P02 | A → B → C |
| P03–P04 | A → C → B |
| P05–P06 | B → A → C |
| P07–P08 | B → C → A |
| P09–P10 | C → A → B |
| P11–P12 | C → B → A |

Từ thư mục gốc AlgoVenture_AI, cài dependency kiểm tra và tạo danh sách riêng.
Điền email của 12 tài khoản vào `.runtime/bubble-pilot-roster.json`.
Giữ file này trong `.runtime` trên máy người điều phối.

```powershell
.\.venv\Scripts\python.exe -m pip install -r research/requirements-pilot.txt
.\.venv\Scripts\python.exe research/check_bubble_pilot.py --init-roster
```

Sau khi học viên đồng bộ, thay mốc ví dụ bằng **giờ bắt đầu thật**, kèm múi giờ.
Có thể thêm `--until` để giới hạn thời điểm bắt đầu lượt cuối, hoặc
`--backend-env` nếu Backend không nằm ở thư mục cùng cấp.

```powershell
.\.venv\Scripts\python.exe research/check_bubble_pilot.py --since '2026-11-16T15:00:00+07:00'
```

Script đọc PostgreSQL trong giao dịch chỉ đọc qua cấu hình Backend, rồi in bảng
12 suất theo mã để thấy ô còn thiếu và thứ tự thực tế. Cả **Đúng** và **Sai** đều
tính nếu là thao tác đầu tiên được Backend chấm trên đúng bàn mở đầu.
Lượt chơi lại không làm tăng tổng. Biên thời gian dựa trên lúc bắt đầu lượt,
nên lượt đồng bộ muộn vẫn được tính khi chạy kiểm tra lại. Đủ 36 log thì mã thoát
là 0, thiếu log là 1, lỗi tham số hoặc kết nối là 2.

## Dữ liệu Game hiện tại

`export_game_observations.py` đọc **read-only** các firstResponse đã được backend
replay xác nhận, dùng encoding board đúng `PracticeCatalog.questionId`.
Giữ thứ tự received_at của attempt rồi sequence, giống lịch sử phục vụ inference.
Retries và sự kiện tự động không thành nhãn mới. Cả minigame và bài bổ trợ
chung schema, có activity/source/exerciseId để truy nguồn.

Mặc định loại tài khoản email bắt đầu `qa.`. Đây chỉ là quy tắc loại QA đã biết,
không chứng nhận các tài khoản còn lại là người tham gia nghiên cứu thật.
ID người học/lượt chơi được thay bằng HMAC; key nằm riêng tại output, không
commit key hoặc dữ liệu từng người. Người có quyền truy cập folder vẫn có thể
liên kết các dòng cùng người học: đây là pseudonymization, không phải ẩn danh hoàn toàn.

Snapshot [game-readiness.json](game-readiness.json): 59 observations, 1 tài khoản,
8 lượt; gồm 38 first responses minigame và 21 first responses bổ trợ;
loại 54 QA observations. Cả 3 bài bổ trợ đã có log.
Không đủ để chia train/validation/test theo người học và đánh giá model Game.

Đặt biến môi trường chuẩn `PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE`, `PGPASSWORD`
hoặc dùng pgpass; không ghi password vào command/file được commit:

```powershell
& .runtime/ai-research-venv/Scripts/python.exe research/export_game_observations.py `
  --psql 'C:\Program Files\PostgreSQL\18\bin\psql.exe' `
  --output .runtime/ai-research/game
& .runtime/ai-research-venv/Scripts/python.exe -m unittest discover `
  -s research -p 'test_*.py'
```

`--include-qa` chỉ để debug pipeline; report vẫn `trainingApproved=false`.
Output gồm `observations.jsonl`, `readiness.json`, `pseudonym.key`. Giữ key ổn định
khi cần nối nhiều snapshot; không trộn snapshot dùng các key khác nhau.

## Chuẩn bị dataset và huấn luyện thử

Phần đánh giá chất lượng AI đang hoãn theo yêu cầu. Hai lệnh dưới đây hoàn thiện
pipeline kỹ thuật với dữ liệu đang có, không yêu cầu đủ người tham gia nghiên cứu:

```powershell
& .runtime/ai-research-venv/Scripts/python.exe research/prepare_game_dataset.py `
  --observations .runtime/ai-research/game/observations.jsonl `
  --output .runtime/ai-research/game/dataset
& .runtime/ai-research-venv/Scripts/python.exe research/train_game_simplekt.py `
  --experimental --dataset .runtime/ai-research/game/dataset `
  --archive 'C:\Users\Nhat Minh\Desktop\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip' `
  --output .runtime/ai-research/experiments/bubble-dev-001 `
  --epochs 2 --max-steps 2
```

Thư mục experiment phải mới; lệnh từ chối ghi đè. Cài dependency research riêng
trước khi chạy. Công cụ không đọc validation/test để huấn luyện, không tự cấu hình
AI service hoặc sinh manifest triển khai.

Dataset có `train.jsonl`, `validation.jsonl`, `test.jsonl`, `vocab.json`,
`learner-splits.json`, `dataset.json`:

- Người học không xuất hiện ở nhiều tập; vocab chỉ fit trên train. QA bị từ chối.
- Ít hơn 3 người học: toàn bộ ở train, hai tập còn lại để trống; không dựng tập test giả.
- Giữ thứ tự log, nối lịch sử cả minigame và bổ trợ giống inference.
  Cửa sổ tối đa 200 observations, chồng 1 observation làm ngữ cảnh.
  Mỗi response sau observation đầu tiên của mỗi người được tính loss đúng 1 lần.
- OOV ở validation/test có ID riêng, không thêm vào train vocab.
- Chia snapshot bằng hash rank với seed cố định, khoảng 60/20/20 khi đủ nhóm.
  Tập có thể đổi khi thêm người học: cần đóng băng `learner-splits.json`
  và dataset cho mỗi nghiên cứu; chưa hỗ trợ nối cohort mới vào split đã đóng băng.
- `bubble-candidates.json` là snapshot catalog backend. Unit test báo lỗi nếu
  ID/input trong `PracticeCatalog.java` thay đổi; cập nhật snapshot khi sửa catalog.

Trainer dùng **source simpleKT đã pin trong research**, kiến trúc 256 dimensions,
2 attention blocks, 4 heads; khởi tạo trọng số mới cho Game. Không chuyển embedding
CSEDM thành Bubble bằng cách đổi tên. Adam 1e-4, BCE cho next response,
gradient clipping; checkpoint lưu kèm config/vocab, seed, hash dữ liệu và source.
Huấn luyện thử từ đầu này chỉ xác nhận pipeline; chiến lược huấn luyện/adapt
chính thức và đánh giá sẽ xử lý sau. `trainingApproved=false` ở exporter có nghĩa
chưa đủ chứng cứ dùng làm nghiên cứu/triển khai, không cấm thử kỹ thuật bằng
`--experimental`.

Đã chạy thử 2 optimizer steps trên 59 observations thật ngoài QA (58 targets),
52 board IDs. Cả 3 candidate có trong vocab nhưng mỗi board đầu bài mới có
1 observation từ 1 người. Checkpoint được nạp lại với `strict=True` và kiểm tra
đổi response hiện tại không làm đổi prediction của hiện tại/quá khứ.
Kết quả kỹ thuật: [game-training-smoke.json](game-training-smoke.json),
coverage: [game-dataset.json](game-dataset.json).

Training loss chỉ là thông tin debug; chưa đo AUC/calibration cho Game.
Không sinh manifest có `validation.status=passed`. Checkpoint thử chỉ được phục vụ
trong chế độ dev opt-in dưới đây. Policy vẫn là Target Correctness 0.70.

## Xuất ONNX và nối Game trong chế độ dev

```powershell
& .runtime/ai-research-venv/Scripts/python.exe research/export_game_onnx.py `
  --experimental --experiment .runtime/ai-research/experiments/bubble-smoke-reload-20261103 `
  --dataset .runtime/ai-research/game/dataset `
  --archive 'C:\Users\Nhat Minh\Desktop\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip' `
  --output .runtime/ai-research/game-artifact
.\scripts\start-ai.ps1 -Experimental
# Terminal khác:
.\scripts\start-backend.ps1 -SkipBuild -ExperimentalAi
```

Thay đường dẫn experiment nếu tự huấn luyện run khác. Dataset phải khớp hash
đã lưu trong run; output phải là thư mục mới. Exporter kiểm tra trọng số, source,
10 cặp batch/độ dài, tính bất biến với response hiện tại, và bài TC 0.70 chọn
trước/sau chuyển ONNX. Chỉ sau khi các kiểm tra đạt mới ghi manifest dev.
Sai lệch lớn nhất của run hiện tại là 5.96e-8; báo cáo kỹ thuật ở
`.runtime/ai-research/game-artifact/technical-validation.json`.

Chạy lại kiểm tra real-artifact từ thư mục gốc `AlgoVenture_AI`:

```powershell
$env:AI_TEST_MANIFEST=(Resolve-Path '.\.runtime\ai-research\game-artifact\manifest.json').Path
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Browser test thật nằm tại Game `tests/practice-live-ai.spec.ts`, mặc định skip.
Trong thư mục Game, khi 3 service đang chạy:

```powershell
$env:RUN_LIVE_AI='true'
$env:PLAYWRIGHT_CHANNEL='msedge'
npx playwright test tests/practice-live-ai.spec.ts
```

Test tạo tài khoản `qa.ai.live.*`, chơi bài thư viện, nhận đề xuất ONNX thật,
làm bài AI chọn, đọc lại log đã lưu và yêu cầu đề xuất mới. Không dùng mock API
hoặc xác suất giả; dữ liệu test vẫn bị exporter loại theo prefix QA.

Đã xác nhận trên PostgreSQL thật: đề xuất lần đầu dùng 4 observations, sau khi
luyện dùng 8; recommendation IDs mới và provenance được giữ đúng. Không có
assertion ép bài phải đổi, vì TC có thể chọn lại cùng bài khi xác suất gần mục tiêu.

## Phần còn lại để bật đề xuất Game

1. Thu log người học thật cho cả minigame và 3 bài bổ trợ; kiểm tra chất lượng
   nhãn first-response và coverage board của từng candidate.
2. Chia dữ liệu theo người học trước khi fit vocab. Dành nhóm validation/test
   riêng, báo cáo OOV và calibration. CSEDM có 50 bài, 18 KC lập trình;
   không gán tùy ý chúng thành `bubble.next_swap.v1` hoặc board Game.
3. Huấn luyện/adapt simpleKT với target Game, kiểm tra Target Correctness 0.70
   trên xác suất đã đánh giá. Chuyển ONNX, làm lại parity và causal checks.
4. Tạo manifest Game kèm hash/vocab/evidence, rồi cấu hình AI service và backend.

Hiện checkpoint CSEDM đã dùng lại được cho nghiên cứu/inference CSEDM.
Game vẫn chưa có artifact triển khai đã kiểm chứng. Việc sửa vocab/manifest đơn thuần
không biến checkpoint này thành model dự đoán đúng cho Bubble.
# Export nhiều game và theo dõi độ sẵn sàng

`export_game_observations.py --all-contracts --curriculum <curriculum.json>`
xuất Bubble tăng dần (`bubble-board-v1`), Bubble giảm dần
(`bubble-board-descending-v1`) và các bài ngoài Bubble (`game-state-v1/next_action`)
vào các thư mục contract riêng. Báo cáo `lessonCoverage` gồm cả lesson chưa có dữ liệu. Chỉ first-response
có nhãn đúng/sai đã chấm mới được đưa vào; telemetry chưa chấm và retry được đếm
riêng. Không gọi inference hay tự training trong bước export.

`serverVerified=true` nghĩa là backend đã chấm response theo luật, không tự có
nghĩa initial board do server cấp. Giữ `inputVerified` và `inputProvenance`
(`server_challenge` hoặc `validated_client_snapshot`) qua export và preparation.
Readiness báo số quan sát theo nguồn; không tuyên bố training/deployment approved.

Dataset preparation chọn đúng encoding/target từ catalog, báo số quan sát thuộc
contract khác đã loại, thống kê coverage theo lesson và không fit vocab trên
validation/test. Candidate generic phải có `lessonId`, `kcId`, question ID đúng
canonical encoder; không ánh xạ tùy ý về KC hoặc question của Bubble.

Các test generic dùng dữ liệu dựng để kiểm tra pipeline. Chúng không phải model
graph/array/linked đã huấn luyện và không chứng minh chất lượng dự đoán.

## Dataset và huấn luyện cho các bài trên map

`--all-lessons` lấy danh sách bài trực tiếp từ curriculum của Backend. Dataset
dùng phản hồi đầu tiên đã được Backend chấm trên đề Backend cấp. Người chơi
cần đăng nhập để gửi log của các lượt này. Giữ cùng thư mục export giữa các
lần xuất để dùng lại khóa mã hóa định danh và giữ ổn định tập của mỗi người.

Pipeline huấn luyện Bubble hiện dùng contract tăng dần `bubble-board-v1` và mục
tiêu `first_swap_opportunity`. Log giảm dần được giữ trong export riêng để đo
độ phủ của chiều này và chuẩn bị catalog phù hợp.
Các bài còn lại dùng `game-task-v1` cho huấn luyện offline, với mục tiêu dự đoán
tính đúng của phản hồi tiếp theo. Loại câu hỏi dùng bài và độ khó. Riêng Stack
và Queue Tổng hợp, loại câu hỏi dùng thêm chiều xếp và số thẻ đang ở trên bàn
trước thao tác. Dễ, Vừa, Khó dùng lần lượt 4, 6, 8 thẻ. Log Tổng hợp theo luật
cũ được thống kê trong `legacy_mixed_rule`. Nhãn của hai bài Tổng hợp cho biết
thao tác có hợp lệ theo luật Stack/Queue, phù hợp với mục tiêu dự đoán tính hợp lệ.
Chạy lại exporter từ DB để bổ sung thông tin bàn xếp vào các bản export cũ.

Từ thư mục AI, dùng cấu hình kết nối `PG*` của database chứa log và môi trường
Python nghiên cứu hiện có. `$pinnedArchive` trỏ đến archive simpleKT đã ghim.

```powershell
python research/export_game_observations.py --all-contracts --curriculum ../AlgoVenture_Backend/src/main/resources/curriculum.json --output .runtime/map-export
python research/prepare_game_dataset.py --all-lessons --observations .runtime/map-export/observations.jsonl --output .runtime/map-datasets
python research/train_game_simplekt.py --dataset .runtime/map-datasets/game-task-v1--next_action --archive $pinnedArchive --output .runtime/map-game-training --epochs 5 --experimental
```

Thư mục Bubble là `bubble-board-v1--first_swap_opportunity`. Mỗi thư mục có
catalog, các tập theo người học và `dataset.json`. File `dataset.json` ở ngoài
tổng hợp độ phủ toàn map. Chọn `--collections` để tạo một dataset với tám bài
Stack và Queue. Có thể chỉ định đường dẫn curriculum bằng `--curriculum`.

Để kiểm thử từ DB QA, dùng `--include-qa` khi export và `--qa-smoke` khi chuẩn
bị dataset trong một thư mục riêng. Trainer từ chối dataset có cờ QA.
Huấn luyện thử cần chuỗi ở cả train và validation. Đánh giá checkpoint trên
người học giữ riêng trước khi dùng trong API.

## Kết quả cả màn trên bản đồ và trong lớp

Chạy từ thư mục AI với `psql` và biến kết nối `PG*` của Neon. Mỗi lần chạy
đọc một snapshot trong giao dịch chỉ đọc và tạo một thư mục kết quả mới.
Dùng lại khóa 32 byte của lần xuất trước để giữ cùng mã người học và cùng tập
kiểm định. Lần đầu có thể bỏ `--key-file` để sinh khóa trong thư mục kết quả.

```powershell
python research/export_game_outcomes.py --curriculum ../AlgoVenture_Backend/src/main/resources/curriculum.json --key-file .runtime/map-export/pseudonym.key --output .runtime/level-outcomes-01
```

`attempts.jsonl` có một dòng cho mỗi lượt chơi thường của người học, kể cả
lượt bỏ dở và đang chơi. Mã người học, lượt chơi, đề máy chủ và bài giao được
thay bằng HMAC. Bộ lọc QA dùng quy ước email hiện có. Mỗi dòng giữ nguồn
bản đồ/lớp, đơn vị chơi, mức/chặng, thời điểm chơi/nhận, giới hạn cấp cho
đề, số lỗi đã chấm, trạng thái báo về và bằng chứng xác minh. Khi chơi lại
cùng đề, biên nhận được gắn theo mã lượt hoặc bằng một kết quả qua duy nhất
khớp người, bài, bài giao và mã đề. Biên nhận cho một lượt có thể chỉ xác nhận
một chặng trong cả bài giao.

- `verifiedPassed` có giá trị khi backend xác minh kết quả qua hợp đồng
  `attemptOutcome` hoặc có bằng chứng lịch sử từ luồng Bubble, điểm chính thức
  hoặc biên nhận. Dữ liệu có điểm 0 sao mâu thuẫn với trạng thái qua được để trống.
- `researchPassed` bổ sung các kết quả lịch sử có thời gian và số lỗi phù hợp
  công thức hiện tại. Nhóm này mang `evidenceTier=corroborated`. Đối soát kiểm
  tra thời gian chơi sau khi trừ các khoảng tạm dừng, thời gian kể từ lúc cấp
  đề, luật phạt và giới hạn màn. Với ván cũ có chuyển chặng giữa lượt, bộ xuất
  giữ kết quả chưa xác minh khi thiếu bằng chứng chính thức. Trường phiên bản
  luật để trống nếu client cũ không gửi.
- `summary.json` tách số lượt có trạng thái qua/hết giờ trên đề máy chủ sau
  khi qua Dễ (`afterEasyReported`), số có bằng chứng để nghiên cứu
  (`afterEasyPass`) và số đã xác minh (`afterEasyVerified`). Mốc thời gian
  là lúc kết thúc Dễ so với lúc bắt đầu Thường/Khó của cùng người và cùng
  game có quyền chọn mức. Bảng `coverage` giữ cả các game có số mẫu bằng 0.
  Giữ ngữ cảnh bài giao khi đánh giá chính sách chọn mức tự do. Khi dựng đặc
  trưng cho một quyết định thật, chỉ dùng dữ liệu backend đã nhận trước quyết
  định đó. Trạng thái, thời gian thực chơi và số lỗi của lượt đích chỉ phục vụ
  xác định/kiểm tra nhãn.

Trong lần đối soát Neon ngày 24/11/2026, có 2.327 lượt của 44 tài khoản. Nhóm
sau khi qua Dễ có 555 lượt kết thúc trên đề đã cấp. Có 523 lượt qua đã xác
minh và 28 lượt hết giờ đối soát được theo công thức hiện tại. Bốn lượt hết
giờ còn lại có thời gian chơi báo về vượt thời gian sau khi trừ lúc tạm dừng.
Tập nghiên cứu tương ứng có 551 lượt. Số liệu được tính lại theo snapshot
khi chạy lệnh trên.

### Huấn luyện thử mô hình qua cả màn

Dùng Python trong môi trường nghiên cứu và một snapshot từ bộ xuất kết quả.

```powershell
python research/train_game_completion.py --source .runtime/level-outcomes-01 --output .runtime/game-completion-01
```

Mô hình hồi quy logistic dùng chung cho 13 bài cho chọn độ khó. Tập chính
dùng nhãn đã xác minh và yêu cầu backend đã nhận lượt qua Dễ trước lúc bắt
đầu lượt đích. Với lần chọn Thường/Khó đầu tiên, đặc trưng lấy tại lúc
backend xác nhận lượt qua Dễ đầu tiên. Mỗi người học được giữ riêng trong
một lượt đánh giá. Báo cáo so sánh xác suất với cách dùng tỷ lệ qua chung
và cách dự đoán theo bài, độ khó. Khi so sánh với mốc 70%, chỉ điểm số của
mức người chơi thật sự chọn có kết quả để đối chiếu. File `model.json` chứa
trọng số huấn luyện thử. File `evaluation.json` chứa kết quả ngoài mẫu
và số lượt đánh giá được trong vùng 65–75%.
