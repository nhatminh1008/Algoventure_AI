# simpleKT + TC 70% cho game Bubble

Đã huấn luyện lại **simpleKT chuẩn** bằng log Bubble của game và xuất ONNX thật: `game-simplekt-task-v2-e52ed7b816d7`. Đây là phần đưa mô hình vào game; không chạy lại hoặc sửa các báo cáo nghiên cứu public dataset đã hoàn thành. Các kết quả game hiện tại vẫn có `qualityValidated=false`.

## Mô hình dự đoán gì?

simpleKT dùng lịch sử trả lời minigame của người chơi để dự đoán xác suất làm đúng **lần đổi chỗ đầu tiên cần thực hiện** của bài Bubble được đề xuất. TC 70% chọn bài có xác suất gần 0,70 nhất trong các bài được mô hình hỗ trợ. Con số này không phải xác suất hoàn thành cả bài, độ chính xác cam kết của AI, hay bằng chứng tăng kết quả học tập.

Kiến trúc giữ nguyên simpleKT được đóng gói trong nguồn đã ghim SHA-256; mô hình được khởi tạo và huấn luyện trên game, không lấy trọng số của dataset public. `bubble_task_types.py` chuyển board trước khi trả lời thành một loại câu hỏi ổn định:

- Độ dài board: 5, 7 hoặc 8.
- Pass đầu hoặc các pass sau.
- Cặp bên trái hoặc bên phải, với `2 * pair <= end` thuộc bên trái.
- Mật độ nghịch thế thấp hoặc cao, với `4 * inversions <= n * (n - 1)` thuộc mức thấp.

Chỉ nhận giá trị nguyên khác nhau trong [-99, 99], vị trí board hợp lệ và cặp thực sự cần đổi chỗ. Không dùng đáp án hay kết quả tương lai để tạo loại câu hỏi. Đổi nhãn các giá trị mà vẫn giữ thứ tự tương đối không đổi loại câu hỏi. API vẫn dùng mã board `bubble-board-v1`; mã nội bộ là `bubble-task-type-v1`, được ghim hash mã nguồn trong manifest. Lịch sử phục vụ mô hình chỉ lấy `minigame` để khớp dữ liệu huấn luyện.

Vocabulary huấn luyện có 20 loại; validation/test không có loại ngoài vocabulary. Ba bài đề xuất `bubble-5-v2`, `bubble-7-v2`, `bubble-8-v2` đều có loại đã xuất hiện trong train: lần lượt 12/23/20 quan sát từ 7/9/7 người chơi. Đây là hỗ trợ của **loại bài**, không phải bằng chứng từng board cụ thể đã được thử nghiệm về hiệu quả học tập.

## Dữ liệu và lựa chọn checkpoint

Nguồn bất biến: `.runtime/ai-research/bubble-minigame/features-v1-20261117/observations.jsonl`, 781 quan sát, 26 mã người chơi, 78 lượt chơi. SHA-256: `2c160c0f45d939abeb57842464d75410c72b74d76852150ac7b8d3a2a4fe1991`.

Giữ đúng split người chơi và thứ tự sự kiện trước đó: train/validation/test = 19/4/3 người, 557/122/102 quan sát, 538/118/99 mục tiêu được chấm. Quan sát đầu của mỗi người chỉ làm lịch sử. Nguồn có 365 input do server phát, 385 snapshot client được kiểm tra, 31 bản ghi cũ. Mã tài khoản không xác minh được danh tính người tham gia hay việc có được hỗ trợ khi chơi.

Protocol được ghi trước khi train: seed 42/43/44; một block, 128 chiều, 4 attention heads, dropout 0,1, tối đa 200 bước; Adam lr 0,001, weight decay 0,0001, gradient clip 1; tối đa 50 epoch, early stopping patience 8. Chọn duy nhất theo BCE validation thấp nhất giữa các seed/epoch; không hiệu chỉnh xác suất vì validation chỉ có 4 người và 5 câu sai. Seed 43, epoch 22 được chọn, BCE validation **0,14395**, so với prior train **0,18980**. Checkpoint chứa 418 bước cập nhật; quá trình seed 43 dừng sau 30 epoch.

`protocol.json`, `selection.json`, từng checkpoint và các file dataset đều có hash. Selection được ghi trước khi đánh giá test, nhưng test cũ đã được xem trong quá trình thiết kế lại cách mã hóa: kết quả test dưới đây là **đánh giá hồi cứu**, không phải một test mới chưa từng được xem.

## Kết quả đã đo

| Bộ đánh giá | Mô hình | BCE ↓ | Brier ↓ | AUC ↑ |
|---|---|---:|---:|---:|
| Test hồi cứu: 3 người, 99 mục tiêu, 8 sai | simpleKT | 0,25795 | 0,06706 | 0,67720 |
| Cùng test | Prior train | 0,28088 | 0,07430 | 0,50000 |
| Cùng test | Prior cập nhật bằng lịch sử quá khứ | 0,29928 | 0,07816 | 0,56319 |
| Người mới: 1 người, 40 mục tiêu, 3 sai | simpleKT cố định | 0,30239 | 0,07117 | 0,59459 |
| Cùng người mới | Prior train | 0,26712 | 0,06949 | 0,50000 |
| Cùng người mới | Prior cập nhật bằng lịch sử quá khứ | 0,29619 | 0,07137 | 0,40541 |

Test hồi cứu bootstrap theo **người chơi**, 2.000 lần: khoảng percentile BCE [0,10252; 0,36168], chênh lệch BCE với prior train [-0,06092; 0,02676]. Chỉ 3 người nên đây là khoảng thăm dò, không phải bằng chứng vượt baseline chắc chắn. Recall câu sai ở ngưỡng 0,5 bằng **0** ở cả test cũ và người mới, dù accuracy đạt 91,9% và 92,5%; không diễn giải accuracy cao thành khả năng nhận diện lỗi tốt.

Snapshot hiện tại ngày 18/11/2026 có 860 quan sát/27 mã người chơi, xuất bằng transaction chỉ đọc và cùng khóa HMAC. SHA-256: `30dde6a5a2edcace545d959626e8c0cf2f8d142775b6074b87751f8236377156`. Đã kiểm tra toàn bộ sự kiện gốc vẫn tồn tại, nội dung không đổi; loại toàn bộ 26 người cũ, gồm 38 sự kiện mới của họ. Người mới có 41 quan sát, chấm 40 mục tiêu; không dùng dữ liệu này để train, chọn seed, chọn checkpoint hoặc hiệu chỉnh. Trên người này BCE/Brier chưa tốt hơn prior train. Một người mới chưa đủ kết luận chất lượng hay hiệu quả học tập.

## Artifact và kiểm chứng

- Gói phục vụ: `.runtime/ai-research/game-simplekt-v2-serving/manifest.json` và `simplekt-game-task-v2.onnx`.
- Training, checkpoint và kết quả: `.runtime/ai-research/game-simplekt-v2-training-20261118/`.
- Test hồi cứu: `evaluation.json`; người mới: `new-learner-evaluation.json` trong thư mục training.
- 34 trường hợp so sánh PyTorch gốc / wrapper / ONNX, gồm 26 lịch sử thật và 8 hình dạng đầu vào; sai số lớn nhất `1,79e-7`. Đã kiểm tra đáp án placeholder của câu hiện tại không làm thay đổi dự đoán và lựa chọn TC khớp nhau.
- 8 unit tests kiểm tra encoder, baseline nhân quả, metric hai lớp, mã board/loại bài, tách người mới và phát hiện sửa/mất sự kiện cũ.

ONNX parity chứng minh việc xuất mô hình nhất quán về số học, không chứng minh chất lượng sư phạm. Game hiện chỉ có bằng chứng cho Bubble ở miền input trên. Chưa có dữ liệu phản thực cho các bài không được chọn, nên log hiện tại không đo được TC làm tăng kết quả học tập bao nhiêu. `SIMPLEKT_SERVING_PILOT.md` ghi lại artifact cũ; không dùng kết quả của nó để mô tả gói v2 này.

## Tái lập

Chạy từ thư mục `Algoventure_AI`. Các lệnh tạo thư mục mới và từ chối ghi đè kết quả cũ; không tự kích hoạt model. Python nghiên cứu hiện dùng PyTorch CPU 2.14.1; phiên bản và hash nguồn được ghi trong training summary. File ZIP chỉ cung cấp mã simpleKT đã ghim, không có bước train public dataset trong pipeline này.

```powershell
$py = '.runtime\ai-research-venv\Scripts\python.exe'
$archive = 'C:\Users\Nhat Minh\Desktop\DOCUMENT\CSEDM\Bản 2\CSEDM_FRESH_V2_M01_FULL.zip'
$run = '.runtime\ai-research\game-simplekt-v2-reproduction'
$package = '.runtime\ai-research\game-simplekt-v2-reproduction-serving'
& $py research\train_game_task_simplekt.py --source '.runtime\ai-research\bubble-minigame\features-v1-20261117' --archive $archive --output $run
& $py research\export_game_task_onnx.py --training $run --archive $archive --output $package
& $py research\evaluate_game_new_learners.py --original '.runtime\ai-research\bubble-minigame\features-v1-20261117\observations.jsonl' --current '.runtime\ai-research\game-current-snapshot-20261118\observations.jsonl' --manifest "$package\manifest.json" --training $run --output "$run\new-learner-evaluation.json"
& $py -m unittest research.test_train_game_task_simplekt research.test_evaluate_game_new_learners
& .venv\Scripts\python.exe -m unittest tests.test_bubble_task_types
```

SHA-256 ZIP nguồn yêu cầu: `16eaa53c856ca552f196b4216964ebbff64aa02c54ab2da8b725769cb7f0a3f3`. Để so sánh tái lập, giữ nguyên môi trường và các snapshot; chạy lại trong môi trường khác có thể có sai khác số học nhỏ.
