# go2-hand-control: điều khiển Go2 bằng cử chỉ bàn tay

Laptop nhận hình từ camera trước của Go2 qua WiFi (WebRTC), nhận dạng bàn tay rồi gửi lệnh `Move` / `StopMove`
(sport mode).

| Cử chỉ (đứng đối diện robot, khoảng 2 m) | Go2 |
|---|---|
| Khép ngón hoặc nắm tay, giữ yên ~0,3 s (bíp), phớt sang **trái / phải của bạn** | bước 0,3 m sang **phải / trái của Go2** |
| Chỉ ngón trỏ **lên**, giữ ~0,5 s | tiến 0,3 m về phía bạn (không tiến nếu sẽ gần hơn 1 m) |
| Chỉ ngón trỏ **xuống** | lùi 0,3 m |
| Chỉ ngón trỏ **sang ngang** | xoay 30 độ về phía ngón tay chỉ |
| Hai tay khép, giữ yên (bíp), cùng **hạ xuống** / **đưa lên** | ngồi / đứng |
| Chữ **V** (trỏ + giữa), giữ ~0,5 s, cách robot tối đa ~2 m | đi theo, giữ khoảng cách lúc ra hiệu (ít nhất 1,5 m) |
| **Xòe** bàn tay | DỪNG, kết thúc đi theo |

- Mỗi cử chỉ là một lệnh. Muốn lặp lại: bỏ dấu tay ra rồi làm lại (phớt thì đưa tay về chỗ cũ).
- Đang di chuyển hoặc đang đi theo thì chỉ nhận lệnh DỪNG. Đang ngồi thì phải ra hiệu đứng trước.
- Đi theo: robot không đi lùi; mất người thì dừng, quá 2 s thì kết thúc. Khoảng cách ước lượng từ bề rộng vai, sai số chưa đo.
- Tốc độ bước mặc định 0,4 m/s (`--speed`, tối đa 0,5; phím `+` / `-`). Ở 0,2 m/s robot gần như không bước. Phím `a` `d` `w` `s` thử di chuyển không cần tay.
- `--invert` đảo trái / phải, `--turn`, `--step`, `--follow-speed` đổi góc, bước và tốc độ đi theo.

## Cài đặt (Windows, Python 3.12)

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt

Hai mô hình không nằm trong repo, đặt vào thư mục `models/`:

    mkdir models
    curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
    # YOLO11s-pose (Ultralytics, AGPL-3.0): cài ultralytics trong một venv khác rồi xuất
    yolo export model=yolo11s-pose.pt format=onnx opset=16 imgsz=640 simplify=True

Khóa AES của robot: tạo file `.env` có dòng `GO2_AES_KEY=<32 ký tự hex>` (lấy bằng `unitree-fetch-aes-key`). Không commit file này.

## Chạy (theo thứ tự)

    .venv\Scripts\python go2_hand.py --webcam 0     # 1. webcam laptop, robot giả lập
    .venv\Scripts\python go2_hand.py --dry-run      # 2. camera Go2, không gửi lệnh chuyển động
    .venv\Scripts\python go2_hand.py                # 3. robot thật

Bước 2 và 3: nối WiFi Go2, tắt app Unitree Go, bấm `g` để bật. Phím cách = dừng, `x` = thoát.

## Né vật cản (mặc định bật)

Dùng dịch vụ `obstacles_avoid` có sẵn của Go2. Bấm `g` thì bật; nếu không bật được, điều khiển bằng tay không khởi động.

- Robot **dừng trước vật cản**, không tự đi vòng. Khi đi theo mà bị chặn 3 s thì báo BLOCKED, 15 s thì thôi đi theo.
- **Khi đang bật (`g`), cần gạt của tay cầm không lái được robot.** Bấm `g`, phím cách hoặc `x` để trả lại.
- Nếu chương trình bị tắt ngang hoặc mất WiFi mà cần gạt không ăn: `go2_hand.py --release`.
- `--no-avoid` chạy không né vật cản. `--dry-run` chỉ hỏi trạng thái, không đổi gì trên robot.

Kiểm tra lần đầu trên robot, theo thứ tự:
1. `--dry-run`, bấm `g`: phải thấy "obstacle avoidance answers".
2. Chạy thật, bấm `g`, robot đứng yên: thử L2+B trên tay cầm có làm robot nằm xuống không.
3. Chạy với `--step 0.6`, đặt thùng giấy rỗng, lớn, cách sườn phải robot 0,4 m rồi phớt tay sang trái. Robot phải dừng trước thùng (báo "time limit (blocked?)"); nếu chạm thùng thì né vật cản không hoạt động ở hướng đó.
4. Làm lại với bên trái, phía trước và phía sau, rồi mới thử chữ V.

## File
- `hand_core.py`: cử chỉ, một bước di chuyển, đi theo (thuần logic), ngưỡng nằm trong `HandParams`
- `vision.py`: YOLO-pose + MediaPipe Hands; `go2_hand.py`: chương trình chính
- `go2_link.py`: khóa AES, lệnh Sport API; `yolo_trt.py`: chạy mô hình YOLO
- `avoid.py`: né vật cản của Go2 qua WebRTC
- `python -m pytest -q`: test; `check_false.py <clip...>`: đếm lệnh nhầm trên video người không ra lệnh
- Tìm người chạy trên card đồ họa qua `onnxruntime-directml` (RTX 3060: 10 ms, CPU: 73 ms). Đừng cài thêm gói `onnxruntime` thường vào `.venv`: hai gói ghi đè nhau. Lúc mở, chương trình in "person detection on graphics card ..."; nếu in "CPU" thì nhận diện sẽ chậm.
