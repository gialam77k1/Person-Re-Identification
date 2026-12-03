# ReID Trace

ReID Trace là ứng dụng người dùng cuối độc lập với MLOps Control UI. Ứng dụng dùng
model đang phục vụ để tìm một người trong gallery camera mô phỏng và hiển thị lịch
sử xuất hiện theo camera, thời gian trong một tuần.

## Kiến trúc

```text
Browser :3002 -> Trace UI -> Trace API :8091
                              |-> Inference API /embed (champion đang phục vụ)
                              |-> MLflow alias champion (xác minh lineage)
                              |-> MinIO reid-trace-gallery (ảnh gốc bền vững)
                              |-> SQLite trace_data (identity/camera/thời gian)
                              `-> Qdrant reid_gallery_active (embedding gallery)
```

Mỗi cặp `model release + gallery revision` có collection Qdrant bất biến riêng.
Alias `reid_gallery_active` chỉ chuyển sau khi toàn bộ ảnh được embedding thành
công. Vì ảnh gốc vẫn nằm trong MinIO nên khi champion đổi từ v2 sang v3, v4..., hệ
thống tự re-index mà người dùng không phải tải gallery lên lại.
Trace API kiểm tra champion định kỳ (mặc định 30 giây), nên quá trình này không phụ
thuộc vào việc người dùng có đang mở giao diện hay không.

Trong thời gian re-index, tìm kiếm vẫn dùng collection đang active và trả rõ
`compatibility_mode=true`, `query_model_release`, `gallery_model_release` cùng cảnh
báo. Kết quả lúc này chỉ mang tính tạm thời vì hai không gian embedding có thể lệch.

## Khởi chạy

```bash
cd ~/conbobietbay/Person-Re-Identification
./scripts/mlops_stack.sh up
./scripts/mlops_stack.sh verify
```

Mở `http://localhost:3002`. Trace API có Swagger tại
`http://localhost:8091/docs`.

## Tạo gallery mô phỏng

Vào **Gallery mô phỏng**, chọn một thư mục có ảnh JPG/PNG. Hệ thống hỗ trợ tên ảnh
Market/Duke/MSMT hoặc `manifest.json`:

```json
{
  "dataset": "demo-week",
  "samples": [
    {"image": "images/person-a-cam-1.jpg", "person_id": "person-a", "camera_id": 1}
  ]
}
```

Mặc định hệ thống chọn tối đa 50 identity, mỗi identity 4–8 ảnh và bắt buộc xuất
hiện ở ít nhất hai camera. Tối đa sáu camera nguồn phổ biến nhất được ánh xạ ổn
định về camera 1–6. Thời gian UTC+7 được sinh trong đúng tuần đã chọn; ảnh cùng
camera cách nhau vài giây, chuyển camera có độ trễ di chuyển theo số chặng.

## Tìm kiếm

Vào **Tìm người**, tải một ảnh query. Trace API gọi `/embed`, tìm các vector gần
nhất trong Qdrant, gom theo identity và trả tối đa ba candidate. Identity hạng đầu
chỉ được coi là match khi similarity đạt `TRACE_MATCH_THRESHOLD` (mặc định 0.60).

Trang kết quả hiển thị model release, cảnh báo version nếu có, similarity, camera
1–6 và timeline các lần xuất hiện. Ảnh query không được lưu vào gallery.

## Dữ liệu bền vững

- `reid-minio-data`: ảnh gallery gốc; không bị mất khi container dừng.
- `reid-trace-data`: SQLite metadata và trạng thái re-index.
- Qdrant bind mount: collection embedding theo từng release.

`docker compose down` giữ dữ liệu. Chỉ thao tác xóa volume/bind mount mới làm mất
dữ liệu tương ứng.
