# Khoanh vùng drop khi quantize VLM của SmolVLA (FoldQuant, fake-quant)

Checkpoint `hf-so101-left-arm-3tasks`, task 1 episode 0. 20 frame eval (0, 10, …, 190), 20 frame calibration (5, 15, …), noise seed 42. Chỉ quantize 16 layer text của VLM; vision, connector, action expert giữ float. Weight làm tròn RTN (chưa GPTQ). Script: `localize_drop.py`; số liệu: `localize_drop.json`; log: `localize_drop.log`. Sau khi gỡ quantize, output khớp float tuyệt đối (max diff 0).

Thước đo: độ lệch action chunk (50 bước × 6 khớp) so với float, MAE theo độ (5 khớp) và gripper (0–100).

## A. Nhiễu nền
Chỉ đổi seed noise (42 → 43): joint MAE **0,97°**, gripper 0,18, max 7,5°. Sai lệch quantize nhỏ hơn mức này là nằm trong độ ngẫu nhiên vốn có của model.

## B. Weight hay activation

| Scheme | Chỉ weight | Chỉ activation | Cả hai |
|---|---|---|---|
| w8a8 (RTN, không mẹo) | 0,13° / grip 0,04 | 0,30° / grip 0,16 | 0,30° / grip 0,14 |
| w8a8_sr (+SmoothQuant α=0,4 +Hadamard 64) | 0,09° / 0,04 | 0,11° / 0,04 | 0,14° / 0,05 |
| w4a4_sr | 1,65° / 1,20 (max 15,7°) | 1,49° / 0,67 (max 12,5°) | 2,47° / 1,44 (max 18,2°) |

- INT8 không mẹo: activation là nguồn drop chính (gấp khoảng 2,3 lần weight, gripper gấp khoảng 4 lần). Kết quả khớp giả thuyết activation động gây drop nhiều hơn.
- SmoothQuant + rotation giảm phần lỗi do activation khoảng 3 lần. W8A8_sr lệch khoảng 1/7 nhiễu nền.
- INT4: lệch vượt nhiễu nền. Ở mức này weight RTN còn tệ hơn activation, nên GPTQ là bước cần thử.

## C. Sai số làm tròn activation tại từng site (trung bình 16 layer, 5 frame)
Outlier ratio = max|x| / RMS theo token (trung vị).

| Site | Outlier | INT8 raw / SQ / SQ+rot | INT4 raw / SQ / SQ+rot |
|---|---|---|---|
| qkv | 11,3 | 2,9% / 2,1% / 0,8% | 41% / 32% / 14% |
| o | 5,4 | 1,3% / 1,3% / 0,9% | 21% / 21% / 17% |
| gateup | 5,8 | 1,6% / 1,3% / 0,8% | 26% / 23% / 14% |
| down | 13,0 | 3,3% / 3,6% / 1,0% | 42% / 44% / 18% |

- `down` và `qkv` có nhiều outlier nhất. Phần lớn tác dụng đến từ rotation; SmoothQuant không giúp ở `down` (o không có SQ).
- Sau rotation, INT4 vẫn còn sai số 14–18% mỗi site, so với khoảng 1% ở INT8.

## D. Quantize từng layer một (w8a8_sr, 10 frame)
Layer 0–3 nhạy nhất (0,05–0,07°), các layer 4–15 khoảng 0,02–0,04°. Weight và activation tương đương nhau. Không có layer nào trội hẳn.

## E. Sai số KV cache (w8a8_sr, toàn bộ VLM)
K: 0,4% (L0) → khoảng 1,2% (L15); V: khoảng 1,5–2,2%. Tăng dần đều, không nhảy ở layer nào.

## Kết luận
1. Với 16 layer VLM, W8A8 có SmoothQuant + rotation gần như không gây drop. Drop do activation chỉ đáng kể khi không có các mẹo này.
2. Drop thật xuất hiện ở 4 bit, cả weight (RTN) lẫn activation. Site khó nhất là `down`/`qkv`; layer đầu nhạy hơn.
3. Nếu drop đã quan sát xuất hiện ở W8A8, nhiều khả năng nó nằm ngoài VLM (vision, connector, expert) hoặc ở runtime/kernel, chưa được đo trong đợt này.

## Giới hạn
1 episode, 1 task; độ lệch offline, chưa phải success rate; chưa GPTQ; chưa quantize vision/connector/expert.

## Bước tiếp theo đề xuất
- W4 dùng GPTQ (FoldQuant có sẵn `compute_gptq_hessians`), thêm W4A8.
- Mixed precision: giữ layer 0–3 hoặc site `down` ở INT8 trong cấu hình 4 bit.
- Mở rộng sang vision tower và action expert (FoldQuant có `expert_fake_quant.py`).
- Thêm task 2–3.
