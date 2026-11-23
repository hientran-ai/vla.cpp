# SmolVLA trên vla.cpp: báo cáo tổng hợp

Cập nhật 2026-11-23. Checkpoint SmolVLA 3 task cho SO-101 (`hf-so101-left-arm-3tasks`). Máy RTX 3060 Laptop 6 GB, WSL2. **Chưa thử trên robot thật**, vì chưa có robot.

## Tóm tắt

| Cấu hình (flag robot) | Latency | Vision | Lệch tay so với bf16 | File |
|---|--:|--:|--:|--:|
| bf16 (binary gốc) | 75,8 ms | 47 ms | 0 | 815 MB |
| stock Q8_0 (robot đang dùng) | 75,8 ms | — | 0,116° | 657 MB |
| FQ W8A8 VLM + expert | 68,5 ms | 47 ms | 0,117° | 574 MB |
| + vision dùng kernel gộp có sẵn cùng flash attention | 59,5 ms | 33 ms | 0,112° | 574 MB |
| **+ vision W8A8 (FoldQuant)** | **51,8 ms** | **25 ms** | **0,144°** | **478 MB** |

- **Latency giảm 32% so với bf16, file nhỏ hơn 41%.** Độ lệch action vẫn nhỏ hơn nhiễu nền (0,97°) khoảng 7 lần.
- Async inference (mô phỏng) giảm thời gian robot đứng chờ từ 9–26% xuống 0,6%.
- **Cấu hình đề xuất thử trên robot:** FQ W8A8 + vision W8A8, chế độ async threshold 0,5. Đối chứng: Q8_0 sync-50.

Cách đo:
- File: MB = 10⁶ byte.
- Latency: `vla-bench`, 2 view 512×512, 48 token, `--flash-attn 1 --mm-prec default` (cờ của web console robot).
- Độ lệch: replay 20 frame thật (task 1, episode 0) qua `vla-server` bằng client LeRobot, so với action tham chiếu bf16, noise cố định.
- Laptop dao động khoảng ±2 ms giữa các đợt đo do nhiệt. Ba dòng đầu của bảng tóm tắt đo trên binary gốc (22/11); hai dòng cuối đo trên binary mới (23/11). Trên binary mới, bf16 chạy 67,2 ms, nên một phần chênh giữa dòng 3 và dòng 4 đến từ khác đợt đo, không chỉ từ kernel gộp.

## Tiến độ theo các task được giao

| # | Task | Trạng thái | Kết quả chính | Chi tiết |
|---|---|---|---|---|
| 1 | Latency SmolVLA: 3060 laptop so với desktop | **Xong** | Cấu hình nhanh nhất: laptop 91,5 ms, desktop 92,7 ms, ngang nhau. Cấu hình mặc định: laptop nhanh hơn 11% (chênh ở vision) | phụ lục G |
| 2 | Áp dụng FoldQuantVLA cho SmolVLA, đánh giá trên vla.cpp | **Xong**, mở rộng thêm vision | W8A8 VLM + expert: 0,117°, −10% latency. Thêm vision W8A8: 0,144°, −32% latency | phụ lục A, C |
| 3 | Đo lại cosine và hành vi robot thật | **Offline xong, robot chưa thử** | Bảng độ lệch ở trên. Web console đã có model `fq_w8a8`, replay khớp từng bit | phụ lục A (mục 6) |
| 4 | Thử async inference | **Mô phỏng xong, robot chưa thử** | Async 0,5: đứng chờ 0,6%, bước nhảy max khoảng 4° (sync: 9–15°) | phụ lục B, video |

Cosine giữa action chuẩn hóa luôn ở mức 0,9999 với mọi biến thể nên không phân biệt được. Mình dùng độ lệch theo độ của 5 khớp tay làm thước đo chính.

## Task 2: FoldQuant cho SmolVLA

### Phạm vi và cách làm

Cấu trúc SmolVLA: **vision encoder** SigLIP (12 lớp, mã hóa 2 ảnh camera 512×512) → **connector** (pixel shuffle + linear, chiếu sang không gian language model) → **language model** SmolLM2 (16 lớp) → **action expert** (16 lớp, flow matching ra chunk 50 action). Trong báo cáo, "VLM" ở các dòng FQ là phần language model; "vision" là vision encoder + connector.

- **Language model + action expert (224 site),** giống phạm vi FoldQuant gốc (FoldQuant gốc để vision encoder float):
  - SmoothQuant α = 0,4 gộp vào gamma của RMSNorm;
  - xoay Hadamard block 64;
  - activation INT8 động theo token;
  - GPTQ cho bản 4 bit, o/down giữ INT8.
- **Vision encoder + connector (73 site = 12 lớp × 6 phép chiếu + connector, mở rộng ngoài FoldQuant gốc):**
  - SmoothQuant gộp vào γ và β của LayerNorm cho q/k/v và fc1;
  - `ascale` chia lúc chạy cho fc2 (sau GELU) và connector (sau pixel shuffle);
  - xoay Hadamard 64, RTN INT8.
- **Runtime:** nối đường integer FoldQuant (`fq_act`/`fq_gemm`) vào `src/models/smolvla.cpp`. Model cũ (bf16, Q8_0) chạy trên binary mới cho kết quả giống từng bit.

### Kết quả các biến thể (flag robot)

| Biến thể | Lệch TB | Lệch max | Latency | Ghi chú |
|---|--:|--:|--:|---|
| stock Q8_0 | 0,116° | 0,76° | 75,8 ms | |
| FQ W8A8 VLM + expert | 0,117° | 0,70° | 68,5 ms | |
| FQ W4A8 VLM + expert (o/down 8) | 0,310° | 1,60° | 59,4 ms* | chạy trên GPU, xem mục "W4A8" |
| FQ W4A4 VLM + expert (o/down 8) | 1,31° | 5,97° | 67,5 ms | activation 4 bit là nguồn lỗi chính |
| **FQ W8A8 + vision W8A8** | **0,144°** | **0,97°** | **51,8 ms*** | đề xuất |
| FQ W4A8 + vision W8A8 | 0,373° | 1,78° | 51,7 ms* | file nhỏ nhất, 390 MB |

\* đo trên binary có vision gộp (xem mục dưới), nên không so trực tiếp với dòng 68,5 ms.

Nhận xét:
- **4 bit gần như không nhanh hơn 8 bit trên 3060.** GEMM của VLM (177 token) và expert (50 token) nhỏ, nên tốc độ bị giới hạn bởi chi phí launch và bước quantize activation, không phải băng thông đọc weight.
- **Vision W8A8 an toàn:** lệch tăng 0,03° so với vision float.
  - Không dùng SmoothQuant (RTN thô): lệch max 1,57°.
  - Có SmoothQuant cộng `ascale`: lệch max 0,97°.
  - Giữ float layer 0 hay connector không cải thiện rõ.

### Tối ưu vision không cần quantize

- **Profile vision (`vla-bench` 47 ms, trong đó GPU bận 44 ms):**
  - 41% là các phép lặt vặt (cộng bias, LayerNorm, GELU, đổi kiểu, copy);
  - 40% là GEMM;
  - 13% là attention.
- **vla.cpp đã có kernel gộp cho đúng các phép lặt vặt đó,** nhưng SmolVLA chỉ dùng khi tắt flash attention. Bật cả hai giúp vision từ 47 xuống 33 ms (−30%), độ lệch so với bf16 không tăng. Patch khoảng 10 dòng, có biến môi trường để tắt.

### Tối ưu kernel cho vision INT8

- GEMM INT8 ban đầu chỉ nhanh hơn cuBLAS bf16 khoảng 1,4 lần. Với M = 1024 và N = 768, tile 128×128 chỉ tạo 48 CTA cho 30 SM.
- Hai thay đổi giúp vision từ 30 xuống 25 ms:
  - GEMM ghi thẳng bố cục head cho flash attention (`fq_set_heads`);
  - đổi heuristic chọn tile cho GEMM có M ≥ 512 và N ≤ 1024.

### W4A8

- vla.cpp không có kernel CUDA cho W4A8, nên trước đây phải chạy CPU reference (khoảng 3,8 s mỗi request).
- **Cách làm:** khi nạp model, mã 4 bit được mở rộng thành INT8 rồi chạy kernel W8A8. Kết quả **giống từng bit** CPU reference, còn 58 ms mỗi request.
- Tốc độ và VRAM như W8A8. Chỉ file nhỏ hơn.
- Kernel W4A8 thật (đọc nibble trong kernel) chưa viết. Trên 3060 nó không thêm tốc độ; chỉ có ích cho máy thiếu VRAM hoặc băng thông.

## Task 4: Async inference (mô phỏng)

- **Cách mô phỏng:** robot giả phát lại episode đã ghi theo thời gian thực 30 fps. Dùng vòng lặp sync/async thật của `lerobot_vla_cpp.py` với `vla-server` thật.
- **Giới hạn:** đây là vòng hở. Kết quả nói về thời điểm và độ mượt của chuỗi lệnh, không nói về tỉ lệ thành công.

| Cấu hình | Round-trip | Đứng chờ | Bước max | Giật (Δ²) |
|---|--:|--:|--:|--:|
| Q8_0, sync-50 (hiện tại) | 179 ms | 10,2% | 15,4° | 0,588 |
| Q8_0, sync-10 | 104 ms | 26,1% | 11,2° | 0,568 |
| FQ + vision W8A8, client uint8, sync-50 | 128 ms | 8,2% | 5,6° | 0,534 |
| **FQ + vision W8A8, client uint8, async 0,5** | 107 ms | **0,6%** | **4,4°** | 0,472 |
| FQ + vision W8A8, client uint8, async 0,7 | 91 ms | 0,6% | 3,9° | **0,425** |

- **Async gần như xóa thời gian đứng chờ.** Trộn chunk mới vào phần đang chạy (`weighted_average`) giảm bước nhảy khi đổi chunk. `latest_only` (không trộn) giật hơn rõ.
- **Ở async, latency server gần như không còn ảnh hưởng,** vì nó nhỏ so với khoảng đệm hàng đợi (khoảng 830 ms ở threshold 0,5).
- **GPU laptop tự hạ xung khi rảnh:**

  | Nghỉ giữa hai lần gọi | 0 ms | 1,5 s |
  |---|--:|--:|
  | Latency trung bình | 55 ms | 115 ms |
  | p90 | 55 ms | 238 ms |

  Sync-50 nghỉ khoảng 1,5 s giữa hai lần hỏi, nên chịu ảnh hưởng nặng nhất. Đây thêm một lý do để dùng async.
- **Client gửi ảnh uint8** thay vì float32: −13 ms mỗi request (gói tin 6,3 → 1,6 MB), action lệch 0,12°. Server đã hỗ trợ; robot cần sửa client.

## Những chỗ vướng

| # | Vướng | Xử lý | Trạng thái |
|---|---|---|---|
| 1 | vla.cpp chưa nối FoldQuant cho SmolVLA (loader riêng) | Viết nhánh FoldQuant trong `smolvla.cpp` | Đã xử lý |
| 2 | Expert rộng 720, VLM 960: không đạt K, N chia hết cho 64 (định dạng file) và K chia hết cho 256 (kernel INT4) | Pad residual offline, chính xác về toán (720 → 768, 960 → 1024): gamma nhân √(D/P), eps nhân D/P, hàng ra của o/down bằng 0. Không sửa kernel chung | Đã xử lý |
| 3 | Không có kernel CUDA cho W4A8 | Mở rộng mã 4 bit sang INT8 lúc nạp, giống từng bit CPU reference | Đã có đường chạy GPU; kernel thật chưa viết |
| 4 | Định dạng file chưa có chỗ cho pad, độ rộng bit theo site của expert, site vision | Thêm khóa `smolvla.quant.llm_pad_to`, `action_pad_to`, `action_site_bits`, `vision_*` | Mở rộng riêng, nên đưa vào `docs/QUANTIZATION.md` |
| 5 | `scripts/foldquant_dequant.py` bỏ qua `site_bits` | Dùng `export_fq_gguf.py --deq-out` thay thế | Lỗi trong repo còn mở |
| 6 | `VLA_FQ_CHECK=1` crash ở request thứ 2 khi bật CUDA graph | Đặt `GGML_CUDA_DISABLE_GRAPHS=1` khi debug | Lỗi trong repo còn mở (chế độ debug) |
| 7 | Scale của `fq_act` (có norm gộp) lệch bit cuối so với CPU reference khi K = 960 | Không ảnh hưởng thực tế; khi pad lên 1024 thì không gặp nữa | Còn mở |
| 8 | **Kernel gộp không bit-exact với SmolVLA,** dù comment ghi "bit-identical" (tắt flash: lệch tới 0,88°) | Đã kiểm tra: tất định, lệch so với bf16 không tăng | Còn mở (comment sai hoặc lỗi kernel) |
| 9 | Kernel INT8 kém hiệu quả ở M lớn, N nhỏ trên 30 SM; heuristic tile tinh chỉnh cho Orin | Heuristic mới cho M ≥ 512 và N ≤ 1024 | Cần kiểm tra lại trên Orin trước khi đưa vào repo |
| 10 | `fq_act_norm` (gộp LayerNorm vào node quantize) chỉ nhận K từ 1024 đến 8192; vision có K = 768 | LayerNorm chạy riêng (khoảng 1 ms) | Còn mở |

## Giới hạn

- **Chưa thử trên robot.** Mọi số liệu là offline.
- Đánh giá độ chính xác chỉ trên 20 frame của task 1. Trên máy chỉ có episode 0–1 của task 1, chưa có dữ liệu task 2–3.
- Mô phỏng async là vòng hở, mỗi cấu hình chạy một lần.

## Việc tiếp theo

1. **Thử robot:** Q8_0 sync-50 (mốc), FQ W8A8 + vision W8A8 sync-50, rồi async 0,5 và 0,7. Mỗi cấu hình 3 task × khoảng 10 lần.
2. Đưa vào repo chính (chờ duyệt). Code đã đẩy lên nhánh `research/smolvla-fq-runtime` của fork: `64dd576` (FoldQuant VLM + expert) và `924e98a` (vision, W4A8 trên GPU, heuristic tile). Client gửi uint8 chưa sửa trong client robot.
3. Kernel W4A8 thật, nếu cần cho Jetson.

## Phụ lục (ngay bên dưới)

File đính kèm riêng: video `sim_sync_vs_async.mp4` (so sánh lệnh khớp tay sync-50 và async 0,5). Code ở nhánh `research/smolvla-fq-runtime` của fork (https://github.com/hientran-ai/vla.cpp/tree/research/smolvla-fq-runtime): commit `64dd576` (FoldQuant VLM + expert) và `924e98a` (vision gộp + flash, vision W8A8, W4A8 trên GPU, heuristic tile INT8).

| | Nội dung |
|---|---|
| A | FoldQuant VLM + expert: cách làm, kiểm tra, các vướng ban đầu (22/11) |
| B | Mô phỏng sync và async (22/11) |
| C | Vision W8A8, W4A8 trên GPU, client uint8, mô phỏng async lại (23/11) |
| D | Profile vision |
| E | Vision dùng kernel gộp cùng flash attention |
| F | Thời gian phía client |
| G | Task 1: benchmark latency 3060 laptop so với desktop (tiếng Anh, theo format docs/benchmark của repo) |


---

## Phụ lục A. Áp dụng FoldQuant cho SmolVLA trên runtime vla.cpp

> **Cập nhật 2026-11-23:** báo cáo này viết ngày 22/11, phạm vi VLM + action expert. Sau đó đã làm thêm: vision dùng kernel gộp cùng flash attention, vision W8A8, W4A8 chạy trên GPU (vướng #5), client gửi uint8. Kết quả tổng hợp ở phần chính của báo cáo; chi tiết ở phụ lục C.

**Tóm tắt:**
- Đã áp dụng FoldQuantVLA cho SmolVLA trên vla.cpp với phạm vi giống FoldQuant gốc: **VLM + action expert, tổng 224 site**. Vision và connector giữ float, để làm sau.
- **W8A8 toàn bộ:** lệch 0,117° so với bf16 (cùng flag robot), ngang Q8_0 stock (0,116°) và nhỏ hơn nhiễu nền (0,97°) khoảng 8 lần. Latency giảm từ 75,8 ms xuống **68,5 ms (−10%)** với flag robot, và **−19%** với flag mặc định.
- **W4A4 (GPTQ, o/down INT8):** chỉ nhanh hơn W8A8 thêm khoảng 1 ms nhưng lệch tăng lên 1,31°.
- **Biến thể đề xuất đem thử trên robot: W8A8 toàn bộ.**

Checkpoint `hf-so101-left-arm-3tasks` (bản dùng cho robot). Máy RTX 3060 Laptop 6 GB, WSL2, CUDA 13.3. Ngày 2026-11-22. Chưa thử trên robot.

### 1. Cách làm

| Bước | Việc | File |
|---|---|---|
| Đo | Replay 20 frame (task 1, episode 0, frame 0, 10, …, 190, noise seed 42) qua `vla-server` bằng client LeRobot thật (cùng đường với robot, không bật robot), so với bf16 | `eval_gguf.py` |
| SQ cho VLM | `compute_sq_scales_llm` của FoldQuantVLA, α = 0,4, calibrate trên 20 frame khác (5, 15, …, 195) | `calib_sq.py` |
| GPTQ cho VLM | `compute_gptq_hessians_llm` + `apply_sq_fold` + `apply_rot_fold` + `gptq_prepare`/`gptq_quant_codes` của FoldQuantVLA | `calib_gptq.py` |
| Expert | Cùng công thức LLM của FoldQuant (SQ fold vào gamma / hàng của `up`, Hadamard 64, GPTQ) trong hệ tọa độ đã pad 720 → 768 (mục 4). Một lượt calibrate qua 20 frame × 10 bước khử nhiễu | `calib_expert.py` |
| Ghi GGUF | Ghi thẳng ra GGUF FoldQuant theo `docs/QUANTIZATION.md`. `inspect_gguf_quant.py`: 224 site, 0 vi phạm | `export_fq_gguf.py` |
| Runtime | Thêm đường FoldQuant vào `src/models/smolvla.cpp` (`fq_act`/`fq_gemm`, RMSNorm gộp vào activation, residual gộp vào epilogue, pad residual). Build riêng ở worktree `~/projects/vla.cpp-fq`, nhánh `research/smolvla-fq-runtime`, `build-cuda-fq/`. `build-cuda/` của robot không bị đụng tới | chưa commit |

Phân bố độ rộng bit theo site:

| | W8A8 toàn bộ | W4A4 (GPTQ) |
|---|---|---|
| VLM q/k/v, gate/up | 8 | 4 |
| VLM o, down | 8 | 8 (selective INT8) |
| Expert q/k/v (self), q (cross), gate/up | 8 | 4 |
| Expert k/v (cross), o, down | 8 | 8 |

### 2. Kiểm tra tính đúng

| Kiểm tra | Kết quả |
|---|---|
| Model cũ (bf16, Q8_0) trên binary mới | **giống hệt từng bit** binary cũ, kiểm lại sau mỗi lần sửa |
| Fold SQ / gamma / Hadamard đúng | GGUF W8 dịch ngược về float chạy trên binary cũ: lệch 0,061°. Nếu fold sai thì phải lệch nhiều độ |
| Pad VLM 960 → 1024 không làm kém đi | có pad 0,107°, không pad 0,118° (so với bf16). Hai bản không khớp từng bit vì gamma lưu F32 thay vì bf16 và thứ tự cộng đổi khi K = 1024 |
| `VLA_FQ_CHECK=1` (CPU reference tính lại từng node GPU) | mọi `fq_gemm` khớp. Riêng `fq_act` có norm gộp ở K = 960 lệch bit cuối của scale (mục 5) |
| Phục vụ 20 request liên tục, có CUDA graph | không lỗi với mọi biến thể chạy trên GPU |

### 3. Kết quả

#### Độ chính xác: lệch so với bf16, cùng flag robot (`--flash-attn 1 --mm-prec default`)

| Biến thể | Lệch TB 5 khớp | Lệch max | Gripper (0–100) |
|---|--:|--:|--:|
| stock Q8_0 (robot đang dùng) | 0,116° | 0,76° | 0,061 |
| **FQ W8A8 toàn bộ (VLM + expert)** | **0,117°** | 0,70° | 0,058 |
| FQ W4A4 toàn bộ (GPTQ, o/down INT8) | 1,310° | 6,05° | 0,517 |

Với flag mặc định (mốc bf16 mặc định), lệch theo từng khớp:

| Biến thể | pan | lift | elbow | wflex | wroll | grip | TB | max |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| FQ W8A8, chỉ VLM | 0,094 | 0,131 | 0,150 | 0,130 | 0,085 | 0,044 | 0,118 | 0,70 |
| FQ W8A8 toàn bộ | | | | | | 0,052 | 0,120 | 1,05 |
| FQ W4A8 GPTQ, chỉ VLM | | | | | | 0,115 | 0,303 | 1,57 |
| FQ W4A4 GPTQ, chỉ VLM | | | | | | 0,427 | 1,242 | 6,95 |
| FQ W4A4 GPTQ toàn bộ | | | | | | 0,655 | 1,232 | 7,19 |
| stock Q8_0 | 0,076 | 0,088 | 0,101 | 0,114 | 0,108 | 0,048 | 0,098 | 0,59 |
| stock Q4_0 | 1,027 | 0,544 | 0,836 | 1,139 | 1,725 | 0,844 | 1,054 | 2,83 |

Thang tham chiếu:
- **Nhiễu nền** (chỉ đổi seed noise): 0,97°.
- Robot đi trung bình 0,37° giữa hai bước liền nhau trong chunk.
- Bản thân việc đổi flag (bf16 nhanh so với bf16 mặc định) đã lệch 0,033°.

Nhận xét:
- **GPTQ là bắt buộc ở 4 bit.** Với W4 trên VLM, chỉ tính lỗi weight: RTN 1,51° → GPTQ 0,305°.
- **Activation 4 bit là nguồn lỗi chính.** W4A8 0,30° nhưng W4A4 1,24°, khớp với bước khoanh vùng trước đó.
- **Quantize thêm expert gần như không thêm lỗi** (VLM 0,118° → toàn bộ 0,120°).

#### Tốc độ (`vla-bench`, 2 view 512×512, 48 token, 3 warmup + 20 rep)

| Biến thể | flag mặc định | flag robot | File (MiB) |
|---|--:|--:|--:|
| bf16 | 102,4 ms | 75,8 ms | 778 MB |
| stock Q8_0 | 98,0 ms | 75,8 ms | 627 MB |
| **FQ W8A8 toàn bộ** | **82,8 ms (−19%)** | **68,5 ms (−10%)** | 550 MB |
| FQ W4A4 toàn bộ | 81,1 ms (−21%) | 67,5 ms (−11%) | 465 MB |

Tách theo phần (flag robot; đo lại với `--num-steps 1` và `10`):

| Phần | bf16 | FQ W8A8 toàn bộ | FQ W4A4 toàn bộ |
|---|--:|--:|--:|
| Vision (float) | 44,4 ms | 44,9 ms | 45,0 ms |
| VLM prefix | 7,1 ms | 5,4 ms | 5,1 ms |
| Action expert, 10 bước | 24,3 ms (2,43/bước) | 18,2 ms (1,82/bước) | 17,4 ms (1,74/bước) |

- Phần đã quantize nhanh hơn khoảng 25%: VLM + expert từ 31,4 ms xuống 23,6 ms.
- 4 bit gần như không nhanh hơn 8 bit. Lý do: GEMM của SmolVLA nhỏ (177 token cho prefix, 50 token cho expert) nên bị giới hạn bởi chi phí launch và node `fq_act`, không phải bởi băng thông đọc weight.
- **Vision (khoảng 65% còn lại) là chỗ tiếp theo cần quantize để tăng tốc.**

### 4. Các chỗ bị vướng và cách đã xử lý

| # | Vướng | Nguyên nhân | Cách xử lý | Trạng thái |
|---|---|---|---|---|
| 1 | vla.cpp chưa hỗ trợ FoldQuant cho SmolVLA | `docs/QUANTIZATION.md`: "pi0, SmolVLA and Evo-1 are not wired". SmolVLA dùng loader riêng, không dùng `WeightLoader` mà `fq_declare_linear` cần | Viết nhánh FoldQuant trong `smolvla.cpp`: tạo `FqLinear` và điền spec giống `fill_specs()`. Site float đi đường cũ | Đã xử lý |
| 2 | **Action expert không vào được định dạng file**: 96/112 site không có K, N chia hết cho 64 | Expert rộng 720 | **Pad offline 720 → 768, chính xác về toán học:** thêm kênh 0 vào residual; gamma nhân √(D/P); runtime nhân eps của norm gộp với D/P; o/down có hàng đầu ra bằng 0 nên các kênh pad luôn bằng 0. GPTQ làm luôn trong hệ tọa độ đã pad. Không sửa kernel dùng chung | Đã xử lý |
| 3 | **W4 trên VLM không có kernel CUDA**, rơi về CPU reference (khoảng 1 s/lần) và crash khi bật CUDA graph | Kernel mma INT4 cần K chia hết cho 256 (INT8 cần 128). K = 960 không đạt. W8 chạy được nhờ đường wmma dự phòng | **Pad VLM 960 → 1024**, cùng phép biến đổi như #2. Vì 960 = 15 × 64 nên chỉ thêm một block 0, các codes GPTQ dùng lại nguyên vẹn | Đã xử lý |
| 4 | Một số site vẫn không chạy được 4 bit sau khi pad | o có K = 960 (15 head × 64), k/v cross có K = 320: không chia hết cho 256 | Giữ INT8 cho các site này, giống "Selective INT8" của FoldQuant (o/down INT8) | Đã xử lý (thiết kế) |
| 5 | **W4A8 không có kernel CUDA** cho bất kỳ shape nào | Kernel mma chỉ có W8A8 và W4A4 | Chỉ đo được độ chính xác qua CPU reference (`GGML_CUDA_DISABLE_GRAPHS=1`): VLM W4A8 0,30°, chính xác nhất trong các bản 4 bit. **Cập nhật 23/11:** mã 4 bit được mở rộng sang INT8 lúc nạp và chạy kernel W8A8. Giống từng bit CPU reference, 3,8 s → 58 ms mỗi request. W4A8 VLM + expert: 0,310° | Có đường chạy GPU; kernel W4A8 thật chưa viết |
| 6 | Định dạng file không có chỗ cho pad và độ rộng bit theo site của expert | `docs/QUANTIZATION.md` chỉ có `site_bits` cho LLM, và không có khái niệm pad | Thêm khóa riêng của SmolVLA: `smolvla.quant.llm_pad_to`, `action_pad_to`, `action_site_bits`. Runtime đọc độ rộng bit của expert từ shape | Đã xử lý (mở rộng riêng, nên đưa vào docs) |
| 7 | `scripts/foldquant_dequant.py` giải mã sai file có `site_bits` | Công cụ dùng độ rộng bit của cả module cho mọi site | Thêm `export_fq_gguf.py --deq-out` (đã kiểm tra khớp từng bit với công cụ của repo trên file W8) | Đã vòng qua; lỗi trong repo vẫn còn |
| 8 | `VLA_FQ_CHECK=1` crash ở request thứ hai | Phần tự kiểm tra đồng bộ GPU bên trong CUDA graph capture. `VLA_FQ_CPU_REF` tự tắt graph, còn `VLA_FQ_CHECK` thì không | Chỉ chạy CHECK cho request đầu, hoặc đặt `GGML_CUDA_DISABLE_GRAPHS=1` | Còn mở (chế độ debug, lỗi của repo) |
| 9 | `fq_act` có norm gộp ở K = 960: scale theo token của kernel CUDA lệch bit cuối so với CPU reference | 15 chunk 64 phần tử, ít hơn 32 lane, nên thứ tự cộng tổng bình phương khác nhau. GR00T và π0.5 không có shape này | Không ảnh hưởng thực tế: mã INT8 và mọi GEMM đều khớp. Khi pad lên 1024 (16 chunk) thì không gặp nữa | Còn mở (báo người viết kernel) |
| 10 | Lỗi của chính mình khi pad: q (N = 960) và o (K = 960) bị pad nhầm | Ban đầu pad theo điều kiện "kích thước = 960" | Pad theo vai trò: q/k/v/gate/up pad phía K, o/down pad phía N. `inspect_gguf_quant.py` không phát hiện được lỗi này; runtime báo lỗi shape | Đã sửa |

### 5. Giới hạn của đánh giá

- Mới đo **offline trên 20 frame của một episode** (task 1). Frame calibrate xen kẽ với frame eval trong cùng episode. Chưa có task 2 và 3.
- **Chưa thử trên robot.** Bước tiếp theo: dry-run (camera và khớp thật, không bật motor), sau đó chạy trial so FQ W8A8 toàn bộ với Q8_0.
- Latency dao động khoảng ±5 ms theo nhiệt độ và trạng thái nguồn của laptop. Các so sánh trong cùng một bảng đều chạy trong cùng một đợt.

### 6. Chuẩn bị thử trên robot (đã xong, chưa chạy với phần cứng)

- Web console (`vla.cpp-official/tools/so101-web`) có thêm model **`fq_w8a8`**: file `models/gguf/smolvla-3tasks-fq-w8a8-full.gguf`, chạy bằng server của `build-cuda-fq`. Các model cũ vẫn dùng `build-cuda`. Metadata của mỗi trial ghi thêm `server_bin`.
- Đã kiểm tra qua console khi chưa cắm phần cứng:
  - warmup và replay 20 frame của `fq_w8a8` khớp tuyệt đối với reference (`ref_max_diff` 0,0), round-trip p50 khoảng 93 ms;
  - `q8_0` vẫn khớp reference cũ (0,0).
- Code: commit local `64dd576` trên nhánh `research/smolvla-fq-runtime` (worktree `~/projects/vla.cpp-fq`), đã push lên fork ngày 23/11.

### 7. Hướng tiếp theo (trạng thái 23/11)

1. Robot: FQ W8A8 so với Q8_0, 3 task, dry-run trước. **Chưa làm, vì chưa có robot.**
2. Vision: **đã làm.** Kernel gộp cùng flash cho vision 47 → 33 ms; vision W8A8 xuống 25 ms, lệch 0,144°. Xem phụ lục C.
3. W4A8: **có đường chạy GPU** (mở rộng sang INT8). Kernel thật chưa viết.
4. Đưa SmolVLA vào `docs/QUANTIZATION.md` và bảng `FAMILIES` của converter; báo các vướng #7–#9: chưa làm.

Số liệu thô: `results/runtime_eval/` (`table.md`, `bench.txt`, `bench_full.txt`, log server/client từng lần chạy).


---

## Phụ lục B. Sync và async inference cho SmolVLA trên SO-101: mô phỏng offline

> **Cập nhật 2026-11-23:** đã chạy lại mô phỏng với server mới (vision gộp, vision W8A8) và client gửi ảnh uint8. Đã có video so sánh (video đính kèm). Phát hiện thêm: GPU laptop tự hạ xung khi rảnh, nên sync-50 (nghỉ khoảng 1,5 s giữa hai lần hỏi) chịu latency 115 ms trung bình, p90 238 ms, so với 55 ms khi chạy liên tục. Số liệu mới ở phụ lục C (mục C3) và phần chính của báo cáo.

**Tóm tắt:** Chưa có robot nên mình dựng một robot giả: phát lại episode đã ghi theo thời gian thực 30 fps, rồi chạy vòng lặp sync/async thật của `lerobot_vla_cpp.py` với `vla-server` thật. So với sync:
- **Async (threshold 0,5–0,7, `weighted_average`) gần như không bao giờ bắt robot đứng chờ:** 0,6% số tick, so với 9–26% ở sync.
- **Ít giật hơn:** đạo hàm bậc hai giảm khoảng 20–25%, bước nhảy lớn nhất từ 9–15° xuống khoảng 4°.
- **Bám demo sát hơn:** lệch 1,2° so với 1,4–2,0°.

FoldQuant W8A8 giảm latency khoảng 8% và giảm số tick đứng chờ ở chế độ sync. Ở chế độ async, hai model cho kết quả như nhau, vì latency đã nhỏ hơn nhiều so với khoảng đệm của hàng đợi.

**Đề xuất cho lần thử robot đầu tiên: async, threshold 0,5, `weighted_average`, model `fq_w8a8`.** Đối chứng: sync-50 (cấu hình mặc định hiện tại) trên cùng model.

Ngày 2026-11-22, RTX 3060 Laptop, WSL2. Script: `~/so101-work/async_sim.py`; số liệu: `~/so101-work/results/async_sim.json`; chuỗi lệnh từng lần chạy: `results/cmd-*.npz`.

### Cách mô phỏng

- **Robot giả:** 570 frame đầu (19 s) của episode 0, task 1 ("Take the red cube out of the steel pot..."), 2 camera ở kích thước gốc 360×640. `get_observation()` trả frame ứng với thời gian thực đã trôi qua; `send_action()` ghi lại lệnh và thời điểm.
- **Vòng lặp:** chép đúng `_sync_loop_body` và `_async_loop` của `lerobot_vla_cpp.py`, dùng `VlaCppClient` / `AsyncVlaCppClient` thật (không sửa). Client tiền xử lý ảnh như lúc chạy robot. Noise cố định (seed 42).
- **Server:** dùng cờ của web console (`--flash-attn 1 --mm-prec default`), chạy trên cổng riêng 15566.
  - `q8_0`: `build-cuda`;
  - `fq_w8a8`: `build-cuda-fq`, FoldQuant W8A8 cho VLM + expert.
- **Mỗi lần chạy 18 s,** bỏ 1 s đầu. Chuỗi lệnh được lấy mẫu lại trên lưới 30 Hz: slot nào không có lệnh mới thì coi là robot giữ nguyên vị trí.

**Giới hạn:** đây là vòng hở. Frame đã ghi không phản ứng theo lệnh, nên kết quả chỉ nói về thời điểm và độ mượt của chuỗi lệnh, **không nói về tỉ lệ thành công**. Mỗi cấu hình chỉ chạy một lần.

### Kết quả

| Model | Chế độ | Đứng chờ | Số query | Round-trip | Tuổi obs | Giật (Δ², °) | Bước p99 / max (°) | Lệch demo (°) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| q8_0 | sync-50 | 10,2% | 10 | 179 ms | 982 ms | 0,588 | 3,37 / **15,36** | 1,96 |
| q8_0 | sync-10 | **26,1%** | 45 | 104 ms | 227 ms | 0,568 | **6,02** / 11,24 | 1,44 |
| q8_0 | async th 0,3 | 0,6% | 16 | 118 ms | 695 ms | 0,524 | 3,08 / 6,26 | 1,39 |
| q8_0 | async th 0,5 | 0,6% | 23 | 122 ms | 527 ms | 0,464 | 2,78 / 4,04 | **1,16** |
| q8_0 | async th 0,7 | 0,6% | 39 | 98 ms | 326 ms | **0,436** | 2,87 / 5,97 | 1,20 |
| q8_0 | async th 0,5, `latest_only` | 0,6% | 23 | 116 ms | 515 ms | 0,538 | 3,21 / 6,19 | 1,31 |
| fq_w8a8 | sync-50 | 9,0% | 11 | 164 ms | 955 ms | 0,563 | 3,23 / 8,69 | 1,53 |
| fq_w8a8 | sync-10 | 23,5% | 46 | 96 ms | 219 ms | 0,610 | 6,25 / 8,51 | 1,42 |
| fq_w8a8 | async th 0,3 | 0,6% | 16 | 118 ms | 694 ms | 0,528 | 2,83 / 4,59 | 1,37 |
| **fq_w8a8** | **async th 0,5** | 0,6% | 23 | 100 ms | 500 ms | 0,464 | **2,70 / 3,88** | 1,18 |
| fq_w8a8 | async th 0,7 | 0,6% | 39 | 97 ms | 326 ms | **0,427** | 2,84 / 6,06 | 1,20 |
| fq_w8a8 | async th 0,5, `latest_only` | 0,6% | 23 | 119 ms | 516 ms | 0,550 | 3,19 / 4,74 | 1,33 |

Định nghĩa các cột:
- **Đứng chờ:** % slot 30 Hz không có lệnh mới.
- **Tuổi obs:** từ lúc chụp observation tới lúc lệnh dựa trên nó được thực thi, tính trung bình.
- **Giật:** trung bình |Δ²| của 5 khớp tay.
- **Bước:** |Δ| lớn nhất giữa hai tick liền nhau.
- **Lệch demo:** |lệnh − action trong demo tại cùng frame|.
- **Round-trip:** tính cả tiền xử lý ảnh 360×640 và ZeroMQ, cao hơn thời gian server tính (khoảng 70–75 ms).

### Nhận xét

1. **Sync làm robot đứng.**
   - sync-50 dừng khoảng 5 tick (khoảng 170 ms) mỗi 50 tick, rồi nhảy sang chunk mới. Lần nhảy lớn nhất 9–15°.
   - sync-10 lấy observation mới hơn nhưng dừng tới 23–26% thời gian, và bước nhảy p99 tăng gấp đôi (khoảng 6°).
   - Kết quả này khớp với ghi chú trong console (ngày 18/11): "nhảy 2,6–4,5 lần bước bình thường mỗi lần đổi chunk".
2. **Async xóa gần hết thời gian đứng chờ.** 0,6% còn lại là lúc chờ chunk đầu tiên.
   - Chunk mới được trộn vào phần đang chạy (0,3 cũ + 0,7 mới), nên bước nhảy lớn nhất chỉ còn khoảng 4° ở threshold 0,5.
   - `latest_only` (không trộn) giật hơn rõ (0,54–0,55 so với 0,46). Nên giữ `weighted_average`.
3. **Threshold là đánh đổi giữa độ mới của observation và tải GPU.**
   - 0,7: obs mới nhất (326 ms) và ít giật nhất, nhưng gửi query nhiều gấp 1,7 lần so với 0,5 (39 so với 23 trong 18 s).
   - 0,3: obs cũ hơn (khoảng 700 ms) và bám demo kém hơn.
   - Điều kiện để không bị cạn hàng đợi là threshold > latency × fps / 50 ≈ 0,06. Cả ba mức đều thỏa dư.
4. **FoldQuant W8A8 so với Q8_0.**
   - Ở sync: latency giảm khoảng 8% (164 so với 179 ms, 96 so với 104 ms), thời gian đứng chờ giảm tương ứng (9,0% so với 10,2%; 23,5% so với 26,1%).
   - Ở async: hai model gần như bằng nhau, vì latency của cả hai đã nhỏ so với khoảng đệm (25 action, khoảng 830 ms ở threshold 0,5).
   - Lợi ích tốc độ của FoldQuant sẽ rõ hơn khi n_action_steps nhỏ, khi chạy trên máy yếu hơn (Jetson), hoặc khi quantize thêm vision.

### Đề xuất cho buổi thử robot

| Thứ tự | Model | Chế độ | Mục đích |
|---|---|---|---|
| 1 | fq_w8a8 | sync-50 | mốc trên robot, so với Q8_0 cùng chế độ (đánh giá quantize) |
| 2 | q8_0 | sync-50 | mốc hiện tại |
| 3 | fq_w8a8 | async th 0,5, `weighted_average` | đánh giá async |
| 4 | fq_w8a8 | async th 0,7, `weighted_average` | nếu (3) vẫn còn chậm phản ứng |

Mỗi cấu hình 3 task × khoảng 10 lần, giữ nguyên `max_rel`. Ghi tỉ lệ thành công, thời gian hoàn thành, và nhận xét về giật hoặc dừng. Web console đã có sẵn chế độ async (`async_trial.py`) với các threshold 0,3/0,5/0,7 và các hàm trộn ở trên.

### Những gì chưa làm được khi không có robot

- **Tỉ lệ thành công:** vòng hở không đo được.
- **Ảnh hưởng của `max_relative_target`** (giới hạn bước của LeRobot): trên robot thật, bước giới hạn này sẽ cắt bớt các bước nhảy lớn ở sync. Mô phỏng không có giới hạn này.
- **Độ trễ thật của camera và servo:** không có trong mô phỏng.


---

## Phụ lục C. SmolVLA trên vla.cpp: async, client uint8, vision W8A8, W4A8 trên GPU

Ngày 2026-11-23. RTX 3060 Laptop (WSL2). Làm hoàn toàn ngoài repo: mã nguồn copy từ worktree `vla.cpp-fq` sang `~/so101-work/vla.cpp-vision/` (không có `.git`), build ở `build/`. Không sửa repo nào, không đụng `build-cuda` hay `build-cuda-fq`, không commit.

### Tóm tắt

| Cấu hình | Latency server (flag robot) | Vision | Lệch tay so với bf16 (TB / max) | File |
|---|--:|--:|--:|--:|
| bf16 (binary mới) | 67,2 ms | 33,3 ms | 0,028° / 0,26° | 815 MB |
| FQ W8A8 VLM + expert, vision float | 59,5 ms | 33,0 ms | 0,112° / 0,92° | 574 MB |
| **FQ W8A8 + vision W8A8** | **51,8 ms** | **25,3 ms** | **0,144° / 0,97°** | **478 MB** |
| FQ W4A8 VLM + expert (o/down INT8), vision float | 59,4 ms | 32,9 ms | 0,310° / 1,60° | 486 MB |
| FQ W4A8 + vision W8A8 | 51,7 ms | 25,5 ms | 0,373° / 1,78° | 390 MB |
| FQ W4A4 (cũ) | 58,2 ms | 33,1 ms | 1,31° / 5,97° (đo hôm 22/11) | 486 MB |

Mốc so sánh: bf16 ban đầu trên binary cũ là 75,8 ms. Nhiễu nền khi đổi seed là 0,97°.

- **Đề xuất cho robot: FQ W8A8 + vision W8A8** (`~/so101-work/vision/smolvla-fq-w8a8-full-vit-sq.gguf`). So với bf16 ban đầu: −32% latency, file nhỏ hơn 41%, lệch 0,144°.
- **W4A8 chỉ có lợi về dung lượng.** Trên 3060 nó không nhanh hơn W8A8 mà lệch gấp đôi.

Latency đo bằng `vla-bench`, 2 view 512×512, 48 token, 20 rep, `--flash-attn 1 --mm-prec default`. Độ lệch đo bằng `eval_gguf.py` (20 frame task 1, so với action tham chiếu bf16) qua `vla-server` mới. Laptop dao động khoảng ±1–2 ms giữa các lần đo do nhiệt.

### C3. Mô phỏng async với server mới

Script `async_sim.py` (robot giả vòng hở), 18 s mỗi lần chạy, chỉ một lần mỗi cấu hình. Số liệu ở `results/async_sim_*.json`.

| Model / client | Chế độ | Round-trip | Đứng chờ | Bước max | Giật |
|---|---|--:|--:|--:|--:|
| q8_0 (22/11) | sync-50 | 179 ms | 10,2% | 15,4° | 0,588 |
| fq_w8a8 (22/11) | sync-50 | 164 ms | 9,0% | 8,7° | 0,563 |
| fq + vision float gộp | sync-50 | 165 ms | 9,6% | 12,2° | 0,593 |
| fq + vision float gộp, uint8 | sync-50 | 139 ms | 8,8% | 9,0° | 0,554 |
| **fq + vision W8A8, uint8** | sync-50 | **128 ms** | **8,2%** | **5,6°** | 0,534 |
| fq + vision W8A8, uint8 | async 0,5 | 107 ms | 0,6% | 4,4° | 0,472 |
| fq + vision W8A8, uint8 | async 0,7 | 91 ms | 0,6% | 3,9° | 0,425 |

Nhận xét:
- Ở sync, round-trip giảm từ 179 xuống 128 ms và thời gian đứng chờ giảm từ 10,2% xuống 8,2%. Phần lớn round-trip ở sync không phải do server.
- Ở async, cả hai cách đều gần như không đứng chờ. Latency thấp hơn chỉ giúp obs mới hơn một chút.

**Phát hiện: GPU laptop hạ xung khi rảnh.** Đo bằng `vla-bench --gap-ms`, latency tăng theo khoảng nghỉ giữa hai lần gọi:

| Nghỉ giữa hai lần gọi | 0 ms | 300 ms | 800 ms | 1500 ms |
|---|--:|--:|--:|--:|
| Trung bình | 55 ms | 61 ms | 93 ms | 115 ms |
| p90 | 55 ms | 67 ms | 171 ms | 238 ms |

- Sync-50 nghỉ khoảng 1,5 s giữa hai lần hỏi, nên chịu nặng nhất. Đây là lý do round-trip ở sync-50 (128–179 ms) cao hơn nhiều so với latency đo liên tục.
- Cách xử lý không cần đổi model:
  - dùng async với threshold cao hơn (hỏi thường xuyên hơn);
  - hoặc khóa xung GPU trên Windows (`nvidia-smi -lgc`, cần quyền admin, chưa thử).

### C5. Client gửi ảnh uint8

- Server đã hỗ trợ `RGB_U8`. Client chỉ cần làm tròn ảnh đã resize về uint8 trước khi gửi (`U8Client` trong `async_sim.py`).
- Đo riêng (phụ lục F): round-trip 92,7 → 79,5 ms (−13 ms), gói tin 6,3 → 1,6 MB, action lệch 0,12° so với gửi float32.
- Trong mô phỏng sync-50: round-trip 165 → 139 ms.
- Muốn robot dùng thì phải sửa client trong repo `vla.cpp-official` (`lerobot/vla_cpp/client.py`). Chưa làm.

### C4. Quantize vision W8A8 (FoldQuant)

#### Cách làm

- **73 site:** q, k, v, o, fc1, fc2 × 12 layer, cộng connector. LayerNorm, GELU, attention, patch embedding và residual giữ float.
- **Calibration** (`vision/calib_vision.py`): 40 frame (30 frame episode 1, cộng 10 frame episode 0 từ frame 300 trở đi, không trùng frame đánh giá). Chạy PyTorch trên CPU, lấy amax từng kênh.
- **Biến đổi từng site** (`vision/export_vision_fq.py`):
  - qkv, fc1: SmoothQuant (α = 0,4) gộp vào γ và β của LayerNorm;
  - fc2 (sau GELU) và connector (sau pixel shuffle): `ascale` chia lúc chạy (α = 0,5);
  - o: chỉ xoay;
  - mọi site: xoay Hadamard 64 rồi RTN INT8 theo hàng (sai số weight khoảng 0,8%).
- **Runtime** (`smolvla.cpp`, bản copy):
  - loader đọc site vision I8 cùng `.ascale`;
  - hàm `build_siglip_layer_fq`: LayerNorm gộp chạy float, một node quantize activation dùng chung cho q/k/v;
  - GEMM ghi thẳng bố cục head cho flash attention (`fq_set_heads`);
  - residual gộp vào epilogue của o và fc2;
  - GELU gộp vào node quantize activation của fc2 (`fq_act_glu`);
  - connector dùng `fq_linear`;
  - layer nào không có site INT8 thì chạy đường float (để quét độ nhạy).

#### Kết quả

| Biến thể | Lệch TB | Lệch max | Gripper | Vision |
|---|--:|--:|--:|--:|
| Vision float | 0,112° | 0,92° | 0,045 | 33 ms |
| W8A8 RTN, không SmoothQuant | 0,151° | 1,57° | 0,074 | |
| **W8A8 + SmoothQuant + ascale** | **0,144°** | **0,97°** | 0,048 | **25,3 ms** |
| Như trên, layer 0 giữ float | 0,132° | 1,49° | 0,054 | 25,9 ms |
| Như trên, connector giữ float | 0,134° | 1,02° | 0,048 | 25,9 ms |

- SmoothQuant cộng `ascale` kéo lệch max từ 1,57° về 0,97°, gripper từ 0,074 về 0,048.
- So với vision float, lệch trung bình tăng 0,03°, đạt tiêu chí đặt ra trước khi làm (≤ 0,05°).
- Giữ float layer 0 hay connector không cải thiện rõ: chênh lệch nằm trong mức nhiễu khi đo 20 frame. Vì vậy quantize toàn bộ.
- Outlier nặng nhất trong calibration: fc2 của L5 (max/mean 19,7), fc2 của L11 (12,6), fc1 của L0 (12,4), qkv của L0 (9,3). Khớp với bước khoanh vùng hôm 21/11.

#### Tốc độ và các bước tối ưu

| Bước | Vision |
|---|--:|
| Float, kernel gộp + flash (bước trước) | 32,6 ms |
| INT8 lần đầu (RTN, `to_heads` copy) | 30,1 ms |
| + GEMM ghi thẳng bố cục head (`fq_set_heads`) | 27,4 ms |
| + chọn tile 128×64 cho GEMM N ≤ 1024 khi M ≥ 512 | **25,3–25,8 ms** |

- GEMM INT8 (`gemm_mma_kernel`) chỉ nhanh hơn cuBLAS bf16 khoảng 1,4 lần (11,7 so với 16,8 ms), thấp hơn mức lý thuyết 2–4 lần.
- Nguyên nhân chính: với M = 1024 token mỗi ảnh và N = 768, tile 128×128 chỉ tạo 48 CTA cho 30 SM (1,6 wave).
- Đổi heuristic (`fq_gemm_mma.cu`): GEMM có M ≥ 512 và N ≤ 1024 dùng variant 9 (128×64, 2 stage), có thể ghi đè bằng `VLA_FQ_MMA_BIG_NARROW`. VLM và expert (M < 512) không bị ảnh hưởng.

### C6. W4A8 trên GPU

- Trước đây W4A8 không có kernel CUDA, phải chạy CPU reference (khoảng 3,8 s mỗi request, phải tắt CUDA graph).
- **Cách làm:** khi nạp model, mã 4 bit được mở rộng thành INT8 (giá trị trong [−7, 7]) và site chạy kernel W8A8. Tích vô hướng nguyên và các scale giống hệt W4A8, nên kết quả chính xác về toán học.
- **Kiểm tra** (`CMP_SET=w4a8 compare_servers.py`, 30 request thật): **giống từng bit** với CPU reference W4A8, 3842 → 58 ms mỗi request. `VLA_W4A8_CPUREF=1` để quay về CPU reference.
- **Đánh đổi:** file vẫn là 4 bit (486 MB, so với 574 MB của W8A8), nhưng VRAM và tốc độ như W8A8. Một kernel W4A8 thật (đọc nibble trong kernel) chỉ giảm băng thông đọc weight. Trên 3060 với SmolVLA, GEMM không bị giới hạn bởi băng thông (W4A4 cũng không nhanh hơn W8A8), nên kernel thật gần như không thêm tốc độ. Nó chỉ đáng viết cho máy thiếu VRAM hoặc băng thông như Jetson.
- **Độ chính xác:** W4A8 lệch 0,310° (max 1,60°), khớp với số đo bằng CPU reference hôm 22/11 (0,303°, khi đó chỉ VLM).

### Những chỗ vướng (ghi lại)

1. **Kernel gộp không bit-exact với SmolVLA**, dù comment trong code ghi "bit-identical". Tắt flash: `VLA_FUSED_OPS=0/1` lệch tới 0,88°. Bật flash: đường gộp mới so với đường cũ lệch tới 1,84° ở vài action. Cả hai đều tất định, và độ lệch so với bf16 không tăng.
2. **INT8 GEMM kém hiệu quả ở M lớn, N nhỏ.** Heuristic chọn tile được tinh chỉnh trên Orin; trên 3060 (30 SM) cần tile nhỏ hơn. Đã sửa bằng heuristic mới. Đây là thay đổi trong kernel dùng chung, cần kiểm tra lại trên Orin trước khi đưa vào repo.
3. **`fq_act_norm` (gộp LayerNorm vào node quantize) chỉ nhận K từ 1024 đến 8192.** Vision có K = 768 nên LayerNorm chạy riêng (khoảng 1 ms).
4. **Dữ liệu calibration hạn chế:** trên máy chỉ có episode 0–1 của task 1 (không có task 2–3). Chưa đánh giá trên task 2–3.
5. **GPU laptop hạ xung khi rảnh** (mục C3). Latency thực trên robot ở sync cao hơn số bench.
6. **W4A8 chưa có kernel thật.** Đường mở rộng sang INT8 đúng về toán nhưng không tiết kiệm VRAM.

### File

| Nội dung | Đường dẫn |
|---|---|
| Patch runtime (so với worktree `vla.cpp-fq`) | Đã commit thành `924e98a` trên nhánh `research/smolvla-fq-runtime` (`smolvla.cpp`, `fq_gemm_mma.cu`) |
| Calibration và export vision | `vision/calib_vision.py`, `vision/export_vision_fq.py`, `vision/calib_vision.{npz,json}` |
| GGUF đề xuất | `vision/smolvla-fq-w8a8-full-vit-sq.gguf` |
| GGUF W4A8 | `w4a8/smolvla-fq-w4a8g-od8-full{,-vit-sq}.gguf` |
| Binary | `vla.cpp-vision/build/vla-server`, `vla-bench` |
| Bảng độ chính xác | `results/runtime_eval/table.md` |
| Mô phỏng async | `results/async_sim_fusedfa.json`, `results/async_sim_vitsq_u8.json` |
| Profile | `profile/*.nsys-rep`, `profile/vision_profile.md`, `profile/vision_fused_fa.md`, phụ lục F |

### Việc tiếp theo cần duyệt

- Thêm model `fq_w8a8_vitsq` vào web console. Phải sửa `config.py` trong repo, trỏ tới binary và GGUF ở `~/so101-work`.
- Client gửi uint8 cho robot: phải sửa `client.py` trong repo.
- Thử trên robot: so fq_w8a8_vitsq với q8_0 ở sync-50, rồi async 0,5.
- Đưa patch vào repo hay không, chờ mentor. Heuristic tile cần kiểm tra trên Orin.


---

## Phụ lục D. Profile vision encoder SmolVLA (RTX 3060 Laptop)

Ngày 2026-11-23. Binary `vla.cpp-fq/build-cuda-fq/vla-bench` (không sửa, không build lại), model `smolvla-3tasks-fq-w8a8-full.gguf` (vision float). 2 view 512×512, 48 token, `nsys profile --cuda-graph-trace=node`, 3 warmup + 10 rep. File: `~/so101-work/profile/*.nsys-rep`, `*.sqlite`.

### Kết quả vla-bench

| Flag | Tổng | Vision |
|---|--:|--:|
| flash 1, mm-prec default (flag robot) | 71,6 ms | 46,1 ms |
| flash 1, mm-prec f32 | 72,6 ms | 46,9 ms |
| flash 0, fused ops bật (mặc định) | 86,8 ms | 60,2 ms |
| flash 0, `VLA_FUSED_OPS=0` | 99,9 ms | 74,2 ms |

Hôm nay máy chạy chậm hơn hôm qua khoảng 3 ms (68,5 → 71,6 ms tổng), chênh lệch nằm trong mức dao động nhiệt/nguồn của laptop.

- `mm-prec default` và `f32` gần như bằng nhau: GEMM đã cộng dồn fp32 (kernel `s16816`), không có lợi từ cờ này.
- **Kernel gộp (fused ops) giảm vision 14 ms** (74,2 → 60,2) ở chế độ không flash. Các kernel này cho kết quả giống từng bit với đường không gộp.

### 46 ms vision đi đâu (flag robot, mỗi lần gọi)

| Nhóm | Thời gian | Tỉ lệ | Gồm |
|---|--:|--:|---|
| **Phép lặt vặt (glue)** | **19,1 ms** | **41%** | cộng bias / residual / LN affine (`k_bin_bcast`, 299 kernel) 8,5 ms; đổi f32→bf16 trước GEMM 4,1 ms; copy/permute 3,3 ms; GELU 2,0 ms; LayerNorm 1,2 ms |
| GEMM (linear) | 18,6 ms | 40% | q/k/v/o, fc1, fc2, connector, bf16 cuBLAS/cutlass |
| Attention | 6,3 ms | 13% | `flash_attn_ext_f16` |
| GPU rảnh giữa các kernel | khoảng 3 ms | 6% | wall 47,2 ms so với GPU bận 44,0 ms |

Nhận xét:

1. **Phép lặt vặt tốn ngang GEMM.** Activation vision là f32, kích thước 1024 token × 768 (tới 3072 sau fc1), nên mỗi phép cộng bias, nhân γ, GELU, đổi kiểu đều đọc và ghi lại toàn bộ tensor. Đây là chi phí bộ nhớ, không phải tính toán.
2. **Runtime đã có sẵn kernel gộp cho đúng các phép này** (`layers/fused_ops.h`: `ln_affine`, `bias_res`, `bias_gelu`, `qkv_heads`), nhưng `smolvla.cpp` chỉ dùng đường gộp `vit.enc.build` khi **tắt** flash attention:
   `if (m->fused_ops && !vla::flash_attn_enabled()) hv = m->vit.enc.build(...)`.
   Với flag robot (flash bật), vision đi đường không gộp. Ở đường gộp không flash, glue chỉ còn khoảng 7,4 ms (không kể softmax), nhưng attention không flash tốn thêm khoảng 22 ms softmax nên tổng vẫn chậm hơn.
3. **Kết hợp được cả hai:** flash attention + kernel gộp cho LN/bias/GELU/residual. Ước lượng: glue 19,1 → khoảng 7–9 ms, **vision khoảng 46 → 34–37 ms, tổng khoảng 72 → 60–63 ms**. Kết quả **giống từng bit** với flag robot hiện tại (kernel gộp bit-exact với các op nó thay), nên **không có rủi ro drop**.
4. **GEMM chỉ nhanh hơn được bằng INT8.** cuBLAS/cutlass bf16 đã là kernel tốt; quantize vision W8A8 có thể giảm phần 18,6 ms này xuống khoảng 8–10 ms (ước lượng, cộng chi phí quantize activation), tức thêm khoảng 8–10 ms nữa, nhưng có rủi ro drop (giả lập: khoảng 0,11°).
5. Phụ: khoảng 3 ms GPU rảnh trong vision (dựng lại graph mỗi lần gọi, mỗi ảnh một graph riêng). Gộp 2 ảnh vào một graph (M = 2048) hoặc cache graph cũng là tối ưu không đổi số.

### Kết luận

| Hướng | Lợi ước lượng | Rủi ro drop | Cần |
|---|--:|---|---|
| **A. Flash attention + kernel gộp có sẵn cho vision** | **khoảng −10 ms** | **không (bit-exact)** | sửa vài chục dòng trong `smolvla.cpp` (`build_siglip_layer`), build lại |
| B. Vision W8A8 (FoldQuant) | khoảng −8–10 ms thêm | thấp (khoảng 0,11° giả lập) | export + calibrate + nối runtime |
| C. Gộp 2 ảnh / cache graph | khoảng −2–3 ms | không | sửa runtime |

Nên làm A trước: lợi gần bằng quantize mà không đổi một con số nào. B làm sau nếu vẫn cần nhanh hơn.


---

## Phụ lục E. Vision SmolVLA: dùng kernel gộp có sẵn cùng flash attention

Ngày 2026-11-23. Làm hoàn toàn ngoài repo: mã nguồn copy từ worktree `vla.cpp-fq` (không có `.git`) sang `~/so101-work/vla.cpp-vision/`, build ở `~/so101-work/vla.cpp-vision/build/`. Không sửa repo nào, không đụng `build-cuda`, `build-cuda-fq`.

### Thay đổi

Patch: `~/so101-work/profile/smolvla-vit-fused-flash.patch` (khoảng 10 dòng trong `src/models/smolvla.cpp`).

- Trước: vision chỉ dùng đường gộp `vit.enc.build` (kernel gộp LN affine, bias+residual, bias+GELU, bố trí head QKV) khi **tắt** flash attention. Flag robot bật flash nên vision đi đường không gộp.
- Sau: dùng đường gộp cả khi bật flash. Đường gộp trong `encoder.cpp` đã có sẵn nhánh flash (K/V ghi thẳng F16), chỉ cần truyền `enc.cfg.flash_attn`.
- `VLA_SMOLVLA_VIT_FUSED_FA=0` quay về đường cũ để so sánh A/B.

### Kết quả

#### Tốc độ

| Đo | Đường cũ | Đường mới | Chênh |
|---|--:|--:|--:|
| `vla-bench`, flag robot, tổng (20 rep) | 72,7 ms | **58,3 ms** | **−20%** |
| `vla-bench`, vision | 47,1 ms | **32,7 ms** | **−31%** |
| `vla-server`, 30 request thật, trung vị tổng | 68,8 ms | 56,0 ms | −19% |
| `vla-server`, vision | 44,3 ms | 31,1 ms | −30% |

#### Độ chính xác (`eval_gguf`, 20 frame, flag robot, so với action tham chiếu bf16)

| Model | Binary | Lệch tay TB | Lệch tay max | Gripper TB |
|---|---|--:|--:|--:|
| bf16 | cũ | 0,033° | 0,32° | 0,012 |
| bf16 | **mới** | **0,028°** | **0,26°** | 0,012 |
| FQ W8A8 toàn bộ | cũ | 0,123° | 0,78° | 0,054 |
| FQ W8A8 toàn bộ | **mới** | **0,112°** | **0,92°** | 0,045 |

Nhiễu nền khi đổi seed: 0,97°.

#### Kiểm tra từng bit (`compare_servers.py`, 30 request thật, noise cố định)

- Binary mới với `VLA_SMOLVLA_VIT_FUSED_FA=0` giống từng bit binary cũ: thay đổi không ảnh hưởng gì khi tắt.
- Đường mới **không giống từng bit** đường cũ (lệch tối đa 1,84° trên một vài action), nhưng tất định: chạy lại cho kết quả giống hệt.
- **Lệch so với bf16 không tăng** (bảng trên, còn giảm nhẹ). Chênh lệch giữa hai đường float là do thứ tự cộng và làm tròn khác nhau, rồi được flow matching khuếch đại ở vài frame. Đó không phải lỗi chính xác có hệ thống.

### Một chỗ vướng (có từ trước trong repo)

Code ghi các kernel gộp là "bit-identical" với đồ thị không gộp. Với SmolVLA thì không đúng: ở chế độ tắt flash, `VLA_FUSED_OPS=0` và `=1` cho action lệch tối đa 0,88° (đo bằng `CMP_SET=nofa compare_servers.py`). Nghĩa là đường gộp vốn đã không bit-exact với SmolVLA từ trước. Thay đổi lần này kế thừa đặc điểm đó, không tạo ra nó.

### Kết luận

- Vision nhanh hơn 14 ms (khoảng −30%), tổng khoảng −20%, **không quantize, độ chính xác không đổi**.
- Cộng với FQ W8A8 cho VLM và expert: tổng từ 75,8 ms (bf16) xuống khoảng 58 ms.
- Muốn robot dùng bản này, web console phải trỏ `vla-server` sang `~/so101-work/vla.cpp-vision/build/vla-server`. Việc đó là sửa `config.py` trong repo `vla.cpp-official`, nên chưa làm.
- Nếu đưa vào repo: patch nhỏ, có biến môi trường để tắt.

### Tái hiện

```bash
B=~/so101-work/vla.cpp-vision/build
M=~/vinrobototics/vla.cpp-official/models/gguf/smolvla-3tasks-fq-w8a8-full.gguf
for e in 0 1; do VLA_SMOLVLA_VIT_FUSED_FA=$e $B/vla-bench --ckpt $M --images 2 --size 512 --tokens 48 --reps 20 --flash-attn 1 --mm-prec default; done
P=~/vinrobototics/vla.cpp-official/.venv-replay/bin/python
$P ~/so101-work/compare_servers.py               # bit-exact và latency, cũ vs mới
CMP_SET=nofa $P ~/so101-work/compare_servers.py  # đường gộp có sẵn, tắt flash
$P ~/so101-work/eval_gguf.py --summarize         # bảng độ chính xác: ~/so101-work/results/runtime_eval/table.md
```


---

## Phụ lục F. Thời gian phía client của một request SmolVLA

Ngày 2026-11-23. Script `~/so101-work/client_timing.py`, số liệu `results/client_timing.json`. Dùng `vla-server` FQ W8A8 (`build-cuda-fq`, flag robot, cổng 15566). Ảnh 360×640 thật của episode, 30 request, lấy trung vị, noise cố định giống nhau giữa các cách.

| Cách | Resize | Đóng gói | Truyền | Server | **Tổng** | Dung lượng | Lệch action so với stock (TB / max) |
|---|--:|--:|--:|--:|--:|--:|--:|
| **stock** (torch resize, gửi float32) | 4,7 | 8,7 | 5,0 | 73,4 | **92,7 ms** | 6,3 MB | 0 |
| cv2 resize, float32 | 3,6 | 8,6 | 4,9 | 72,8 | 90,6 ms | 6,3 MB | 0,13° / 2,55° |
| **torch resize, gửi uint8** | 2,6 | 1,9 | 1,3 | 73,2 | **79,5 ms (−13 ms)** | 1,6 MB | 0,12° / 0,95° |
| cv2 + uint8 | 2,8 | 2,0 | 1,1 | 73,0 | 79,2 ms | 1,6 MB | 0,13° / 1,11° |

Tokenize khoảng 0,3 ms, đọc kết quả khoảng 0,1 ms. Chạy lại stock cho kết quả giống từng bit (server tất định khi cố định noise).

Nhận xét:

1. **Client tốn khoảng 19 ms mỗi request** (92,7 − 73,4), chủ yếu do gửi ảnh float32 6,3 MB: đóng gói 8,7 ms và truyền 5 ms.
2. **Gửi uint8 giảm 13 ms (−14% round-trip)**, dung lượng nhỏ hơn 4 lần. Server đã hỗ trợ sẵn (`RGB_U8`); chỉ cần client đổi cách gửi.
   - Không bit-exact: ảnh sau resize bị làm tròn về bước 1/255, nên action lệch trung bình 0,12° (max 0,95°). Mức này ngang lỗi của FQ W8A8 (0,117°) và thấp hơn nhiều nhiễu nền (0,97°).
   - Camera vốn trả ảnh uint8 và model được train trên frame video uint8, nên đây là mức làm tròn mà model đã quen.
   - Cách hoàn toàn bit-exact: gửi uint8 kích thước gốc rồi để server tự resize. Cần sửa server (hiện server bắt buộc ảnh 512×512).
3. **cv2 resize không đáng làm:** chỉ nhanh hơn khoảng 1 ms mà lệch tới 2,5°, vì cv2 và torch nội suy khác nhau ở biên.
4. Lợi ích chủ yếu ở chế độ sync (robot đứng chờ ít hơn). Ở async, round-trip đã nằm gọn trong khoảng đệm hàng đợi.


---

## Phụ lục G. RTX 3060 Laptop GPU (CUDA)

`vla-bench` times `predict()` in-process on synthetic inputs. It measures the
engine only: no transport, no simulator, and no claim about task success.

This report covers SmolVLA only, to compare the laptop RTX 3060 against the
desktop RTX 3060 in [rtx-3060.md](rtx-3060.md).

### Test setup

| | |
|---|---|
| Device | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB GDDR6, Ampere (sm_86) |
| Host | Intel Core i9-12900H (14 cores: 6P + 8E, 20 threads), 15.7 GiB RAM; WSL2 sees all 20 threads and 7.6 GiB (the WSL2 default of half the RAM) |
| Power | AC power, Windows power mode "Best performance", every other application closed (see [WSL2 and background processes](#wsl2-and-background-processes)). SM clock under load 1425-1987 MHz (max 2100), peak GPU temperature 63 °C |
| OS | Ubuntu 26.04.1 LTS on WSL2 (Windows host), kernel 6.18.33.2-microsoft-standard-WSL2 |
| Driver / toolkit | 610.62 (Windows host driver) / CUDA 13.3, GCC 15.2 |
| Commit | `66d790d` (branch `research/smolvla-optimization`; runtime sources identical to `4a542ed` on `main`) |
| llama.cpp | `b11223` |
| Date | 2026-11-20 11:29 (UTC+07); flag screen over all 8 sets on 2026-11-19 14:44 |
| Build | `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release` (`GGML_NATIVE=ON`) |
| Runtime flags | defaults; the fastest flags are in the second table |
| Method | 3 warmups + 20 timed reps per process, 3 processes. The process with the lowest mean is reported, and memory is the peak over all three. |

**Peak VRAM** is the GPU's `memory.used` from `nvidia-smi`, sampled every
0.5 s, minus the idle reading taken just before the process starts (WSL2 does
not report per-process device memory, so `--query-compute-apps` is empty; the
GPU was otherwise idle). **Peak host RSS** is the process's peak resident set
(`getrusage`, via `wait4`).

### Model configuration

The checkpoint is the same file the desktop report uses. Settings not listed
are the defaults.

| Model | Checkpoint | Views | Input | Lang tokens | Action chunk | Action dim | Action head | Steps |
|---|---|--:|--:|--:|--:|--:|---|--:|
| SmolVLA | `smolvla-libero-gguf` | 2 | 512 | 16 | 50 | 7 | flow matching | 10 |

`smolvla-libero.gguf` sha256:
`6fb2d475c98b4c2cef3e27c4eff4e67b483740cbf983fff320a3b8a5e5f74fe8`.

### Latency and memory

| Model | Views | Input | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | 2 | 512 | 111.2 | 112.2 | 112.1 | 112.9 | 55.7 | 2071 | 891 |

Means of the three processes: 112.2, 112.8, 113.5 ms.

#### Fastest configuration

We screen over these runtime flag sets, then re-run the fastest set under the
full protocol:

- the defaults;
- `--flash-attn` and `--mm-prec default`, alone and together;
- `--weight-dtype bf16` and `--weight-dtype f16`, each alone and with
  `--flash-attn`.

The screen runs 2 warmups and 5 reps in one process per flag set. A flag set
replaces the defaults only if its mean is more than 3% lower, both in the screen
and in the full re-run.

Flash attention and lower-precision weights can move the action chunk. Success
rates measured at the defaults therefore do not carry over to this row.

| Model | Fastest flags | min ms | mean ms | p50 ms | p90 ms | vision ms | Peak VRAM MiB | Peak host RSS MiB | vs defaults |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | `--flash-attn --mm-prec default` | 90.4 | 91.5 | 91.5 | 92.1 | 43.3 | 1235 | 827 | -18% |

Means of the three processes: 91.5, 92.2, 92.2 ms.

The screen over all eight flag sets ran on 2026-11-19 with background
processes still open (run A below); the full runs above are from the clean
run on 2026-11-20, which re-screened the two winning sets (defaults 113.4 ms,
`--flash-attn --mm-prec default` 91.8 ms).

<details><summary>Screen means (ms) per flag set (2026-11-19)</summary>

| Model | defaults | `--flash-attn` | `--mm-prec default` | `--flash-attn --mm-prec default` | `--weight-dtype bf16` | `--weight-dtype bf16 --flash-attn` | `--weight-dtype f16` | `--weight-dtype f16 --flash-attn` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLA | 116.0 | 104.6 | 106.3 | 91.8 | 131.9 | 119.6 | 133.8 | 116.8 |

</details>

### Laptop vs desktop RTX 3060

Desktop numbers are from [rtx-3060.md](rtx-3060.md). "Non-vision" is mean
minus vision: the language prefix and the 10 flow-matching steps.

| Config | Device | min ms | mean ms | p90 ms | vision ms | non-vision ms | Peak VRAM MiB |
|---|---|--:|--:|--:|--:|--:|--:|
| defaults | desktop | 125.1 | 126.0 | 128.0 | 71.6 | 54.4 | 2038 |
| defaults | laptop | 111.2 | 112.2 | 112.9 | 55.7 | 56.5 | 2071 |
| | *laptop vs desktop* | | *-11.0%* | | *-22.2%* | *+3.9%* | |
| `--flash-attn --mm-prec default` | desktop | 91.3 | 92.7 | 94.8 | 45.4 | 47.3 | 1228 |
| `--flash-attn --mm-prec default` | laptop | 90.4 | 91.5 | 92.1 | 43.3 | 48.2 | 1235 |
| | *laptop vs desktop* | | *-1.3%* | | *-4.6%* | *+1.9%* | |

- Both machines pick the same fastest flags, and with them run at about the
  same speed (91.5 vs 92.7 ms).
- At the defaults the laptop is 11% faster, and the whole gap is in the vision
  stage (55.7 vs 71.6 ms). Outside vision the laptop is 2-4% slower, which is
  what its lower clocks would predict.
- The two runs are not at the same commit or toolchain: the desktop ran `c93ca0a`
  with CUDA 12.8 / GCC 11.4 on native Ubuntu, the laptop `66d790d` with
  CUDA 13.3 / GCC 15.2 on WSL2. The vision gap at the defaults may come from
  code or compiler changes rather than the GPU; telling them apart needs a
  rebuild at `c93ca0a`, which was not done.
- The two GPUs are close on paper: the laptop part has more CUDA cores (3840 vs
  3584) at lower clocks and power, both on a 192-bit GDDR6 bus. Its 6 GB of
  VRAM is not a constraint for SmolVLA (2.1 GB peak).

### WSL2 and background processes

WSL2 runs Linux in a VM under Windows and shares the CPU and GPU with Windows
applications, which native Ubuntu does not. To check whether that skews the
numbers, SmolVLA was measured twice:

- **Run A** (2026-11-19): normal working state; VS Code, a browser, Teams and the
  SO-101 web console with its camera worker were running.
- **Run B** (2026-11-20, the numbers reported above): every application and the
  robot console closed, Windows power mode "Best performance", 1-2 min idle
  before starting. During the run the GPU was sampled every 0.5 s
  (`nvidia-smi`) and the Windows CPU load every 1 s (`typeperf`).

| Config | Run A mean ms | Run B mean ms | Change |
|---|--:|--:|--:|
| defaults | 112.8 | 112.2 | -0.5% |
| `--flash-attn --mm-prec default` | 92.3 | 91.5 | -0.9% |

| Trace (run B) | Reading |
|---|---|
| CPU threads visible to WSL2 | 20 of 20 |
| RAM visible to WSL2 | 7.6 of 15.7 GiB (default half); the process peaks at 0.9 GiB |
| Windows CPU load, 2 min before the run | 3.6% average (max 16.9%): an idle host |
| Windows CPU load, during the run | 10.0% average (max 19.5%), the benchmark itself included (WSL2's CPU time counts in the Windows total) |
| GPU before the first process starts | 0% utilization, 210 MHz, 10 W: no other GPU user |
| GPU while busy | 1425-1987 MHz, peak 63 °C |

Closing everything moves the means by under 1%, about the spread between the
three processes of one run. WSL2 is not short of CPU or memory for this model,
and Windows background load does not measurably change SmolVLA's latency on
this machine. The traces are in
`research-notes/rtx3060-laptop-bench/results/smolvla-clean-{gpu,cpu}-trace.csv`.

### Not run

- **All other models in [rtx-3060.md](rtx-3060.md)**: not attempted; this report
  only compares SmolVLA.

### Reproducing

```bash
cmake -S . -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j

# one process at the defaults
./build-cuda/vla-bench --ckpt smolvla-libero.gguf --images 2 --size 512 --warmup 3 --reps 20

# the full protocol (screen + 3 processes for the defaults and the fastest set)
python3 research-notes/rtx3060-laptop-bench/run_bench.py --label smolvla \
  --out research-notes/rtx3060-laptop-bench/results \
  -- --ckpt smolvla-libero.gguf --images 2 --size 512

# run B: only the two winning sets, with a GPU trace alongside
nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,utilization.gpu,power.draw \
  --format=csv -lms 500 > trace-gpu.csv &
python3 research-notes/rtx3060-laptop-bench/run_bench.py --label smolvla-clean \
  --out research-notes/rtx3060-laptop-bench/results --flag-sets defaults,fa+mmdef \
  -- --ckpt smolvla-libero.gguf --images 2 --size 512
kill %1
# Windows side, in PowerShell: typeperf "\Processor(_Total)\% Processor Time" -si 1 -o trace-cpu.csv
```
