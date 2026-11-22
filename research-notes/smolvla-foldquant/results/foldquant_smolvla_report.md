# Áp dụng FoldQuant cho SmolVLA trên runtime vla.cpp

**Tóm tắt:**
- Đã áp dụng FoldQuantVLA cho SmolVLA trên vla.cpp với phạm vi giống FoldQuant gốc: **VLM + action expert, tổng 224 site**. Vision và connector giữ float, để làm sau.
- **W8A8 toàn bộ:** lệch 0,117° so với bf16 (cùng flag robot), ngang Q8_0 stock (0,116°) và nhỏ hơn nhiễu nền (0,97°) khoảng 8 lần. Latency giảm từ 75,8 ms xuống **68,5 ms (−10%)** với flag robot, và **−19%** với flag mặc định.
- **W4A4 (GPTQ, o/down INT8):** chỉ nhanh hơn W8A8 thêm khoảng 1 ms nhưng lệch tăng lên 1,31°.
- **Biến thể đề xuất đem thử trên robot: W8A8 toàn bộ.**

Checkpoint `hf-so101-left-arm-3tasks` (bản dùng cho robot). Máy RTX 3060 Laptop 6 GB, WSL2, CUDA 13.3. Ngày 2026-11-22. Chưa thử trên robot.

## 1. Cách làm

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

## 2. Kiểm tra tính đúng

| Kiểm tra | Kết quả |
|---|---|
| Model cũ (bf16, Q8_0) trên binary mới | **giống hệt từng bit** binary cũ, kiểm lại sau mỗi lần sửa |
| Fold SQ / gamma / Hadamard đúng | GGUF W8 dịch ngược về float chạy trên binary cũ: lệch 0,061°. Nếu fold sai thì phải lệch nhiều độ |
| Pad VLM 960 → 1024 không làm kém đi | có pad 0,107°, không pad 0,118° (so với bf16). Hai bản không khớp từng bit vì gamma lưu F32 thay vì bf16 và thứ tự cộng đổi khi K = 1024 |
| `VLA_FQ_CHECK=1` (CPU reference tính lại từng node GPU) | mọi `fq_gemm` khớp. Riêng `fq_act` có norm gộp ở K = 960 lệch bit cuối của scale (mục 5) |
| Phục vụ 20 request liên tục, có CUDA graph | không lỗi với mọi biến thể chạy trên GPU |

## 3. Kết quả

### Độ chính xác: lệch so với bf16, cùng flag robot (`--flash-attn 1 --mm-prec default`)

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

### Tốc độ (`vla-bench`, 2 view 512×512, 48 token, 3 warmup + 20 rep)

| Biến thể | flag mặc định | flag robot | File |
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

## 4. Các chỗ bị vướng và cách đã xử lý

| # | Vướng | Nguyên nhân | Cách xử lý | Trạng thái |
|---|---|---|---|---|
| 1 | vla.cpp chưa hỗ trợ FoldQuant cho SmolVLA | `docs/QUANTIZATION.md`: "pi0, SmolVLA and Evo-1 are not wired". SmolVLA dùng loader riêng, không dùng `WeightLoader` mà `fq_declare_linear` cần | Viết nhánh FoldQuant trong `smolvla.cpp`: tạo `FqLinear` và điền spec giống `fill_specs()`. Site float đi đường cũ | Đã xử lý |
| 2 | **Action expert không vào được định dạng file**: 96/112 site không có K, N chia hết cho 64 | Expert rộng 720 | **Pad offline 720 → 768, chính xác về toán học:** thêm kênh 0 vào residual; gamma nhân √(D/P); runtime nhân eps của norm gộp với D/P; o/down có hàng đầu ra bằng 0 nên các kênh pad luôn bằng 0. GPTQ làm luôn trong hệ tọa độ đã pad. Không sửa kernel dùng chung | Đã xử lý |
| 3 | **W4 trên VLM không có kernel CUDA**, rơi về CPU reference (khoảng 1 s/lần) và crash khi bật CUDA graph | Kernel mma INT4 cần K chia hết cho 256 (INT8 cần 128). K = 960 không đạt. W8 chạy được nhờ đường wmma dự phòng | **Pad VLM 960 → 1024**, cùng phép biến đổi như #2. Vì 960 = 15 × 64 nên chỉ thêm một block 0, các codes GPTQ dùng lại nguyên vẹn | Đã xử lý |
| 4 | Một số site vẫn không chạy được 4 bit sau khi pad | o có K = 960 (15 head × 64), k/v cross có K = 320: không chia hết cho 256 | Giữ INT8 cho các site này, giống "Selective INT8" của FoldQuant (o/down INT8) | Đã xử lý (thiết kế) |
| 5 | **W4A8 không có kernel CUDA** cho bất kỳ shape nào | Kernel mma chỉ có W8A8 và W4A4 | Chỉ đo được độ chính xác qua CPU reference (`GGML_CUDA_DISABLE_GRAPHS=1`): VLM W4A8 0,30°, chính xác nhất trong các bản 4 bit. Muốn chạy nhanh phải viết thêm kernel W4A8 | **Còn mở** (cần sửa kernel dùng chung) |
| 6 | Định dạng file không có chỗ cho pad và độ rộng bit theo site của expert | `docs/QUANTIZATION.md` chỉ có `site_bits` cho LLM, và không có khái niệm pad | Thêm khóa riêng của SmolVLA: `smolvla.quant.llm_pad_to`, `action_pad_to`, `action_site_bits`. Runtime đọc độ rộng bit của expert từ shape | Đã xử lý (mở rộng riêng, nên đưa vào docs) |
| 7 | `scripts/foldquant_dequant.py` giải mã sai file có `site_bits` | Công cụ dùng độ rộng bit của cả module cho mọi site | Thêm `export_fq_gguf.py --deq-out` (đã kiểm tra khớp từng bit với công cụ của repo trên file W8) | Đã vòng qua; lỗi trong repo vẫn còn |
| 8 | `VLA_FQ_CHECK=1` crash ở request thứ hai | Phần tự kiểm tra đồng bộ GPU bên trong CUDA graph capture. `VLA_FQ_CPU_REF` tự tắt graph, còn `VLA_FQ_CHECK` thì không | Chỉ chạy CHECK cho request đầu, hoặc đặt `GGML_CUDA_DISABLE_GRAPHS=1` | Còn mở (chế độ debug, lỗi của repo) |
| 9 | `fq_act` có norm gộp ở K = 960: scale theo token của kernel CUDA lệch bit cuối so với CPU reference | 15 chunk 64 phần tử, ít hơn 32 lane, nên thứ tự cộng tổng bình phương khác nhau. GR00T và π0.5 không có shape này | Không ảnh hưởng thực tế: mã INT8 và mọi GEMM đều khớp. Khi pad lên 1024 (16 chunk) thì không gặp nữa | Còn mở (báo người viết kernel) |
| 10 | Lỗi của chính mình khi pad: q (N = 960) và o (K = 960) bị pad nhầm | Ban đầu pad theo điều kiện "kích thước = 960" | Pad theo vai trò: q/k/v/gate/up pad phía K, o/down pad phía N. `inspect_gguf_quant.py` không phát hiện được lỗi này; runtime báo lỗi shape | Đã sửa |

## 5. Giới hạn của đánh giá

- Mới đo **offline trên 20 frame của một episode** (task 1). Frame calibrate xen kẽ với frame eval trong cùng episode. Chưa có task 2 và 3.
- **Chưa thử trên robot.** Bước tiếp theo: dry-run (camera và khớp thật, không bật motor), sau đó chạy trial so FQ W8A8 toàn bộ với Q8_0.
- Latency dao động khoảng ±5 ms theo nhiệt độ và trạng thái nguồn của laptop. Các so sánh trong cùng một bảng đều chạy trong cùng một đợt.

## 6. Hướng tiếp theo

1. Robot: FQ W8A8 toàn bộ so với Q8_0, 3 task, dry-run trước.
2. Vision (khoảng 65% latency còn lại): làm theo cùng cách. Đây là phần ngoài phạm vi FoldQuant gốc.
3. Kernel W4A8 (vướng #5) nếu team cần 4 bit có độ chính xác tốt.
4. Đưa SmolVLA vào `docs/QUANTIZATION.md` và bảng `FAMILIES` của converter. Báo các vướng #7–#9 cho người viết code FoldQuant trong repo.

Số liệu thô: `results/runtime_eval/` (`table.md`, `bench.txt`, `bench_full.txt`, log server/client từng lần chạy).
