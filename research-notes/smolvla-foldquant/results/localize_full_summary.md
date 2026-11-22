# Khoanh vùng drop khi quantize toàn bộ SmolVLA (đợt 2)

**Tóm tắt một câu:** ở 8 bit có SmoothQuant + rotation, SmolVLA gần như không drop (0,13°, khoảng 1/7 nhiễu nền); ở 4 bit drop rõ (3,65°), nằm ở VLM (khoảng 55%, dồn vào layer 0–3) và vision (khoảng 36%, rải đều, L0 nổi nhất), weight và activation góp ngang nhau; khi không có mẹo, drop 8 bit chủ yếu do activation ở vision và VLM.

Checkpoint `hf-so101-left-arm-3tasks`, task 1 episode 0, 20 frame eval (0, 10, …, 190), 20 frame calibration (5, 15, …), noise seed 42. Script `localize_full.py`; số liệu `localize_full.json`; log `localize_full.part1.log` và `localize_full.log`.

## Cách đo
- Mô phỏng phép chiếu FoldQuant trên mọi `nn.Linear`: `y = Q_w((W·s)·Hᵀ) · Q_a(H·(x/s)) + b`.
  - s: SmoothQuant, α = 0,4, dùng công thức của FoldQuant. Các Linear đọc chung một đầu vào (q/k/v, gate/up) dùng chung s; o/out_proj không có SQ.
  - H: block Hadamard 64. Riêng các đầu vào rộng 720 của expert dùng block 16 (32 site).
  - Weight làm tròn RTN theo từng hàng; activation làm tròn per-token động.
- Quantize: vision (12 layer, 48 site), connector (1), VLM (16 layer, 64 site), expert (16 layer, 72 site). Giữ float: norm, patch embedding, state/action/time projection.
- **Mọi Linear tính bằng fp32 và mốc so sánh cũng là fp32.** VLM/expert gốc chạy bf16, nên ghi weight đã fold ngược lại vào bf16 (cách của FoldQuant và đợt 1) sẽ gây thêm sai số cỡ INT8. Do đó số VLM của đợt 1 hơi cao: FoldQuant khi không làm tròn đã lệch 0,053°.
- Kiểm chứng: biến đổi đầy đủ nhưng không làm tròn → lệch **0,034°**. Đây là **sàn đo**; chênh lệch dưới khoảng 0,05° coi như không phân biệt được. Với W4 chỉ weight, kết quả từng frame khớp FoldQuant (ví dụ 6,48° và 6,24°).
- **Nhiễu nền** (đổi seed noise): 0,97°, gripper 0,18.

Mỗi ô dưới đây: lệch trung bình 5 khớp (độ) / gripper (thang 0–100) / lệch tối đa.

## B. Drop theo khối, tách weight và activation

### w8a8 (RTN, không mẹo)
| Khối | Chỉ weight | Chỉ activation | Cả hai |
|---|---|---|---|
| Vision | 0,11 / 0,04 / 1,1 | **0,34** / 0,08 / 4,6 | 0,27 / 0,05 / 2,5 |
| Connector | 0,05 / 0,03 / 0,8 | 0,06 / 0,03 / 0,8 | 0,06 / 0,03 / 0,7 |
| VLM | 0,13 / 0,05 / 1,4 | **0,34** / 0,20 / 3,9 | 0,28 / 0,15 / 2,4 |
| Expert | 0,03 / 0,01 / 0,2 | 0,08 / 0,03 / 0,6 | 0,08 / 0,03 / 0,7 |
| **Toàn bộ** | 0,21 / 0,05 / 1,9 | 0,42 / 0,21 / 6,3 | **0,43** / 0,13 / 2,6 |

### w8a8_sr (+SmoothQuant +Hadamard)
| Khối | Chỉ weight | Chỉ activation | Cả hai |
|---|---|---|---|
| Vision | 0,08 / 0,04 / 0,7 | 0,08 / 0,04 / 1,1 | 0,11 / 0,04 / 1,4 |
| Connector | 0,05 / 0,02 / 0,5 | 0,05 / 0,02 / 0,7 | 0,05 / 0,02 / 0,9 |
| VLM | 0,11 / 0,03 / 1,1 | 0,10 / 0,04 / 0,7 | 0,11 / 0,07 / 2,9 |
| Expert | 0,03 / 0,01 / 0,3 | 0,05 / 0,02 / 0,4 | 0,05 / 0,03 / 0,4 |
| **Toàn bộ** | 0,09 / 0,03 / 1,1 | 0,13 / 0,06 / 1,5 | **0,13** / 0,05 / 1,2 |

### w4a4_sr (RTN, chưa GPTQ)
| Khối | Chỉ weight | Chỉ activation | Cả hai |
|---|---|---|---|
| Vision | 1,30 / 0,62 / 13,3 | 1,44 / 1,06 / 18,1 | **1,91** / 1,12 / 15,7 |
| Connector | 0,27 / 0,09 / 2,2 | 0,33 / 0,08 / 2,8 | 0,35 / 0,12 / 2,2 |
| VLM | 1,96 / 1,22 / 15,2 | 1,51 / 0,89 / 11,0 | **2,36** / 1,44 / 16,1 |
| Expert | 0,52 / 0,14 / 4,9 | 0,83 / 0,41 / 4,6 | 0,84 / 0,40 / 6,5 |
| **Toàn bộ** | 2,24 / 1,78 / 19,6 | 2,78 / 2,02 / 25,6 | **3,65** / 3,46 / 20,3 |

Sai số của các khối gần như cộng theo bình phương, như các nguồn nhiễu độc lập: √(1,91² + 0,35² + 2,36² + 0,84²) ≈ 3,2°, so với 3,65° đo được. Tỉ lệ đóng góp ở W4 tính theo bình phương: **VLM khoảng 55%, vision khoảng 36%, expert khoảng 7%, connector khoảng 1%**.

## C. Sai số làm tròn activation tại từng site (trung bình theo layer)
Outlier = max|x| / RMS theo token.

| Khối / site | Outlier | INT8 raw / SQ / SQ+rot | INT4 raw / SQ / SQ+rot |
|---|---|---|---|
| connector proj | **15,5** | 3,3% / 3,3% / 1,5% | 41% / 41% / **25%** |
| vision fc2 | **15,2** | 3,0% / 3,1% / 1,1% | 43% / 43% / 19% |
| vlm down | **13,0** | 3,3% / 3,6% / 1,0% | 42% / 44% / 18% |
| expert down | 11,4 | 2,7% / 1,7% / 0,9% | 37% / 28% / 15% |
| vlm qkv | 11,3 | 2,9% / 2,1% / 0,8% | 41% / 32% / 14% |
| vision qkv | 10,5 | 2,5% / 2,1% / 0,8% | 41% / 36% / 15% |
| vision fc1 | 9,0 | 2,2% / 1,6% / 0,8% | 34% / 28% / 14% |
| vision o / vlm o / expert o | 5,4–6,4 | 1,3–1,5% / như raw / 0,9–1,1% | 21–27% / như raw / 17–20% |
| expert q, kv, gateup | 4,6–5,9 | khoảng 1,1% / 0,8% / 0,7–0,8% | 20–25% / 15% / 13–14% |

- Site khó nhất là các phép chiếu *đầu ra MLP* (vision fc2, vlm down, expert down) và connector.
- Hadamard rotation là mẹo có tác dụng chính. SmoothQuant một mình gần như không giúp ở các site đó.
- Expert có ít outlier nhất (outlier 4,6–5,9 ở phần lớn các site).

## S. Sai số velocity của expert qua 10 bước khử nhiễu
| Cấu hình | Bước 1 → 10 |
|---|---|
| w8a8_sr chỉ expert | 0,8% … 0,9% → 1,1% → **1,5%** |
| w4a4_sr chỉ expert | 8,7% … 10% → 13% → **17,5%** |
| w8a8_sr toàn bộ | 1,2% … 1,4% → 1,6% → 2,0% |
| w4a4_sr toàn bộ | 22% … 23% → 26% → 31% |

Sai số gần như không đổi trong 6–7 bước đầu và tăng khoảng 2 lần ở 2–3 bước cuối. Sai số có cộng dồn, nhưng tập trung ở cuối quá trình khử nhiễu.

## D. Drop theo layer (w4a4_sr, mỗi lần chỉ quantize 1 layer, 10 frame đầu: 0–90)
Log: `localize_layers.log`. Mỗi ô: lệch trung bình 5 khớp (độ), chỉ weight / chỉ activation. "Tỉ lệ" là phần đóng góp theo bình phương trong khối.

### VLM (16 layer)
| Layer | Chỉ weight | Chỉ activation | Tỉ lệ |
|---|---|---|---|
| **L1** | 1,13 | 1,05 | **39%** |
| **L0** | 0,56 | **1,14** | **27%** |
| **L2** | 0,79 | 0,50 | **14%** |
| L3 | 0,37 | 0,52 | 7% |
| L4, L9 | 0,34–0,38 | 0,23 | 3% mỗi layer |
| L5–L8, L10–L15 | 0,09–0,24 | 0,07–0,26 | ≤ 2% mỗi layer |

→ **4 layer đầu (L0–L3) gánh khoảng 87% drop của VLM.** Ở L0, activation gây lệch gấp khoảng 2 lần weight; ở L1, L2, weight ngang hoặc lớn hơn activation.

### Vision (12 layer)
| Layer | Chỉ weight | Chỉ activation | Tỉ lệ |
|---|---|---|---|
| **L0** | 0,45 | **0,85** | **21%** |
| L3 | 0,59 | 0,44 | 12% |
| L4 | 0,42 | 0,57 | 11% |
| L6 | 0,49 | 0,44 | 10% |
| L5 | 0,42 | 0,46 | 9% |
| Các layer còn lại | 0,29–0,47 | 0,22–0,45 | 4–7% mỗi layer |

→ Vision **rải đều**, chỉ L0 nổi hơn, chủ yếu do activation. Weight và activation tổng cộng ngang nhau (47% / 53%).

## Kết luận
1. **W8A8 không mẹo:** drop (0,43°) đến từ **vision và VLM**, chủ yếu do **activation** (gấp khoảng 2,5–3 lần weight), khớp giả thuyết activation động gây drop nhiều hơn. Connector và expert gần sàn đo.
2. **W8A8 + SmoothQuant + rotation:** toàn bộ model lệch 0,13°, khoảng 1/7 nhiễu nền. Không khối nào trội; weight và activation ngang nhau.
3. **W4A4_sr:** drop thật, lệch 3,65°, gripper 3,46, tối đa 20°. Drop nằm ở **VLM (khoảng 55%) và vision (khoảng 36%)**; weight (RTN) và activation góp gần ngang nhau. Expert góp ít (khoảng 7%), phần của nó chủ yếu do activation và dồn vào các bước khử nhiễu cuối.
4. Site khó nhất: connector, vision fc2, vlm down, tức các đầu vào có outlier khoảng 13–15 lần RMS.
5. **Theo layer (W4):** drop của VLM dồn vào **L0–L3** (khoảng 87% của VLM, tức gần một nửa drop của cả model chỉ nằm trong 4/16 layer VLM). Vision rải đều trên 12 layer, riêng L0 nổi hơn, chủ yếu do activation.

## Giới hạn
1 episode, 1 task (bước D chỉ dùng 10 frame); đo độ lệch offline, chưa phải success rate; weight làm tròn RTN, chưa dùng GPTQ; sàn đo khoảng 0,034°.
