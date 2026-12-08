# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Họ tên: Đào Huy Hoàng · MSSV: 2A202603451 · Nhóm: 1 thành viên · Máy: Intel Core i5-12450H, 15.7 GB RAM, không có GPU rời (CPU-only) · Engine + phiên bản: llama.cpp b12977 (llama-server, build Windows CPU x64)
Model: Qwen3-0.6B (tier smoke; model nhỏ hơn đề Qwen3-8B vì máy CPU-only) · Ngày đo: 08/12/2026

## Khuyến nghị

Dùng **llama-server (llama.cpp b12977)** với **Qwen3-0.6B-Q8_0**, **`-np 1`**, prompt đặt khối system + 18 tool cố định ở đầu (bố cục A). Ở SLO đã ghi trước là **TTFT p95 ≤ 5 s và ITL ≤ 100 ms**, knee theo TTFT của `-np 1` là **0.05 req/s**; goodput tại knee là **0.045 req/s** (TTFT p95 4.92 s, ITL p50 72 ms). Q8_0 **qua gate** (mean KLD 0.0013, same-top 97.60 %, 22/30 task tiếng Việt). Q4_K_M nhanh hơn 48 % ở decode (34.3 so với 23.1 t/s) nhưng **trượt cửa 3**: chỉ 17/30 câu, tụt 16.67 điểm % so với BF16, vượt ngưỡng 5 điểm %, nên không ship Q4_K_M. Thêm slot **không giúp đạt SLO tốt hơn**: ở 0.1 req/s ITL p95 tăng 109 → 187 → 248 ms khi `-np` 1 → 2 → 4; thậm chí ở 0.05 req/s, `-np 2` và `-np 4` đã vượt ITL p95 (194 / 292 ms). Vì vậy một slot là lựa chọn tốt nhất trên máy này.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.05 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 5 s · ITL ≤ 100 ms | |

## 1 · KV calculator

Công thức cho attention chuẩn (Qwen3 là GQA, không sliding window, không layer tuyến tính):

`bytes/token = 2 (K và V) × layers × kv_heads × head_dim × bytes mỗi phần tử`

Với f16 (2 byte/phần tử), tính được 5 config:

| Config | layers | kv_heads | head_dim | bytes/token |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 8 | 128 | 114,688 |
| Qwen3-1.7B | 28 | 8 | 128 | 114,688 |
| Qwen3-4B | 36 | 8 | 128 | 147,456 |
| Qwen3-8B | 36 | 8 | 128 | 147,456 |
| Qwen3-14B | 40 | 8 | 128 | 163,840 |

Đối chiếu với số llama-server tự cấp phát ở cùng `-c 4096`, Qwen3-0.6B:

| KV type | Tính (MiB) | Server báo (MiB) | Lệch |
|---|---:|---:|---:|
| f16 | 448.00 | 448.0 | +0.00 % |
| q8_0 | 238.00 | 238.0 | +0.00 % |

Hai con số khớp tuyệt đối vì Qwen3 dùng attention chuẩn: mỗi token có đúng một K và một V cho mỗi KV head trong mỗi layer. Không có phần state cố định (hybrid) hay latent nén (MLA) nên công thức không cần hiệu chỉnh.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** A giữ nguyên khối system + 18 tool (~3k token) ở đầu nên các lượt sau lấy lại gần như toàn bộ block từ prefix cache; TTFT kỳ vọng rất thấp (chỉ prefill phần giờ + câu hỏi, vài chục token). B đặt giờ ở đầu nên token đầu tiên đổi mỗi lượt, phá prefix ngay từ token đầu; mỗi lượt phải prefill lại toàn bộ ~3k token, nên TTFT kỳ vọng chậm hơn A khoảng 20–50 lần. `--cache-reuse 256` kỳ vọng **không** cứu được B, vì cơ chế reuse chỉ bỏ qua token thừa trong cache chứ không bỏ qua token mới của prompt: một token giờ đã đổi ở đầu sẽ chặn mọi khớp phía sau.

Kết quả đo 20 lượt, `-np 1`, Qwen3-0.6B-Q4_K_M:

| Biến thể | TTFT trung vị | TTFT trung bình | cache_n trung vị | prompt_n trung vị |
|---|---:|---:|---:|---:|
| A · reuse 0 | **2129 ms** | 2201 ms | 2990 | 42.5 |
| B · reuse 0 | 23484 ms | 23604 ms | 14 | 3018.5 |
| B · reuse 256 | 13624 ms | 18319 ms | 14 | 3018.5 |

Kết quả **khớp một nửa dự đoán**. Đúng: A lấy 2990/3032 token từ cache, chỉ tính lại 42.5 token; B và B-reuse đều chỉ có 14 token cache và phải tính lại 3018.5 token, nên `--cache-reuse 256` **không** khôi phục được prefix. Sai: A không nhanh như kỳ vọng (2129 ms chứ không phải vài chục ms — trên CPU, việc khôi phục cache và overhead mỗi request vẫn tốn ~2 s), và B chỉ chậm hơn A khoảng 11 lần, không phải 20–50 lần. B-reuse 256 có trung vị thấp hơn B-reuse 0 (13.6 s so với 23.5 s) nhưng `cache_n`/`prompt_n` y hệt nhau, nên đây không phải bằng chứng của prefix reuse; nhiều khả năng là nhiễu/thermal giữa hai lần chạy (8 lượt đầu của B-reuse 256 vẫn 20–30 s, sau đó mới xuống 12–14 s).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): **mean KLD ≤ 0.10**, **same-top ≥ 85 %**, **tụt điểm tiếng Việt ≤ 5 điểm %** so với bản tham chiếu BF16. Lý do: model 0.6B rất nhỏ nên chấp nhận lệch phân phối vừa phải, nhưng không đánh đổi quá 1–2 câu trên 30 task tiếng Việt.

Đo bằng `llama-bench` lặp 5 lần, KLD 8 chunk × 512 token (base logits tự tính từ BF16), 30 task LogiX tiếng Việt:

| Bản | GiB | tg128 t/s | pp512 t/s | mean KLD | top-1 % | VN /30 | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M | 0.369 | 34.3 ± 3.5 | 390 | 0.0592 | 85.39 | 17 | trượt cửa 3 |
| Qwen3-0.6B-Q8_0 | 0.596 | 23.1 ± 4.0 | 213 | 0.0013 | 97.60 | 22 | qua |
| Qwen3-0.6B-BF16 | 1.116 | 13.8 ± 1.2 | 243 | -0.0000 | 100.00 | 22 | qua |

Quant **tăng tốc decode** rõ rệt: 13.8 → 23.1 → 34.3 t/s (BF16 → Q8_0 → Q4_K_M), tức Q4_K_M nhanh hơn BF16 khoảng 2.5 lần và nhanh hơn Q8_0 khoảng 48 %. Quant **không tăng tốc prefill**: pp512 đo được 243 / 213 / 390 t/s, chênh lệch nằm trong nhiễu và thứ tự không đơn điệu theo mức quant (Q8_0 thấp hơn BF16), đúng với lý thuyết: quant làm nhỏ trọng số phải đọc mỗi bước decode, không làm nhỏ phép tính của prefill. Q4_K_M vượt cửa 1 rất sát (top-1 85.39 % so với ngưỡng 85 %) nhưng **trượt cửa 3** vì tụt 16.67 điểm % (17/30 so với 22/30 của BF16), vượt xa ngưỡng 5 điểm %. Q8_0 gần như không mất gì: KLD 0.0013, top-1 97.60 %, và 22/30 câu tiếng Việt bằng BF16.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Open-loop Poisson (request đến theo nhịp riêng, không chờ nhau), 20 request mỗi mức rate, cùng một chuỗi đến cho mọi mức (seed 22), prefix chung đã warm-up vào cache của mọi slot. SLO ghi trước khi đo: **TTFT p95 ≤ 5 s, ITL ≤ 100 ms**. Bốn mức rate 0.05 / 0.1 / 0.2 / 0.4 req/s cho mỗi `-np` 1 / 2 / 4.

| -np | rate (req/s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | goodput (req/s) | ổn định |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.05 | **4.92** | 72 | 101 | 0.045 | có |
| 1 | 0.10 | 7.03 | 72 | 109 | 0.073 | có |
| 1 | 0.20 | 9.57 | 62 | 90 | 0.116 | có |
| 1 | 0.40 | 13.84 | 57 | 71 | 0.060 | có |
| 2 | 0.05 | 4.96 | 78 | 194 | 0.030 | có |
| 2 | 0.10 | **4.85** | 105 | 187 | 0.044 | có |
| 2 | 0.20 | 10.70 | 145 | 213 | 0.038 | có |
| 2 | 0.40 | 25.28 | 176 | 314 | 0.000 | có, 1 lỗi |
| 4 | 0.05 | 2.30 | 69 | 292 | 0.030 | có |
| 4 | 0.10 | **4.50** | 131 | 248 | 0.039 | có |
| 4 | 0.20 | 5.80 | 232 | 489 | 0.000 | có |
| 4 | 0.40 | 7.13 | 261 | 358 | 0.000 | có |

Knee theo riêng TTFT (cách starter tính): `-np 1` = **0.05**, `-np 2` = **0.1**, `-np 4` = **0.1** req/s. Tuy nhiên SLO có **cả ITL ≤ 100 ms**. Nếu đọc theo ITL p95 thì **không cấu hình nào đạt đủ ở 0.1 req/s** (`-np 1` 109 ms, `-np 2` 187 ms, `-np 4` 248 ms). Ngay ở 0.05 req/s, `-np 2` và `-np 4` cũng đã vượt ITL p95 (194 / 292 ms); chỉ `-np 1` gần đạt (ITL p95 101 ms, p50 72 ms). Vì vậy knee thực dụng dưới SLO là **0.05 req/s với `-np 1`**, và goodput tại đó là 0.045 req/s, cao nhất trong ba cấu hình (`-np 2`/`-np 4`: 0.030).

Giá của việc thêm slot hiện rõ trong ITL: ở cùng 0.1 req/s, ITL p95 tăng 109 → 187 → 248 ms khi `-np` 1 → 2 → 4; ở 0.05 req/s tăng 101 → 194 → 292 ms. Thêm slot không làm rate đạt SLO tăng thêm, chỉ chia sức CPU ít ỏi của laptop cho nhiều request hơn và làm mỗi bước decode chậm đi. Vì vậy khuyến nghị `-np 1`.

![Knee](../results/sweep.svg)

## Giới hạn

Đây là **Qwen3-0.6B**, không phải Qwen3-8B của đề, vì máy chỉ có CPU và ~16 GB RAM; với 8B, mỗi request lâu hơn nhiều lần nên knee sẽ thấp hơn và thứ tự các `-np` có thể khác. Máy CPU-only, có quạt và có thể throttle: TTFT có vài outlier lớn (ví dụ một request 10.5 s ở mức 0.05 req/s của `-np 1`), nên p95 của 20 request (giá trị thứ 19) khá nhạy với nhiễu; các mức rate chỉ có 20 request và thang rate khá thô (0.05–0.4). Tập KLD nhỏ: 8 chunk × 512 token, base logits tự tính từ BF16 thay vì file GV cấp; 30 task tiếng Việt chỉ đủ thấy chênh lệch lớn (1 câu = 3.33 điểm %). Cửa 2 (needle ở context dài) chưa đo. Kết quả Task 2 có dấu hiệu thermal: B-reuse 256 chậm 20–30 s trong 8 lượt đầu rồi xuống 12–14 s dù `prompt_n` không đổi, nên chỉ nên so trong cùng một lượt đo. SLO 5 s / 100 ms được chọn vì máy CPU-only; đây là SLO đã ghi trước khi đo, không phải ngưỡng chỉnh sau khi thấy số.
