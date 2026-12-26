# CPU vs GPU Matrix Multiplication Benchmark
計算機結構 Chapter 7：矩陣乘法與平行運算效能比較。

## Google Colab（推薦）
1. 上傳 `benchmark.ipynb` 至 Colab。
2. 執行階段 → 變更執行階段類型 → 選擇 GPU（例如 T4）。
3. 全部執行。Notebook 已內嵌完整程式，不需上傳其他檔案。
4. 最後一格下載 benchmark_output.zip。

## VSCode
使用 Python 3.10–3.12 建立虛擬環境，安裝 `pip install -r requirements.txt`。GPU 需要相容的 NVIDIA 驅動與 CUDA 版 PyTorch；依 https://pytorch.org/get-started/locally/ 選擇安裝指令。

```bash
python benchmark.py
python benchmark.py --sizes 32 64 128 --repeats 3 --warmup 1 --cpu-only --output smoke_test
```

## 方法
相同 FP32 輸入，固定亂數種子 42，預熱 5 次，測量 20 次平均值。CPU 使用 PyTorch 預設執行緒數（可用 --threads 設定）。GPU compute 計時包含 Python 呼叫、輸出配置及同步，不含輸入傳輸；end-to-end 包含兩個輸入 H2D、矩陣乘法、輸出 D2H。GPU 每次測量前後同步。停用 TF32。GFLOPS 使用近似 2N³ / 秒 / 10⁹。Speedup = CPU 時間 / GPU 時間。allclose 使用 rtol=atol=1e-4，另記錄最大與平均絕對誤差。

## 輸出
output/benchmark_results.csv、environment.json、figures/execution_time.png、gflops.png、speedup.png（僅 GPU 可用時）。無 CUDA 時僅輸出 CPU 結果，不捏造 GPU 資料。Colab 硬體及負載可能變動，結果僅代表該環境；不保證 GPU 一定較快。此專案比較 PyTorch 最佳化函式庫，不是自行實作 GPU kernel，也不是直接測量硬體峰值。

## 已完成的實驗結果
Google Colab：Intel Xeon @ 2.00 GHz（1 執行緒）、Tesla T4、FP32、20 次測量、5 次預熱。以下為實際測量結果，非示意資料。

| N | CPU (ms) | GPU (ms) | GPU 含傳輸 (ms) | Speedup | E2E Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.0047 | 0.0377 | 0.0876 | 0.1241 | 0.0534 |
| 64 | 0.0094 | 0.0676 | 0.1129 | 0.1390 | 0.0833 |
| 128 | 0.0351 | 0.0394 | 0.1631 | 0.8909 | 0.2152 |
| 256 | 0.2935 | 0.0706 | 0.3875 | 4.1583 | 0.7574 |
| 512 | 2.1219 | 0.1562 | 1.1530 | 13.5870 | 1.8404 |
| 1024 | 17.7251 | 0.8601 | 3.7095 | 20.6070 | 4.7783 |
| 2048 | 133.0002 | 6.0764 | 13.7182 | 21.8878 | 9.6952 |
| 4096 | 1289.1294 | 30.8716 | 92.2099 | 41.7578 | 13.9804 |

8 組數值驗證皆通過。GPU 純運算自 N=256 起較快，含傳輸自 N=512 起較快（限本次測試規模）。最大加速比分別為 41.76× 與 13.98×。CPU 僅使用一個執行緒，不能視為所有 CPU 配置的比較。

- [完整數據 CSV](output/benchmark_results.csv)
- [實驗環境](output/environment.json)

![Execution time](output/figures/execution_time.png)

![Speedup](output/figures/speedup.png)

![GFLOPS](output/figures/gflops.png)
