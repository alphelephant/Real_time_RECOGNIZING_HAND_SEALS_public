# WiLoR-mini 實驗

測試 [WiLoR-mini](https://github.com/warmshao/WiLoR-mini) 能不能取代 MediaPipe，處理兩手疊在一起時抓不到手的問題。
主程式（`src/`）不依賴這個資料夾。WiLoR 的即時抽取在 `src/perception_wilor.py`。

## 環境

安裝方式見 repo 根目錄 README 第 1 節（套件版本在 `requirements-wilor.txt`）。全組用同一個環境（名稱隨意），錄影、抽關鍵點、訓練、app、tests 都在裡面跑。

* WiLoR-mini 的 `setup.py` 要求 torch<=2.5。實際原因是 torch 2.6 起 `torch.load` 預設 `weights_only=True`，讀 ultralytics 的 `detector.pt` 會失敗（`wilor_final.ckpt` 沒問題，12-13 實測）。`perception_wilor.load_pipeline()` 會設定 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 繞過，所以 RTX 50 系列可以用 torch 2.7.1 cu128（組員實測可以用）。
* `pip check` 會回報兩個問題，都是故意的：
  * mediapipe 缺 `opencv-contrib-python`：專案沒有用到 contrib 才有的功能。
  * wilor-mini 要求 torch<=2.5：見上一點。
* 之後在這個環境裝任何東西，先加 `--dry-run` 確認不會換掉 torch 或多裝一份 opencv。
* 速度：WiLoR 在 RTX 4050 上約 56–73 ms/frame，用 CPU 約 1.1 s/frame，無法即時使用。一個 process 約用 1.4 GB VRAM。
  筆電的電源模式會影響很大：同一台筆電在某些狀態下會慢到約 150 ms/frame。
* 12-11 確認過：MediaPipe 在這個環境的結果和原本的 Python 3.13 環境完全相同；CNN 可以訓練；app 的兩種 tracker 都能跑。12-13 起 `tests/` 也在這個環境跑。

第一次執行時會從 Hugging Face 下載模型，約 2.6 GB，存到 `site-packages\wilor_mini\pretrained_models\`。
裡面包含 MANO 手模型。MANO 的授權只限非商業用途，WiLoR 本身是 CC BY-NC-ND。

## webcam demo

```
python experiments\wilor\live_demo.py
```

畫面會顯示手框（紅色是右手、藍色是左手，旁邊的數字是偵測信心）和 21 個關鍵點。
左上角顯示偵測時間、關鍵點時間、fps，以及從拿到畫面到顯示的延遲。

| 按鍵 | 功能 |
|-|-|
| P | 切換 full（偵測＋關鍵點）／box（只偵測） |
| K | 關鍵點顯示開／關 |
| M | 鏡像顯示開／關 |
| Q / ESC | 離開 |

在 RTX 4050 上用 fp16 跑 p01 tiger 的一格畫面：偵測約 13 ms，兩隻手的關鍵點約 56 ms。

## 顏色順序：要給 BGR

WiLoR-mini 的 README 寫輸入要給 RGB，但模型的 `forward` 第一步就會把顏色通道反轉（`x.flip(dims=[-1])`）。ultralytics 收到 numpy 陣列時，也是當成 BGR 處理。所以實際上應該直接給 OpenCV 讀進來的 BGR 畫面。
在 4 個疊手的 take 上試過：BGR 比 RGB 兩隻手都抓到的比例略高，關鍵點晃動也比較小（0.030 對 0.037 palm）。`live_demo.py` 和抽取程式都已經改成用 BGR。

## 離線重抽 landmarks

抽取程式已經從這裡移到 `src/extract_wilor.py`，是正式流程，用法見 repo 根目錄的 README。
當初跑 p01、p06 用的是下面這行。現在要另外存 `diag/`（比較腳本會用到）的話，要加 `--diag`：

```
python src\extract_wilor.py --persons p01 p06 --diag experiments\wilor\diag
```

* 讀 `data/raw/<stem>.mp4`，輸出 `data/landmarks_wilor/<stem>.npz`，格式和 `data/landmarks/` 相同。`t_ms` 直接從 MediaPipe 的檔案複製，所以 `data/labels/` 可以直接共用。
  * 執行前會確認影片的 frame 數等於 `len(t_ms)`，p01、p06 全部相符。
* 座標換算（細節見檔頭說明）：
  * x、y 換成 0–1。
  * z 算成相對手腕的深度，單位和 x 相同。和 MediaPipe 的 z 相關係數 0.82，數值大約是它的 1.5 倍。
  * world 是減掉手腕後的公尺。
  * score 是偵測信心。
* 同一隻手如果偵測到兩個框，只留信心最高的那一個。
* `experiments/wilor/diag/<stem>.npz`（`--diag`）存去重之前的所有偵測框和每格的處理時間，給比較腳本用。
* 已經抽過、而且和 MediaPipe 檔的 `t_ms` 一致的 take 會跳過；影片重錄過（`t_ms` 不同）就會重抽。
* 每個 worker 是一個獨立的 process，各自把模型載到 GPU。3 個 worker 跑 p01＋p06 的 60 個 take 約 9.5 分鐘。

## 訓練模型、接進 app

```
:: 訓練（設定和 cnn_w500_relabel 相同，只換資料夾）
python src\cnn.py --window 500 --landmarks-dir data\landmarks_wilor --final models\cnn_w500_wilor.pt

:: 即時 demo（預設模型見 config/app.yaml）
python src\app.py --tracker wilor
```

* `src/perception_wilor.py`：`WiLoRTracker`，介面和 `perception.HandTracker` 一樣。`src/extract_wilor.py` 也用它，所以離線抽出來的資料和即時算出來的完全一致。
* `perception.py`、`collect.py`、`cnn.py` 都是用到時才 import mediapipe／sklearn（當初 WiLoR 環境還沒裝這兩個）。
* `--tracker wilor` 時，攝影機改在另一個 thread 讀、只保留最新一格，避免延遲越積越多。狀態列會顯示：
  * `hand`：抽關鍵點的時間（ms）。
  * `cnn`：分類的時間（ms）。
  * `lag`：從拿到畫面到顯示的延遲。

## 和 MediaPipe 比較

```
python experiments\wilor\compare_landmarks.py --md out.md
```

這支只需要 numpy。指標的定義寫在檔頭；結果整理在 `document/WiLoR vs MediaPipe 比較 2026-12-11.md`（不在 repo 裡）。
