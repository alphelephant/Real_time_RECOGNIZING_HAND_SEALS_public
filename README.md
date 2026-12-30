# Real_time_RECOGNIZING_HAND_SEALS
ML終末投影  
# 怎麼錄訓練資料

## 1. 環境（2026-12 起改用 WiLoR）

手部關鍵點改用 [WiLoR](https://github.com/warmshao/WiLoR-mini)（兩手疊在一起時，比 MediaPipe 更能抓到兩隻手）。
用 Python 3.10 環境（環境名稱隨意），錄影、抽關鍵點、訓練、demo、tests 都在裡面跑。這個環境同時有 MediaPipe 和 WiLoR，demo 用 `--tracker` 選要用哪個（第 7 節）。
每台電腦只有**裝 torch 的那一行**不一樣，其他步驟都相同。

**硬體需求**
應該是這樣，不保證正確。  
* **WiLoR 即時 demo 要 NVIDIA 顯卡**。沒有的話（例如 Mac），demo 用 `--tracker mediapipe`；抽訓練資料可以用 `--cpu`，只是慢很多（見第 6 節）。
* **RTX 50 系列**：要用 torch 2.7.1（cu128），見下面第 1 步。
* 硬碟：整個環境約 **8 GB**。其中 torch 約 4.3 GB；WiLoR 的模型約 2.5 GB，第一次執行時會自動從 Hugging Face 下載。
* 要先裝好 git（下面有兩個套件要直接從 GitHub 裝）。

**安裝**：要照順序一步一步跑，不能只跑一次 `pip install -r`。原因寫在 `requirements-wilor.txt` 的開頭。前兩行conda的部分取決於有沒有conda，沒的話就...自己研究一下(X  

```
conda create -n <環境名稱> -c conda-forge python=3.10
conda activate <環境名稱>

# 1. torch：依你的電腦選一行（要最先裝）
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121   # NVIDIA（RTX 40 系列以前）
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128   # NVIDIA RTX 50 系列
python -m pip install torch==2.5.1 torchvision==0.20.1                                                       # Mac（Apple Silicon）

# 2.–5. 每台電腦都一樣
python -m pip install --no-build-isolation git+https://github.com/mattloper/chumpy@580566eafc9ac68b2614b64d6f7aaa84eebb70da
python -m pip install -r requirements-wilor.txt
python -m pip install --no-deps git+https://github.com/warmshao/WiLoR-mini@ebec42f94c389070cdd7dda6fd1bf0b4a659c960
python -m pip install --no-deps mediapipe==1.2.3
```


**檢查**：

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python src/app.py --check
python -m pytest -q tests
```

* 第一行：NVIDIA 會印出 torch 版本、`True` 和顯卡名稱。印出 `False` 的話，表示用不了 GPU：可能是筆電開了省電模式，或第一步裝成了 CPU 版的 torch。Mac 印出 `False` 是正常的。
* 第二行：載入 MediaPipe、模型和驗證規則後就結束，最後印出 `check OK`。有 NVIDIA 顯卡的話再跑一次 `python src/app.py --tracker wilor --check`（第一次會下載 WiLoR 模型）。
* 第三行：跑全部的 tests。

**注意**

* 這個環境之後**不要隨便 `pip install` 其他東西**。真的要裝，先加 `--dry-run` 看清單，確認不會換掉 torch，也不會多裝一份 opencv（兩份 `cv2` 會互相打架）。
* `pip check` 會回報下面兩個問題，都是故意的，不用理：
  * mediapipe 缺 `opencv-contrib-python`。
  * wilor-mini 要求 `torch<=2.5`。
* 錄影的 `collect.py` 還是用 MediaPipe（`models/hand_landmarker.task` 已經在 repo 裡）。WiLoR 的關鍵點是錄完之後再另外抽（第 6 節）。
* 授權：WiLoR 是 CC BY-NC-ND，MANO 手模型只限非商業用途，偵測器用的 ultralytics 是 AGPL-3.0。報告要註明。

## 2. 開始錄

在 repo 根目錄執行（`pXX` 換成你的人員編號）：

```
python src/collect.py --person pXX
```
- p01已被使用  

## 3. 操作流程

| 畫面 | 做什麼 | 按鍵 |
|-|-|-|
| **選單** | 選要錄的手勢和角度，右側會顯示每個組合已經錄了幾次 | `↑↓`/`W S` 選手勢、`←→`/`A D` 選角度、`SPACE` 開始、`U` 刪掉這個組合最後一次錄的、`Q` 離開 |
| **倒數** | 3 秒，準備好 | — |
| **錄影** | 手放鬆 → 舉起來結印 → **停住約 1~2 秒** → 放開 → 按 `SPACE` 停止 | `SPACE` 停止（8 秒後自動停）、`ESC` 取消 |
| **檢查（review）** | 手動切畫面 | 見下面 |

### 檢查畫面

每段錄影會被切成五段：`nothing ｜ transition ｜ 印 ｜ transition ｜ nothing`

* **印**（綠色）：手勢擺好、停住的那段。自動抓「手停下來」的時間。
* **transition**（橘色）：手舉起來、組合手指、放開的過程。
* **nothing**（灰色）：手還沒入鏡、已經離開，或是手伸去按空白鍵。

| 按鍵 | 功能 |
|-|-|
| `SPACE` | 播放／暫停 |
| `A D` 或 `←→` | 前後一幀 |
| `[` `]` | 把目前這一幀設成**印**的開始／結束 |
| `,` `.` | 把目前這一幀設成 **nothing 的邊界**（手開始舉起／放下結束的位置） |
| `R` | 回到自動切的範圍 |
| `ENTER` | 存檔 |
| `X` | 不要這段，重錄 |
| `ESC` | 不要這段，回選單 |

### 修改已經存好的 take

在選單選好手勢和角度後按 `E`，會用同一個檢查畫面打開這個組合已存的 take，畫面上是當初存的切分，可以用 `[` `]` `,` `.` 修改。差別：

| 按鍵 | 功能 |
|-|-|
| `ENTER` | 覆寫這個 take 的 `labels/*.csv`，然後自動打開下一個 take |
| `N` `P` | 下一個／上一個已存的 take（順序：手勢 → 角度 → 編號） |
| `ESC` | 回選單 |

* 有改過還沒存的時候，`N`、`P`、`ESC` 要**連按兩次**才會放棄修改並離開。
* 影片和關鍵點不會被改，只更新 `labels/*.csv`，以及 `landmarks/*.npz` 裡 meta 的 `label_source`（改成 `manual`）。
* 只想修標註、不錄影的話，可以不開相機：
  ```
  python src/collect.py --person pXX --edit
  ```
  這時選單按 `SPACE` 或 `E` 都是打開 take。
* 本機沒有影片（例如修別人的 take）時，只會畫出手部骨架。能看影片的話，建議還是由錄的人自己修。


## 4. 要錄什麼

`config/recording_script.yaml` 決定選單裡的項目：12 個印＋非印手勢（`ya`、`good`、`random`），每個項目錄三個角度：

* `front`：正對鏡頭
* `left`：身體往**自己的左邊**轉約 30 度
* `right`：身體往**自己的右邊**轉約 30 度

每個（手勢, 角度）的目標次數是 `reps_per_angle`（目前 2 次）。



## 5. 錄好之後

每段錄影會存三個同名的檔案，例如 `p02_tiger_front_01`：

| 檔案 | 內容 | 要不要推上 GitHub |
|-|-|-|
| `data/raw/*.mp4` | 原始影片 | 目前 `.gitignore`  |
| `data/landmarks/*.npz` | MediaPipe 抓到的手部關鍵點 | 要 |
| `data/labels/*.csv` | 標註（`start_ms,end_ms,label`） | 要 |
| `data/landmarks_wilor/*.npz` | WiLoR 抓到的手部關鍵點（第 6 節產生） | 要 |

照下面「推送步驟」開一個 branch（例如 `data/p02`），把 `landmarks/`、`labels/`、`landmarks_wilor/` 推上去，發 PR 到 `test`。

## 6. 用 WiLoR 抽關鍵點

訓練用的是 `data/landmarks_wilor/`。每個人用**自己本機的影片**抽自己的資料，在 repo 根目錄執行：

```
python src/extract_wilor.py --persons pXX
```

* 需要 `data/raw/pXX_*.mp4`（只在錄的人電腦上），以及 `data/landmarks/pXX_*.npz`（git 上就有）。`t_ms` 是從後者複製的，所以 `data/labels/` 不用重切。
* 每個 take 抽完會印一行，例如 `p02_tiger_front_01: 140 frames, 15 s, both hands in 97% of frames`。
* 已經抽過的 take 會自動跳過。錄了新的 take，或重錄了某個 take，就再跑一次同一行，它只會處理有變動的部分。
* 速度：一個人 45 個 take 大約 5,000–6,000 frame。
  * NVIDIA GPU：大約 5–10 分鐘（RTX 4050 筆電用 3 個 process 的實測）。
  * 沒有 NVIDIA GPU：加 `--cpu`，一格約 1 秒，**大約 1.5–2 小時**，可以掛著跑。
* 如果出現 `ERROR video has N frames, landmark file has M`，表示影片和關鍵點檔對不起來，那個 take 不會存。請回報。
* 抽完照第 5 節推上去。只要加 `data/landmarks_wilor/pXX_*`，不要動別人的檔案。

## 7. 即時 demo（app.py）

在 repo 根目錄執行：

```
python src/app.py                          # MediaPipe（不需要 GPU）
python src/app.py --tracker wilor          # WiLoR（需要 NVIDIA GPU 才跑得動）
python src/app.py --kind cnn --model models/<模型>.pt   # 指定分類器和模型
```

* `--tracker`：手部關鍵點用 `mediapipe` 或 `wilor`。
* `--kind`：分類器種類（`src/classifier.py` 的 `CLASSIFIERS`，目前有 `cnn`）。
* 沒給 `--model` 時，用 `config/app.yaml` 裡這個 tracker＋分類器的預設模型。
* **模型要和 tracker 用同一種關鍵點訓練**（MediaPipe 的模型配 MediaPipe）。配錯不會報錯，只會默默變不準，所以 app 會直接拒絕啟動；真的要試就加 `--force`。
* 驗證器：會用 `config/app.yaml` 裡這個 tracker 的規則檔，在最高的類別下面顯示 OK 或 CHECK＋提示。只是提示，不會影響 FSM 的判定。按 `V` 開關，`--rules ""` 關掉。規則檔不存在或關鍵點種類不同時，會自動關掉驗證器。
* 術完成時，特效從雙手的位置發出（`src/effects.py`），術名像字幕一樣出現在畫面下方。火、水、風、土、雷各有一套配色和畫法，每個術再有自己的樣子（例如豪火球是火球、水牢是包住雙手的水球、千鳥會跟著手移動）。`config/jutsu.yaml` 新增的術如果 `effects.py` 的 `KEYWORDS` 裡沒有，就用術名第一個字（火／水／風／土／雷）的預設樣子。
* **術的分數**：完成一個術時，每個印都有 0–100 分（coaching 的評分，取停留中最好的 300 ms，需要驗證器的規則檔）。術的總分 = 0.65 × 最差的印 + 0.35 × 速度分；速度分看平均每個印花幾秒（每個印的時間加起來除以印數）：1 秒以內 100 分，3 秒以上 0 分。最後一個印要停住 0.7 秒（`settle_ms`）才判定，免得用手還在移過來時的低分；中途放開就馬上判定。總分 75 分以上才播特效。還不到 75 分時，最後一個印繼續停住最多可再等 1 秒修正；放開或時間到還是低於 75 分就不播特效，改在畫面中間顯示「結印失敗」2 秒。不管成功或失敗，結果都顯示在「已結印」裡 5 秒：每個印下面是它的分數（精簡版面在印的後面），「已結印」旁邊是成功／失敗和總分，右邊是時間（`速度 2.4s`，只顯示時間，不顯示速度分）。所有影響分數的參數（門檻、速度、等待時間、扣分的嚴格程度…）都在 **`config/score.yaml`**，改完重開 app 就生效；說明見 `docs/coaching.md` 的「調整分數」。
* **剩餘時間**：放開一個印之後，要在 3 秒內（`config/tracker.yaml` 的 `timeout_ms`）結下一個印，不然已結印會清掉重來。「已結印」旁邊的進度條（精簡版面在下方黑色欄位的上緣）就是剩下的時間：停住印時是滿的，放開後開始減少，綠 → 黃 → 紅。
* 兩種版面，按 `V` 切換：
  * 完整（預設）：右側欄有所有類別的機率、驗證器提示、已結印。
  * 精簡：攝影機畫面，右上角的小框是機率前三高的類別和 FPS；已結印和正在停留的印在畫面下方的黑色欄位。驗證器在這個版面關閉。
* **Coaching 模式**：按 `C` 進入，從 12 印的選單選一個（`1`–`9`、`0`、`-`、`=`），顯示 0–100 分、修正提示和疊在手上的正確手型。`M` 回選單、`N`／`B` 換印、選單按 `J` 學整個術式（逐印跟練，再從頭結一次判定通過與否）、`G` 手型引導開關、`C` 回一般模式。評分怎麼算、檔案怎麼重做：[docs/coaching.md](docs/coaching.md)。
* 按鍵：`R` 全部重設、`V` 切換版面、`C` coaching、`t`／`T`（Shift）預覽 `jutsu.yaml` 裡下一個／上一個術的特效、`Q`／`ESC` 離開。
* `python src/cnn_live.py`：只看 CNN 每個類別的機率（沒有 FSM），一樣有 `--tracker`、`--model`、`--rules`。

**加新的分類器（例如 MLP）**：照 `src/classifier.py` 開頭的說明寫一個 class，加進 `CLASSIFIERS`，再把預設模型寫進 `config/app.yaml`。之後就能用 `--kind mlp`。
# 系統架構

```
訓練資料 + 標籤 ─► p ─► 訓練 ─► m

webcam ─► p ─► m ─► FSM（時序處理） ─► 術名、分數、回饋

p   = WiLoR 抓雙手關鍵點（src/perception_wilor.py；錄影時用 MediaPipe）→ normalize 成向量
m   = 分類器：每幀輸出 12 印 + no_seal + transition 的機率
FSM = SealTracker（逐幀機率 → 印事件）+ JutsuMatcher（印的順序 → 術）
```

# 專案結構

```
[] <-- 乖乖  
root/
├── src/
│   ├── schema.py        # 共用資料型別（HandPose、SealEvent…），模組之間的介面
│   ├── config.py        # 類別清單、資料路徑、讀 config/ 的設定、特徵版本號
│   │
│   │  ── p：前處理 ──
│   ├── perception.py    # MediaPipe：影像 → 雙手關鍵點（錄影用）
│   ├── perception_wilor.py  # WiLoR：影像 → 雙手關鍵點（訓練資料、demo 用）
│   ├── extract_wilor.py # 錄好的影片 → data/landmarks_wilor/
│   ├── features.py      # normalize()：關鍵點 → m 的輸入向量；motion()；augment()
│   │
│   │  ── 訓練資料 ──
│   ├── sources.py       # CameraSource（webcam）／ReplaySource（讀錄好的關鍵點）
│   ├── collect.py       # 提示式錄製：照腳本提示、存影片＋關鍵點＋提示紀錄
│   ├── labels.py        # 標註讀寫、用移動速度自動切段、查某時間點的標籤
│   ├── dataset.py       # 關鍵點檔＋標註檔 → (X, y, person_id)
│   │
│   │  ── m：分類器 ──
│   ├── classifier.py    # SealClassifier 介面（predict_proba），各種模型都包在這個介面下（加新模型的說明在檔頭）
│   ├── train.py         # 訓練 m，存到 models/
│   ├── evaluate.py      # 逐幀評估：leave-one-person-out、macro-F1、confusion matrix
│   │
│   │  ── FSM：時序處理 ──
│   ├── tracker.py       # SealTracker：逐幀機率 → 印事件
│   ├── jutsu.py         # JutsuMatcher：印事件 → 術
│   ├── verify.py        # 每個印的姿勢規則和提示
│   ├── coach.py         # coaching：規則＋分類器機率＋雙手位置 → 分數
│   ├── guide.py         # coaching：正確手型（素描風、張開→結印的循環動畫）疊在使用者手上
│   ├── lesson.py        # coaching：術式教學（跟練 → 測驗 → 通過與否）
│   ├── tune_fsm.py      # 用連續結印影片重播 m+FSM，調參數、算序列指標
│   │
│   ├── app_config.py    # demo 的預設模型／規則檔（config/app.yaml），以及模型和 tracker 是否相符的檢查
│   ├── effects.py       # 術的特效（依屬性和術式）、中文字型與文字繪製
│   └── app.py           # 即時 demo（第 7 節）
│
├── config/              # 不用改程式就能調的數值
│   ├── recording_script.yaml  # 錄製腳本：提示順序、次數、停留秒數
│   ├── tracker.yaml           # FSM 參數：門檻、min_hold、timeout…
│   ├── app.yaml               # demo 的預設模型和驗證規則檔（依 tracker 分）
│   ├── score.yaml             # 所有影響分數的參數：及格分、扣分嚴格程度、速度、等待時間…
│   └── jutsu.yaml             # 術名 → 印的順序
│
├── data/                # 同一段錄影用同一個檔名對應，例如 p03_tiger_r2
│   ├── raw/             # 原始影片（會拍到臉，只放本機，不上傳）
│   ├── landmarks/       # MediaPipe 抽出的關鍵點（.npz），錄影時產生
│   ├── landmarks_wilor/ # WiLoR 抽出的關鍵點（.npz），extract_wilor.py 產生，訓練用這個
│   └── labels/          # 標註（.csv：start_ms, end_ms, label）
│
├── models/              # train.py 訓練出的模型（權重＋scaler＋特徵版本號）
├── notebooks/           # 只放資料分析和畫圖，核心邏輯一律從 src/ import
├── tests/               # features、tracker、jutsu 的單元測試
└── requirements-wilor.txt  # 全組固定的套件版本（安裝順序見第 1 節）
```



# git 指令
- 建立分支：
  - git branch [分支名稱]：單純建立新分支。
  - git checkout -b [分支名稱]：建立並切換到新分支。
- 切換分支：
  - git checkout [分支名稱]：切換回舊分支。
- 查看分支：
  - git branch：顯示所有分支，目前位置會標記為星號 (*)。
- 推送分支到 GitHub：
  - git push origin [分支名稱]：將本地分支推送到 GitHub 遠端儲存庫。
- 合併分支：
  - git checkout master：先切換回目標分支（例如 master）。
  - git merge [要被合併的分支]：將其他分支的變更合併進來。
- 刪除分支：
  - git branch -d [分支名稱]
- 要將本地分支推送到 GitHub 並發起 Pull Request (PR)，請依序執行以下步驟：
  1. git add .
  2. git commit -m "你的提交訊息"
  3. git push origin <你的分支名稱>
  4. 到github專案網頁
  5. 到剛push的 branch 點擊 Pull requests 頁籤。
  6. 輸入完成內容
  7. 點擊create pull request
  8. 負責檢查的人確認無誤後可以讓branch merge上去
- 在分支上新增一個分支:
  1. 假設你原本新增的分支叫 feature-A，你想從它再分出 feature-A-v2：
     - git checkout feature-A
  2. 建立並切換到新分支:  
     - git checkout -b feature-A-v2  
  3. 推送到 GitHub:  
     - git push -u origin feature-A-v2  

# 推送步驟
1. 寫新的功能就開一個新的branch
2. 把自己的寫的東西push上去
3. 發起pull request, target 為**test**
4. 找個人來確認後merge
5. test 確認沒問題後再 merge 到 main
6. 結個印讓code會跑，或是讚美歐姆尼賽亞讓機魂大悅
