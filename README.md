# NTUEE 自動控制實驗 — Final Project 操作指南

> **新接手組員請先看 [`HANDOUT_README.md`](HANDOUT_README.md)**（含環境安裝 `requirements.txt`、交接進度與 5 分鐘開飛指引）。  
> **懶人用法：雙擊 [`run_final.bat`](run_final.bat)（或在 `Final\` 執行 `.\run_final.bat`）**，所有 **模擬 / 校正 / 實飛 / MATLAB 出圖** 全部按數字選單就能完成，幾乎不需要打終端指令。  
> 所有參數統一在 [`config.yaml`](config.yaml) 調整（已標註 `實飛` / `僅模擬` / `飛後分析`）。

---

## 一、 30 秒極速流程

### 路徑抽取核心升級（不寫死圓/方、無 BFS、自動轉角圓滑化）
- **`theme1`（任意封閉形狀通用）**：不再區分 `circle` / `square`，直接依攝影機畫面抽取任意封閉紅帶中線（距離場零等位線 + 自動貼齊紅帶內白色中線），就算腳架或看板傾斜有透視變形也能精準貼合。
- **`theme2_race`（開放單向軌跡）**：使用骨架細化 + 毛刺修剪 + 切線導引鏈追蹤（無 BFS）抽取 S 型中線，並自動偵測藍方塊 B/C 與黑色障礙物。
- **紅帶內轉角圓滑化＋固定物理點距**：兩種模式共用 `waypoint_spacing_cm`（預設每 `2.5 cm` 一點，不再寫死 180 點）與 `corner_smooth_cm` / `corner_smooth_max_offset_cm`，自動將 90° 尖直角圓滑成過彎弧線並保證全程留在紅帶內，減少轉角煞車、縮短完賽時間（設 `0` 可關閉）。

### 在家沒場地練習（免相機、免無人機）
- **看模擬飛行**：選 **`4`**（圓形照片，跑統一 `theme1`）、**`5`**（方形照片，跑統一 `theme1`）、**`6`**（主題 2 賽道照片）或 **`7`**（合成牆：可選圓 / 歪斜方 / 五邊形）→ 按 **`SPACE`** 起飛；主題 2 進雷射階段後用**滑鼠**當雷射筆。
- **練習校正流程**：選 **`10`** / **`11`** / **`12`** 時在來源輸入 **`p`**，即可用 `realPhotos/` 照片練習且不會改到 `config.yaml`。

### 去 R422 實飛照這 6 步按
1. **架腳架＋插 USB 相機** → 選 **`10`**（Enter 用實機鏡頭）框出白板 **`ROI`**，按 `ENTER` 存檔。
2. **量比例尺** → 選 **`11`**（連按兩次 Enter 用實機鏡頭＋`150 cm`）點兩端點，按 `S` 存 **`px2cm`**。
3. **調顏色遮罩** → 選 **`12`**（Enter 用實機鏡頭）依序檢查 `red` / `blue` / 雷射筆 `laser_red` 或 `laser_green`，按 `S` 直接存進 `config.yaml`。
4. **不開無人機檢查鏡頭與追蹤** → 選 **`9`**，確認**青色理想路徑**貼合白線（與黃色起步方向箭頭）、手持飛機晃動＋靜止 3 秒綠框不會亂飄或吃陰影。
5. **連 `TELLO-xxxxxx` Wi-Fi**（關掉常用 Wi-Fi 自動連線）→ 選 **`8`**，檢查 `192.168.10.x`、`UDP RTT` 與 `WASD` 方向沒反（`L` 降落）。
6. **無人機放牆前 60~80 cm、機頭朝牆、人員退開** → 選對應實飛關卡：
   - **`1`**：主題 1 封閉軌跡循跡（鏡頭對準圓形、方形、歪斜看板或任意封閉形狀皆直接起飛）
   - **`2`**：主題 2 計時賽（循跡 A→B ＋ 雷射導引 B→C ＋ 平台 D 降落）
   - 開窗學完背景約 1 秒後按 **`SPACE`** 起飛，繞完自動降落停止。

> **緊急 / 控制熱鍵（滑鼠焦點留在 HUD 視窗）**：**`SPACE`** 起飛/手動跳下一階段｜**`B`** 重學背景｜**`L`** 立即降落｜**`E`** 急停切斷馬達｜**`Q`/`ESC`** 降落並存檔離開。

### 飛完寫報告（MATLAB headless 一鍵出圖）
- 選 **`13`**：自動抓最新一筆 [`logs/`](logs/) 資料算時域規格（$t_r, t_s, M_p, e_{ss}$），在該資料夾的 `plots/` 產出 **4 張 300 DPI 圖**與 `metrics_summary.txt`。
- 選 **`14`**：用實飛資料反推真實受控體並重調 PIDF（輸入 `y` 自動寫回 `config.yaml`）。

---

## 二、 `run_final.bat` 選單速查（`0` ～ `16`）

| 編號 | 類別 | 用途 |
| :---: | :--- | :--- |
| **`1`～`2`** | 實飛 | 一鍵實飛：**`1`** 主題 1 任意封閉軌跡（圓/方/自訂） / **`2`** 主題 2 計時賽（強制鎖定 `--live --video camera`） |
| **`3`** | 自訂 | 完全照 `config.yaml` 裡的 `mode / dry_run / video_source` 執行 |
| **`4`～`7`** | 模擬 | 免飛機乾跑：**`4`** 圓照片 (`theme1`) / **`5`** 方照片 (`theme1`) / **`6`** 主題 2 照片 / **`7`** 合成牆（圓/歪斜方/五邊形） |
| **`8`** | 檢測 | Tello Wi-Fi 診斷 + 低延遲手動 RC 試飛 |
| **`9`** | 預覽 | 實機 USB 鏡頭乾跑預覽（不連飛機，專看 ROI / 青線 / 陰影） |
| **`10`～`12`** | 校正 | **`10`** 框 `camera.roi`｜**`11`** 校 `camera.px2cm`｜**`12`** 校 HSV（預設皆實機 `camera`，輸 `p` 可照片練習） |
| **`13`～`15`** | MATLAB | **`13`** 出 4 張報告圖與指標｜**`14`** 實飛 SysID 重調 PID｜**`15`** 飛前 Lab1/Lab3 理論驗證 |
| **`16`** | 整理交接 | 將 Theme 1 / Theme 2 最新實飛影片與數據複製到 [`latest_exp/`](latest_exp/MANIFEST.md)（推 Git 用） |

---

## 三、 現場調參速查（全在 [`config.yaml`](config.yaml)）

| 遇到什麼狀況？ | 改哪個參數？ | 怎麼調？ |
| :--- | :--- | :--- |
| **左右飛反方向（一飛就衝出圈外）** | `drone.axis_mapping.x_sign` | 立刻降落，把 `1` 改 `-1`（或 `-1` 改 `1`） |
| **起飛後太低／太高，離紅線起點太遠** | `drone.initial_up_cm` | 起飛太低可設 `20`～`40`（Tello 最小 20 cm） |
| **左右明顯擺盪 (Overshoot 大)** | `controller.track_pid.x.kp` / `kd` | 降 `kp`（`0.50 -> 0.38`）或升 `kd`（`0.65 -> 0.80`） |
| **偏離後拉不回來、微小誤差不動** | `controller.track_pid.*.kp` / `min_effective_rc` | 升 `kp`（+20%）或把 `min_effective_rc` 調高（`6 -> 8`） |
| **馬達高頻抖動** | `controller.track_pid.*.tf` / `error_deadband_cm` | 加大 `tf`（`0.04 -> 0.07`）或 `error_deadband_cm`（`1.0 -> 2.0`） |
| **想讓直角轉彎更圓滑省時／或更貼尖角** | `vision_track.corner_smooth_cm` / `corner_smooth_max_offset_cm` | 設 `0` 貼緊原直角；調 `6~10 cm` 與 `max_offset_cm: 4~5` 可平滑切彎且不超出紅帶 |
| **彎道切西瓜或轉角甩尾** | `vision_track.lookahead_cm` / `corner_slowdown` | 減小 `lookahead_cm`（`6 -> 4`）、調高 `corner_slowdown`（`0.65 -> 0.8`） |
| **Theme 1 繞行方向或起點想改** | `vision_track.loop_direction` / `loop_start_position` | 方向可改 `"ccw"` / `"cw"`；起點可選 `"bottom"` / `"top"` / `"left"` / `"right"` |
| **飛穩了想在 Theme 2 衝更快** | `vision_track.tangent_feedforward_rc` / `rc_limits` | 調高 `tangent_feedforward_rc`（`8 -> 12`）與 `max_x/max_z` |
| **懸停綠框消失／白牆陰影干擾** | `vision_drone.static_diff_thresh` / `shadow_thresh` | 懸停消失降 `static_diff_thresh`（`26 -> 18`）；吃到陰影降 `shadow_thresh`（`175 -> 145`） |
| **雷射點抓不到或 FPS 低於 15** | `vision_laser.min_brightness_v` / `logging.save_video_raw` | 光點暗把 `min_brightness_v` 降到 `175`；想提速設 `save_video_raw: false` |

---

## 四、 實驗報告 Q1 / Q2 與程式架構參考

- **Q1（不同 $K_p, K_i, K_d$ 影響）**：改 2～3 組 `track_pid` 實飛（或先跑選單 **`14`** 產生 `05_SysID_and_Retune.png`），每次跑 **`13`** 都會自動產出獨立的 `plots/` 與 `metrics_summary.txt`（含 $t_r, t_s, M_p, e_{ss}$）。
- **Q2（實際軌跡與理想路徑比較）**：直接附上選單 **`13`** 產生的 `01_Trajectory_Overlay.png`、`02_Path_Comparison_2D_cm.png` 與 `03_TimeDomain_Response_and_Specs.png`。

---

## 五、 選單編號 `1`～`16` 詳細對照（執行檔案 / 功能 / 輸入 / 輸出）

> 每次由 `1`～`7` 或 `9` 執行 [`main.py`](python/main.py) 後，都會在 `Final/logs/<時間>_<模式>_<sim|live>/` 產生獨立資料夾，內含 `data.csv`、`data.mat`、`bg.jpg`、`raw.mp4`、`hud.mp4`。

| 編號 | 實際執行指令與檔案 | 主要功能 | 輸入（讀取什麼） | 輸出（產出／修改什麼） |
| :---: | :--- | :--- | :--- | :--- |
| **`1`** | `python\main.py --mode theme1 --live --video camera` | **實飛 Theme 1（任意封閉形狀）**：學習背景 → 自動抽紅帶中線/白線＋轉角圓滑 → `takeoff` → PIDF 繞 1 圈 → 自動對位降落 | `config.yaml`、USB 攝影機畫面、Tello UDP `8890` 狀態 | 即時 HUD 視窗、UDP `8889` `rc` 指令、[`logs/`](logs/) 新資料夾（`..._theme1_live/`） |
| **`2`** | `python\main.py --mode theme2_race --live --video camera` | **實飛 Theme 2 計時賽**：S 型紅線 A→B（轉角圓滑） → 雷射導引避障 B→C → 藍方塊 C 下方降落 | 同上 + 紅/綠雷射光點 + 藍色方塊 B/C | 即時 HUD 視窗、UDP `8889` `rc` 指令、[`logs/`](logs/) 新資料夾（`..._theme2_race_live/`） |
| **`3`** | `python\main.py` | **完全依 `config.yaml` 執行**：不覆蓋 CLI 參數，照檔案內的 `mode / dry_run / video_source` 跑 | `config.yaml`、`video_source` 指定來源 | 即時 HUD 視窗、[`logs/`](logs/) 對應模式資料夾 |
| **`4`** | `python\main.py --mode theme1 --dry-run --video "realPhotos\Circle_crop.jpg"` | **實景照片乾跑（Theme 1 圓形實拍）**：用通用封閉演算法＋Lab 1 受控體模型模擬飛 1 圈 | `config.yaml`、`realPhotos/Circle_crop.jpg` | HUD 模擬視窗、[`logs/`](logs/) `..._theme1_sim/`（可接 `13`/`14` 練習分析） |
| **`5`** | `python\main.py --mode theme1 --dry-run --video "realPhotos\Square_crop.jpg"` | **實景照片乾跑（Theme 1 歪斜方形實拍）**：測試透視傾斜適應＋白線對齊＋轉角圓滑過彎 | `config.yaml`、`realPhotos/Square_crop.jpg` | HUD 模擬視窗、[`logs/`](logs/) `..._theme1_sim/` |
| **`6`** | `python\main.py --mode theme2_race --dry-run --video "realPhotos\LaserDirect (1).jpg"` | **實景照片乾跑（Theme 2）**：A→B 循跡後以**滑鼠**模擬雷射筆導引到 C 降落 | `config.yaml`、`realPhotos/LaserDirect (1).jpg`、滑鼠座標 | HUD 模擬視窗、[`logs/`](logs/) `..._theme2_race_sim/` |
| **`7`** | `python\main.py --mode theme1 --dry-run --video synthetic[_circle\|_square\|_custom]` | **合成牆面乾跑**：在虛擬白牆測試圓形、歪斜四邊形或五邊形等任意封閉形狀追蹤 | `config.yaml`、`generate_synthetic_wall()` | HUD 模擬視窗、[`logs/`](logs/) `..._theme1_sim/` |
| **`8`** | `python\tello_manual_test.py` | **Tello Wi-Fi 診斷 + 手動試飛**：測本機網卡 IP、`ping`、`UDP RTT`，並開放鍵盤直接遙控確認 `x_sign`/`z_sign` | Tello UDP `8889`/`8890`、鍵盤 `T/WASD/SPACE/L` | 終端機顯示 IP / RTT / 電量診斷與即時 `rc` 遙控 |
| **`9`** | `python\main.py --mode <theme1\|theme2_race> --dry-run --video camera` | **實機鏡頭預覽（不連飛機）**：不傳送任何起飛指令，實地檢查青線抽取與手持飛機 Mask / 陰影 | `config.yaml`、即時 USB 攝影機畫面 | HUD + Mask 雙視窗、[`logs/`](logs/) `..._sim/` |
| **`10`** | `python\calibrate_roi.py --video camera`（`p` 照片練習 `--no-save` / `r` 重設） | **互動式 ROI 框選**：滑鼠拖曳白板飛行區範圍，過濾旁人走動與地板殘影 | `config.yaml`、USB 攝影機（或 `SquareCircle (4).jpg`） | 直接改寫 `config.yaml` 中的 `camera.roi: [x, y, w, h]`（選 `p` 則不存檔） |
| **`11`** | `python\calibrate_scale.py --video camera --known-cm <距離>`（`p` 照片練習 `--no-save`） | **互動式比例尺校正**：滑鼠點兩端點依已知實體公分數換算 `cm / px` | `config.yaml`、USB 攝影機（或 `Circle_crop.jpg`）、已知距離 | 直接改寫 `config.yaml` 中的 `camera.px2cm`（選 `p` 僅印出不存檔） |
| **`12`** | `python\calibrate_hsv.py --video camera --target <目標>`（`p` 照片練習 `--no-save`） | **互動式 HSV 調色器**：拉動 H/S/V 滑桿即時看去背遮罩，調整 `red` / `blue` / `laser_red` / `laser_green` / `marker` | `config.yaml`、USB 攝影機（或 `Circle_crop.jpg`/`LaserDirect (1).jpg`） | 按 `S` 自動改寫 `config.yaml` 對應 HSV（`marker` 與 `--no-save` 則印於終端機）；按 `P` 僅列印 |
| **`13`** | `matlab -batch "addpath('matlab'); run('matlab/analyze_flight.m');"` | **飛行後數據分析 + 報告出圖**：自動計算 $t_r, t_s, M_p, e_{ss}, \text{RMSE}$ 並匯出 4 張 300 DPI 圖（自動由幾何判斷是否為圓形） | `logs/` 最新一筆 `data.mat`、`bg.jpg`、`config.yaml` | 於該筆資料夾 `plots/` 產出 `01_Trajectory_Overlay.png`、`02_Path_Comparison_2D_cm.png`、`03_TimeDomain_Response_and_Specs.png`、`04_Control_Commands_RC.png`、`metrics_summary.txt`、`metrics_summary.mat` |
| **`14`** | `matlab -batch "addpath('matlab'); autoUpdateConfig=<true/false>; run('matlab/sysid_and_retune.m');"` | **實飛系統鑑別 + PIDF 重調**：用實飛 `rc` 與位置數據執行 `tfest` 估測真實模型 $G_v(s)$ 並重算 PIDF | `logs/` 最新一筆 `data.mat`、`config.yaml` | 同上 `plots/05_SysID_and_Retune.png`、該資料夾 `sysid_models.mat`；選 `y` 時自動寫回 `config.yaml` 的 `controller.track_pid` |
| **`15`** | `matlab -batch "addpath('matlab'); run('matlab/sync_pid_from_lab3.m'); run('matlab/verify_controller_sim.m');"` | **飛前控制理論驗證**：對照 Lab 3 控制器與 `config.yaml`，跑 Step / Bode / 2D 圓模擬與規格計算 | `../Lab3/Lab3_workspace.mat`、`config.yaml` | 終端機列印 Lab 1/Lab 3 對照與時域指標，於 `logs/` 產出 `preflight_controller_sim.png` |
| **`16`** | `python\collect_latest_exp.py` | **備份最新實驗資料**：自動從 `logs/` 挑選 `theme1` 與 `theme2_race` 最新完整 `_live` 紀錄 | `logs/` 最新 `theme1`（相容舊版 `theme1_circle/square`）、`theme2_race` `_live` | 同步至 [`latest_exp/`](latest_exp/MANIFEST.md) 並產生摘要表（可直接納入 Git 推上遠端） |

<details>
<summary>展開查看專案原始碼檔案分工（Python 即時控制＋MATLAB 分析模組）</summary>

- **Python 核心（`Final/python/`）**：[`main.py`](python/main.py)（25 Hz 主迴圈）、[`config_loader.py`](python/config_loader.py)（YAML 讀寫與影像縮放工具）、[`tello_driver.py`](python/tello_driver.py)（實機 `TelloUDPDriver` / Lab 1 `SimulatedTelloDriver`）、[`vision_tracker.py`](python/vision_tracker.py)（Lab 2 v9 追蹤）、[`track_extractor.py`](python/track_extractor.py)（通用封閉/開放紅帶中線抽取＋白線貼合＋轉角圓滑化＋雷射偵測）、[`pid_controller.py`](python/pid_controller.py)（Lab 3 離散 PIDF）、[`mission_manager.py`](python/mission_manager.py)（6 階段狀態機與前瞻減速）、[`hud_visualizer.py`](python/hud_visualizer.py)（HUD 繪製）。
- **校正與單機測試（`Final/python/`）**：[`tello_manual_test.py`](python/tello_manual_test.py)、[`calibrate_roi.py`](python/calibrate_roi.py)、[`calibrate_scale.py`](python/calibrate_scale.py)、[`calibrate_hsv.py`](python/calibrate_hsv.py)。
- **MATLAB 模組（`Final/matlab/`，實飛時皆不需執行）**：[`read_config.m`](matlab/read_config.m)、[`analyze_flight.m`](matlab/analyze_flight.m)、[`sysid_and_retune.m`](matlab/sysid_and_retune.m)、[`write_pid_to_config.m`](matlab/write_pid_to_config.m)、[`sync_pid_from_lab3.m`](matlab/sync_pid_from_lab3.m)、[`verify_controller_sim.m`](matlab/verify_controller_sim.m)、[`run_from_matlab.m`](matlab/run_from_matlab.m)。

</details>
