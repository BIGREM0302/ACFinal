# NTUEE 自動控制實驗 — Final Project 操作指南

> **新接手組員請先看 [`HANDOUT_README.md`](HANDOUT_README.md)**（含環境安裝 `requirements.txt`、交接進度與 5 分鐘開飛指引）。  
> **懶人用法：雙擊 [`run_final.bat`](run_final.bat)（或在 `Final\` 執行 `.\run_final.bat`）**，所有 **模擬 / 校正 / 實飛 / MATLAB 出圖** 全部按數字選單就能完成，幾乎不需要打終端指令。  
> 所有參數統一在 [`config.yaml`](config.yaml) 調整（已標註 `實飛` / `僅模擬` / `飛後分析`）。

---

## 一、 30 秒極速流程

### 12/23 更新重點（預測式控制器，只在模擬中驗證過，還沒有實飛）
- **新的循跡控制器**：用 12/22 的實飛資料鑑別出 Tello 模型，事先算好每一刻該有的位置與速度，再用 PID 修正誤差，並補償相機到機身約 0.15 秒的延遲與搖桿死區。三種關卡共用同一套。
- **飛行中自動修正推力**：每顆電池、每台飛機的反應都不同，程式會在飛行中比對「送出的搖桿」與「實際位移」並自動修正。HUD 的 `K x1.05 z1.00` 就是目前的修正倍率，降落後也會印在 `[Result]`。
- **防貼牆**：12/22 的影片顯示有幾趟飛得太靠近牆。現在程式會看機身投在牆上的影子，影子靠近機身就自動往後退；HUD 會用橘字顯示 `WALL GAP`（影子離機身幾公分，`0` 代表碰到牆）。
- **防墜更快、更用力**：12/22 三次墜落時，舊控制器的目標會跟著飛機往下移，飛機已經異常下沉，還繼續下令往下。新控制器的目標依時間前進，不會跟著掉；下沉速度比搖桿指令應有的反應快 14 cm/s 以上就判定失速，立刻以最大推力（RC 100）撐住，直到推力恢復才繼續循跡（`controller.predictive.guard_slip_cm_s`、`emergency_up_rc`）。
- **不會鎖錯目標**：起飛後只鎖定「大小像飛機、而且起飛前不在畫面裡」的物體，旁人走過鏡頭或地上有包包都不會讓飛機亂飛。
- **失聯保護**：看不到飛機 0.4 秒就原地懸停，滿 5 秒自動降落（`controller.failsafe`）。
- **第一次實飛請照這個順序**：速度選 **`2`**（Safe）飛一趟 → 選單 **`17`** 用剛才的紀錄更新模型 → 速度選 **`1`**（Fast）。
- **想退回 12/22 飛過的舊控制器**：速度選單選 **`5`**（或加 `--controller legacy`）。
- **乾跑模擬改用鑑別出的真實 Tello 模型**（`project.sim_plant: "real_tello"`），每趟會隨機變化；要用 Lab 1 模型請加 `--sim-plant lab1`。
- 驗證數據、修改清單與實飛前注意事項見 [`CLAUDE_PROGRESS.md`](CLAUDE_PROGRESS.md)。

### 路徑抽取核心升級（不寫死圓/方、無 BFS、自動轉角圓滑化）
- **`theme1`（任意封閉形狀通用）**：不再區分 `circle` / `square`，直接依攝影機畫面抽取任意封閉紅帶中線（距離場零等位線 + 自動貼齊紅帶內白色中線），就算腳架或看板傾斜有透視變形也能精準貼合。
- **`theme2_race`（開放單向軌跡）**：使用骨架細化 + 毛刺修剪 + 切線導引鏈追蹤（無 BFS）抽取 S 型中線，並自動偵測藍方塊 B/C 與黑色障礙物。
- **紅帶內轉角圓滑化＋固定物理點距**：兩種模式共用 `waypoint_spacing_cm`（預設每 `2.5 cm` 一點，不再寫死 180 點）與 `corner_smooth_cm` / `corner_smooth_max_offset_cm`，自動將 90° 尖直角圓滑成過彎弧線並保證全程留在紅帶內，減少轉角煞車、縮短完賽時間（設 `0` 可關閉）。

### 在家沒場地練習（免相機、免無人機）
- **看模擬飛行**：選 **`4`**（圓形照片，跑統一 `theme1`）、**`5`**（方形照片，跑統一 `theme1`）、**`6`**（主題 2 賽道照片）或 **`7`**（合成牆：可選圓 / 歪斜方 / 五邊形）→ 按 **`SPACE`** 起飛；主題 2 進雷射階段後程式會自動模擬雷射筆，把滑鼠移進畫面就改由你控制；降落後 `[Result]` 會顯示 B 到降落的秒數與光點平均領先幾公分（30～45 cm 最好；瞄準前方 50 cm 時，平均約 40 cm），在家就能練。
- **練習校正流程**：選 **`10`** / **`11`** / **`12`** 時在來源輸入 **`p`**，即可用 `realPhotos/` 照片練習且不會改到 `config.yaml`。

### 去 R422 實飛照這 6 步按
1. **架腳架＋插 USB 相機**，讓整個紅線軌跡都在畫面內。
2. **一鍵校正** → 選 **`A`**（主題 1 連按兩次 Enter；**主題 2 看板輸入 `2`**），自動存好 **`ROI`**、**`px2cm`**、紅／藍 HSV 與光線門檻。換關卡或移動腳架後都要重做；兩塊主題 2 看板並排時，把要飛的那塊放在畫面中央。
3. **自動校正結果不對時才手動調** → **`10`** 框 ROI、**`11`** 量比例尺、**`12`** 調顏色遮罩（雷射筆 `laser_red` / `laser_green` 也在這裡調）。
4. **不開無人機檢查鏡頭與追蹤** → 選 **`9`**，確認**青色理想路徑**貼合白線（與黃色起步方向箭頭）、手持飛機晃動＋靜止 3 秒綠框不會亂飄或吃陰影。
5. **關掉瀏覽器等其他程式、筆電插電，再連 `TELLO-xxxxxx` Wi-Fi**（關掉常用 Wi-Fi 自動連線）→ 選 **`8`**，檢查 `192.168.10.x`、`UDP RTT` 與 `WASD` 方向沒反（`L` 降落）。
6. **電池充飽、無人機放在 START 正下方、離牆約 50 cm（45~55 cm）、機頭正對牆面（用地板木紋對齊）、人員退開** → 選對應實飛關卡（第一趟速度選 `2` Safe）：
   - **`1`**：主題 1 封閉軌跡循跡（鏡頭對準圓形、方形、歪斜看板或任意封閉形狀皆直接起飛）
   - **`2`**：主題 2 計時賽（循跡 A→B ＋ 雷射導引 B→C ＋ 平台 D 降落）
     - **雷射光點**：保持在飛機前方約 **50 cm**（三個機身寬），飛機快到 B 時就先把光點移到左邊等。少於 30 cm 時光點會被機身擋住，飛機會停下來等；超過 80 cm 飛機會抄近路，直接飛過障礙物。
     - **平台前後位置**：先照起飛點的離牆距離放。飛機沒有前後距離感測器，飛到 C 時可能偏前或偏後 20 cm，所以先不放平台飛一趟，再把平台中央放在實際落點；平台不能移動的話，就把起飛點往前或往後移同樣的距離。
   - 開窗學完背景約 1 秒後按 **`SPACE`** 起飛，繞完自動降落停止。終端機的 `[Result]` 會列出總時間、真正落地的時間（主題 2 以此計時）、RMSE 與實測推力反應。

> **緊急 / 控制熱鍵（滑鼠焦點留在 HUD 視窗）**：**`SPACE`** 起飛（飛行中按會手動跳到下一階段，算人工介入，計時飛行中不要按）｜**`B`** 重學背景｜**`L`** 立即降落｜**`E`** 急停切斷馬達｜**`Q`/`ESC`** 降落並存檔離開。

### 飛完寫報告（MATLAB headless 一鍵出圖）
- 選 **`13`**：自動抓最新一筆 [`logs/`](logs/) 資料算時域規格（$t_r, t_s, M_p, e_{ss}$），在該資料夾的 `plots/` 產出 **4 張 300 DPI 圖**與 `metrics_summary.txt`。
- 選 **`14`**：用 MATLAB 從實飛資料反推真實受控體並重調 PIDF（輸入 `y` 寫回的是舊控制器用的 `track_pid`；新控制器請用 **`17`**）。
- 選 **`19`**：在 `report_figures/` 產出 9 張報告圖與 5 份數據表（不需要 MATLAB），用途見第四節。

---

## 二、 `run_final.bat` 選單速查（`0` ～ `19`、`A`）

| 編號 | 類別 | 用途 |
| :---: | :--- | :--- |
| **`1`～`2`** | 實飛 | 一鍵實飛：**`1`** 主題 1 任意封閉軌跡（圓/方/自訂） / **`2`** 主題 2 計時賽（強制鎖定 `--live --video camera`） |
| **`3`** | 自訂 | 完全照 `config.yaml` 裡的 `mode / dry_run / video_source` 執行 |
| **`4`～`7`** | 模擬 | 免飛機乾跑：**`4`** 圓照片 (`theme1`) / **`5`** 方照片 (`theme1`) / **`6`** 主題 2 照片 / **`7`** 合成牆（圓/歪斜方/五邊形） |
| **`8`** | 檢測 | Tello Wi-Fi 診斷 + 低延遲手動 RC 試飛 |
| **`9`** | 預覽 | 實機 USB 鏡頭乾跑預覽（不連飛機，專看 ROI / 青線 / 陰影） |
| **`A`** | 校正 | 一鍵自動校正 ROI、`px2cm`、HSV、光線門檻（主題 2 看板輸 `2`；輸 `p` / `2p` 可照片練習） |
| **`10`～`12`** | 手動校正 | **`10`** 框 `camera.roi`｜**`11`** 校 `camera.px2cm`｜**`12`** 校 HSV（預設皆實機 `camera`，輸 `p` 可照片練習） |
| **`13`～`15`** | MATLAB | **`13`** 出 4 張報告圖與指標｜**`14`** 實飛 SysID 重調 PID｜**`15`** 飛前 Lab1/Lab3 理論驗證 |
| **`16`** | 整理交接 | 將 Theme 1 / Theme 2 最新實飛影片與數據複製到 [`latest_exp/`](latest_exp/MANIFEST.md)（推 Git 用） |
| **`17`** | 模型更新 | 用最新幾趟實飛重新鑑別 Tello 模型，確認後才寫入 `config.yaml` 的 `tello_model` |
| **`18`** | 模擬評估 | 用鑑別出的模型跑多趟隨機飛行，統計時間、RMSE、最大誤差 |
| **`19`** | 報告圖表 | 產出 9 張圖：控制架構、模型驗證、Kp/Ki/Kd 影響、實際與理想路徑、新舊比較、迴路裕度、時域規格、暫態與穩態、設計貢獻 |

**速度選單**（選 `1`～`7`、`9` 後出現，只影響這一趟）：

| 選項 | 水平 / 上升 / 下降 (cm/s) | 用途 |
| :---: | :---: | :--- |
| **`1`** Fast（預設） | 44 / 46 / 26（主題 2：50 / 52 / 30） | 正式計時 |
| **`2`** Safe | 32 / 32 / 20 | 每次到現場的第一趟 |
| **`3`** Conservative | 26 / 26 / 16 | 電池偏低、氣流大或想慢慢看 |
| **`4`** Custom | 自訂 | 輸入倍率（`0.85`）或三個速度（`48 50 26`） |
| **`5`** Legacy | 舊控制器 | 12/22 實飛用的版本，備援 |

---

## 三、 現場調參速查（全在 [`config.yaml`](config.yaml)）

| 遇到什麼狀況？ | 改哪個參數？ | 怎麼調？ |
| :--- | :--- | :--- |
| **左右飛反方向（一飛就衝出圈外）** | `drone.axis_mapping.x_sign` | 立刻降落，把 `1` 改 `-1`（或 `-1` 改 `1`） |
| **HUD 上方橫幅變色並顯示 `TOO SLOW!`（FPS 低於 20）** | （不是參數問題） | 先不要起飛：關掉瀏覽器、雲端同步、掃毒等程式，筆電插電。相機太暗也會變慢，請多開燈 |
| **到新場地、換電池或換飛機後誤差變大** | 選單 **`17`** | 先用最新 1～3 趟實飛更新 `tello_model`，通常不必動增益 |
| **HUD 的 `K x` 低於 `0.75` 或高於 `1.4`** | （不是參數問題） | 反應與平常差很多：檢查螺旋槳、電池、離牆距離與機頭是否正對牆，再用選單 **`17`** 更新模型 |
| **HUD 常出現橘字 `WALL GAP`，或落地後提示影子太近** | （先不用改參數） | 起飛墊再往後移到離牆 60 cm，機頭正對牆面；仍然太近才把 `controller.wall_guard.min_gap_cm` 從 `24` 調高到 `30` |
| **明明離牆很遠，飛機卻一直往後退** | `controller.wall_guard.enabled` | 現場燈光讓機身下緣出現假影子，改成 `false` 關掉防貼牆 |
| **起飛後不動，幾秒後自動降落，並顯示「鎖定的目標一直沒有動」** | （不是參數問題） | 程式鎖到別的深色物品，或 Wi-Fi 沒通：移走 START 附近的雜物、按 `B` 重學背景，並確認連的是 `TELLO-xxxxxx` |
| **起步斜切太多，想從 START 就貼線** | `controller.predictive.direct_entry_cm` | `34` 改成 `5`：先降到 START 再出發，整圈都貼線，多花約 1.2 秒 |
| **想更快或更慢** | 速度選單，或 `controller.predictive.cruise_vx_cm_s` / `climb_cm_s` / `descent_cm_s` | 先用選單 `4` 試，滿意再寫進設定；起飛前也可在畫面上按 `[`、`]` 每次減、加 10% |
| **左右或上下來回擺盪** | `controller.predictive.x` / `z` 的 `kp`、`kd` | 該軸 `kp` 與 `kd` 一起降 20～30% |
| **一直偏在紅線同一側** | `controller.predictive.x` / `z` 的 `ki`、`kw` | `ki` 加倍，或 `kw` 往 `1.0` 調 |
| **直角切太多／想更貼尖角** | `controller.predictive.path_smooth_cm`、`vision_track.corner_smooth_cm` | 調小；代價是轉角會變慢 |
| **直角太慢／轉角甩尾** | `controller.predictive.accel_corner_cm_s2` | 太慢就調高、甩尾就調低（每次 5） |
| **起飛後太低／太高，離紅線起點太遠** | `drone.initial_up_cm` | 起飛太低可設 `20`～`40`（Tello 最小 20 cm） |
| **Theme 1 繞行方向或起點想改** | `vision_track.loop_direction` / `loop_start_position` | 方向可改 `"ccw"` / `"cw"`；起點可選 `"bottom"` / `"top"` / `"left"` / `"right"` |
| **懸停綠框消失／白牆陰影干擾** | `vision_drone.vmax_ratio` | 機身抓不完整就調高（`0.62 -> 0.68`）；吃到陰影就調低（`0.62 -> 0.55`） |
| **雷射段或降落對位時左右擺盪** | `controller.predictive.point` 的 `x: k`、`damping` | 一起降 20～30% |
| **降落左右偏離平台中央（主題 2）** | `controller.landing_align` 的 `platform_tolerance_x_cm`、`platform_max_speed_cm_s` | 調小會更準，但對位時間變長 |
| **雷射點抓不到或 FPS 低於 15** | `vision_laser.min_brightness_v` / `logging.save_video_raw` | 光點暗把 `min_brightness_v` 降到 `175`；想提速設 `save_video_raw: false` |

> 舊控制器（速度選單 `5`）使用 `controller.track_pid` 與 `vision_track` 的 `lookahead_cm`、`corner_slowdown`、`tangent_feedforward_rc` 等參數；新控制器不讀這些值。

---

## 四、 實驗報告 Q1 / Q2 與程式架構參考

- **Q1（不同 $K_p, K_i, K_d$ 影響）**：選 **`19`** 會在 `report_figures/` 產出 `fig2_pid_effect.png` 與 `table_pid_effect.csv`（模擬，含 $t_r, t_s, M_p, e_{ss}$）。要附實飛數據，就改 2～3 組 `controller.predictive.x` / `z` 的 `kp`、`ki`、`kd` 各飛一趟，每趟跑 **`13`** 都會產出獨立的 `plots/` 與 `metrics_summary.txt`。
- **Q2（實際軌跡與理想路徑比較）**：直接附上選單 **`13`** 產生的 `01_Trajectory_Overlay.png`、`02_Path_Comparison_2D_cm.png` 與 `03_TimeDomain_Response_and_Specs.png`；選單 **`19`** 的 `fig3_actual_vs_ideal.png` 另有新舊控制器對照。
- **系統鑑別佐證**：`report_figures/fig1_model_validation.png` 是把實飛的搖桿指令輸入模型，和相機量到的速度疊圖比較。
- **控制理論與時域規格**（評分項目 3）：選 **`19`** 產出的圖可以直接放進報告：
  - `fig0_architecture.png`：控制架構方塊圖（前饋＋PID、觀測器、延遲預測、防墜守門員）。
  - `fig5_loop_margins.png`：迴路頻率響應、相位裕度與增益裕度，並和「同一組 PID 直接用量測值」比較。
  - `fig6_time_domain_specs.png`：步階響應的 $t_d, t_r, t_p, t_s, M_p, e_{ss}$。
  - `fig7_transient_steady_state.png`：一趟飛行的暫態與穩態，依照課程的定義（離紅線多遠、多久進入 5 % 容許範圍）。會自動採用最新一趟實飛；要指定飛行就輸入 `python python\report_figures.py --only 7 --flight logs\<資料夾>`。
  - `fig8_design_contribution.png`：拿掉某一項設計後，誤差與時間變差多少。
- **暫態請用圖 7，不要用 `13` 的 $t_r$、$t_s$**：`13` 從進入 `TRACKING` 才開始計時，新控制器在那之前就已經斜切進紅線，$t_r$ 會接近 0；而且後段只要超出容許範圍一次，$t_s$ 就會算到那一刻。`13` 的 RMSE 與 $e_{ss}$ 可以照用。

---

## 五、 選單編號 `1`～`19` 詳細對照（執行檔案 / 功能 / 輸入 / 輸出）

> 每次由 `1`～`7` 或 `9` 執行 [`main.py`](python/main.py) 後，都會在 `Final/logs/<時間>_<模式>_<sim|live>/` 產生獨立資料夾，內含 `data.csv`、`data.mat`、`bg.jpg`、`raw.mp4`、`hud.mp4`。

| 編號 | 實際執行指令與檔案 | 主要功能 | 輸入（讀取什麼） | 輸出（產出／修改什麼） |
| :---: | :--- | :--- | :--- | :--- |
| **`1`** | `python\main.py --mode theme1 --live --video camera --auto-calibrate` | **實飛 Theme 1（任意封閉形狀）**：自動校正 → 學習背景 → 自動抽紅帶中線/白線＋轉角圓滑 → `takeoff` → 預測式 PID 繞 1 圈 → 自動降落 | `config.yaml`、USB 攝影機畫面、Tello UDP `8890` 狀態 | 即時 HUD 視窗、UDP `8889` `rc` 指令、[`logs/`](logs/) 新資料夾（`..._theme1_live/`） |
| **`2`** | `python\main.py --mode theme2_race --live --video camera --auto-calibrate` | **實飛 Theme 2 計時賽**：S 型紅線 A→B（轉角圓滑） → 雷射導引避障 B→C → 藍方塊 C 下方降落 | 同上 + 紅/綠雷射光點 + 藍色方塊 B/C | 即時 HUD 視窗、UDP `8889` `rc` 指令、[`logs/`](logs/) 新資料夾（`..._theme2_race_live/`） |
| **`3`** | `python\main.py` | **完全依 `config.yaml` 執行**：不覆蓋 CLI 參數，照檔案內的 `mode / dry_run / video_source` 跑 | `config.yaml`、`video_source` 指定來源 | 即時 HUD 視窗、[`logs/`](logs/) 對應模式資料夾 |
| **`4`** | `python\main.py --mode theme1 --dry-run --auto-calibrate --video "realPhotos\Circle_crop.jpg"` | **實景照片乾跑（Theme 1 圓形實拍）**：用通用封閉演算法＋實飛鑑別出的 Tello 模型模擬飛 1 圈 | `config.yaml`、`realPhotos/Circle_crop.jpg` | HUD 模擬視窗、[`logs/`](logs/) `..._theme1_sim/`（可接 `13`/`14` 練習分析） |
| **`5`** | `python\main.py --mode theme1 --dry-run --auto-calibrate --video "realPhotos\Square_crop.jpg"` | **實景照片乾跑（Theme 1 歪斜方形實拍）**：測試透視傾斜適應＋白線對齊＋轉角圓滑過彎 | `config.yaml`、`realPhotos/Square_crop.jpg` | HUD 模擬視窗、[`logs/`](logs/) `..._theme1_sim/` |
| **`6`** | `python\main.py --mode theme2_race --dry-run --auto-calibrate --video "realPhotos\LaserDirect (1).jpg"` | **實景照片乾跑（Theme 2）**：A→B 循跡後由程式模擬的操作者用雷射導引到 C 降落；滑鼠移進畫面就改用**滑鼠**當雷射筆 | `config.yaml`、`realPhotos/LaserDirect (1).jpg`、滑鼠座標 | HUD 模擬視窗、[`logs/`](logs/) `..._theme2_race_sim/` |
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
| **`17`** | `python\fit_tello_model.py --last <趟數> [--apply]` | **現場更新 Tello 模型**：以目前模型為起點，用最新實飛的 `rc` 與位置重新估測增益、死區、頻率、阻尼、延遲；誤差過大（碰撞、下墜）時拒絕寫入 | `logs/` 最新 `_live` 的 `data.csv`、`config.yaml` | 終端機列出新舊參數；選 `y` 才改寫 `config.yaml` 的 `tello_model` |
| **`18`** | `python\twin_benchmark.py`（可加 `--tracks` `--n` `--controller legacy` `--slip` `--offsets` `--battery`） | **蒙地卡羅評估**：每趟隨機改變飛機參數、延遲、氣流與起飛位置，統計成績與安全性 | `config.yaml`、`realPhotos/`、`logs/20261222_172748_theme1_live/bg.jpg` | 終端機成績表 |
| **`19`** | `python\report_figures.py` | **報告圖表**：控制架構、模型驗證、Kp/Ki/Kd 影響、實際與理想路徑、新舊比較、迴路裕度、時域規格、暫態與穩態、設計貢獻（可加 `--only 5,6`、`--flight logs\<資料夾>`） | `logs/` 的 12/22 實飛紀錄與最新一趟實飛、`config.yaml` | `report_figures/` 內 9 張 PNG 與 5 份 CSV |

<details>
<summary>展開查看專案原始碼檔案分工（Python 即時控制＋MATLAB 分析模組）</summary>

- **Python 核心（`Final/python/`）**：[`main.py`](python/main.py)（30 Hz 主迴圈，每張相機影像處理一次）、[`config_loader.py`](python/config_loader.py)（YAML 讀寫與影像縮放工具）、[`tello_driver.py`](python/tello_driver.py)（實機 `TelloUDPDriver` / 模擬 `TwinTelloDriver`、Lab 1 `SimulatedTelloDriver`）、[`vision_tracker.py`](python/vision_tracker.py)（Lab 2 v9 追蹤）、[`track_extractor.py`](python/track_extractor.py)（通用封閉/開放紅帶中線抽取＋白線貼合＋轉角圓滑化＋雷射偵測）、[`path_controller.py`](python/path_controller.py)（預測式 2-DOF PID：延遲補償、反模型前饋、參考軌跡）、[`pid_controller.py`](python/pid_controller.py)（舊控制器用的 Lab 3 離散 PIDF）、[`mission_manager.py`](python/mission_manager.py)（6 階段狀態機、防墜守門員、深度維持）、[`hud_visualizer.py`](python/hud_visualizer.py)（HUD 繪製，含最近 10 秒誤差曲線與即時 RMSE）。
- **模型與評估（`Final/python/`）**：[`tello_twin.py`](python/tello_twin.py)（鑑別後的 Tello 模型）、[`fit_tello_model.py`](python/fit_tello_model.py)（現場更新模型）、[`twin_benchmark.py`](python/twin_benchmark.py)（蒙地卡羅評估）、[`report_figures.py`](python/report_figures.py)（報告圖表）。
- **校正與單機測試（`Final/python/`）**：[`auto_calibrate.py`](python/auto_calibrate.py)、[`tello_manual_test.py`](python/tello_manual_test.py)、[`calibrate_roi.py`](python/calibrate_roi.py)、[`calibrate_scale.py`](python/calibrate_scale.py)、[`calibrate_hsv.py`](python/calibrate_hsv.py)。
- **MATLAB 模組（`Final/matlab/`，實飛時皆不需執行）**：[`read_config.m`](matlab/read_config.m)、[`analyze_flight.m`](matlab/analyze_flight.m)、[`sysid_and_retune.m`](matlab/sysid_and_retune.m)、[`write_pid_to_config.m`](matlab/write_pid_to_config.m)、[`sync_pid_from_lab3.m`](matlab/sync_pid_from_lab3.m)、[`verify_controller_sim.m`](matlab/verify_controller_sim.m)、[`run_from_matlab.m`](matlab/run_from_matlab.m)。

</details>
