# 給 AI agent 的說明

這是 Ryze Tello 的期末專題：外部 USB 相機看著白板和飛機，筆電算出指令，用 UDP 控制飛機沿紅線飛。三關是圓形、方形、第三關（綠光筆導引後降落在平台上）。

先讀 [README.md](README.md)（操作）、[docs/TODO.md](docs/TODO.md)（今天的待辦）、[docs/SCORING.md](docs/SCORING.md)（評分與預期得分）。要跑報告實驗再讀 [report_mode/REPORT_PLAN.md](report_mode/REPORT_PLAN.md)，要改控制器再讀 [docs/MERGE_NOTES.md](docs/MERGE_NOTES.md)。

## 不能違反的規則

1. **真飛機只能由人在現場起飛。** 不要自己執行任何 `LIVE`、`--live` 或 `warm_up.py`。測試都用模擬。
2. **不要降低防墜保護**：`python/mission_manager.py` 的 `_apply_fall_arrest_guard`、`guard_margin_cm_s`、`guard_slip_cm_s`，以及各速度的 `descent_cm_s`（最多 44）。
3. **實飛過的版本不能改**：第三關 L63、L65～L68、L70，圓形、方形 P1、P2、P3 的每種速度。最終版是 **P3** 和 **L70**（`profiles/expected.yaml` 的 `recommended`）。要調就用「自訂」或開新版本（`profiles/lap_versions.yaml`）。
4. **飛行中不能有人工介入**，第三關的綠光筆除外。不要加入飛行中的手動修正鍵。
5. **紀錄檔不要刪、也不要推上 git**：`logs/`、`classmate/logs/`、`report_mode/logs/`。這個 repo 是公開的，不要放個資、密碼或助教的檔案。
6. `*.bat`、`*.cmd` 必須是純 CRLF。`config.backup.yaml` 是現場備份，不要覆蓋。
7. 不要直接推 `main`，commit 到自己的 branch。
8. 沒有實飛過的改善，只能說「模擬中」，不要保證效果。

## 測試

用這個資料夾自己的 Python（`setup.bat` 會建立）。**每次改完、實飛前都要跑，全部通過才能飛**：

```
.venv\Scripts\python python\run_tests.py
```

約半分鐘，不需要相機和飛機。內容：圓形和方形的整圈模擬（兩台、五種速度）、同學的 88 項測試、第三關每個版本的整趟模擬、降落測試。

安裝檢查：`.venv\Scripts\python python\check_setup.py`

## 比較版本用的模擬

```
.venv\Scripts\python python\merge_benchmark.py --figures circle,square --speeds fast,ultra --views board --n 20
.venv\Scripts\python classmate\laser\race_bench.py L68 L70F L70U MY -n 100 --pen-early
```

- 第一個模擬圓形、方形，`--laps P1,P2,P3` 比較控制器版本，印出成績、RMSE、秒數、是否飛滿一圈。`--set controller.predictive.x.kp=2.3` 可以臨時換一個參數。
- 第二個模擬第三關，印出計分秒數、出界次數、停上平台的比例。`--wind` 加上側風，`--view camera` 用攝影機畫面計分，`--pen-early` 表示光點提早往左帶。
- 模擬的模型由 12/25 的實飛紀錄鑑別而來。絕對數字和實飛會有落差，**用來比較兩個版本就好**。

## 要改東西時

| 想做的事 | 改哪裡 |
| :--- | :--- |
| 調圓形、方形的速度或 PID | `profiles/my_lap.yaml`，選單 `S` 選「自訂」 |
| 調第三關 | `profiles/my_laser.yaml`，選單 `C` 選「自訂」 |
| 新增第三關版本（例如 L70） | `classmate/laser/race.py` 的 `PROFILES`、`classmate/python/field_profile.py` 的 `LASER_PROFILES`、`python/menu.py` 的 `VERSIONS` 和 `VERSION_TEXT`、`profiles/expected.yaml`、`classmate/tests/test_release.py` |
| 選單的預期得分、最終版（`R` 鍵） | `profiles/expected.yaml` |
| 某一台飛機的模型 | `profiles/drone1.yaml`、`profiles/drone2.yaml`，或選單 `9` → `M` 用最近的實飛更新 |

改控制程式前後，要證明飛過的版本沒變：同樣的亂數種子，`race_bench.py L67 L68 L70U -n 50` 的每個數字都要一樣。

## 程式在哪裡

| 檔案 | 內容 |
| :--- | :--- |
| `python/menu.py` | 選單。只負責啟動程式和顯示狀態，不碰控制 |
| `python/main.py` | 圓形、方形的即時迴圈：相機 → 定位 → 控制 → 送指令 → 紀錄 |
| `python/path_controller.py` | 主要的控制器：參考軌跡、前饋 + PID、延遲補償（Smith 型預測）、卡爾曼觀測器、線上增益估計 |
| `python/mission_manager.py` | 飛行階段、離板距離 PI 控制、防墜保護 |
| `python/board_geometry.py`、`scene.py` | 相機模型、把飛機投影到板子、離板距離估計 |
| `python/depth_loop.py` | P2、P3 的離板距離：量機身寬度、觀測器、控制器 |
| `python/measure_width.py` | 用錄影替舊紀錄補量機身寬度，成績才準 |
| `python/score.py` | 照助教規則估計成績 |
| `python/result_screen.py` | 圓形、方形降落後的成績畫面（按 `G` 關閉） |
| `python/flight_report.py`、`control_theory.py` | 每趟的報告圖：時域規格、波德圖、根軌跡 |
| `classmate/laser/race.py` | 第三關的流程和所有版本的參數（`PROFILES`） |
| `classmate/laser/auto_align.py` | 第三關自動校正：從一張照片找出紅線、藍塊、黑塊，算出鏡頭的位置和角度 |
| `classmate/laser/red_line.py` | L69～L71 的紅色路段：借用圓形、方形的控制器 |
| `classmate/laser/quick_start.py` | L69～L71 起飛後 2.2 秒開始送指令 |
| `classmate/laser/depth_axis.py` | 第三關的離板距離估計與控制 |
| `classmate/laser/pad_edges.py`、`pad_control.py` | 用測距儀找平台、決定何時降落 |

## 讀飛行紀錄

每飛完一趟，先跑 `.venv\Scripts\python python\score.py -n 3` 看成績，再看原始數據找原因。

**圓形、方形**（`logs/<飛行>/data.csv`，約 30 Hz，板子座標，單位 cm，x 向右、y 向下）

| 欄位 | 意思 |
| :--- | :--- |
| `phase` | 飛行階段，循跡是 `TRACKING` |
| `x_board_cm`、`y_board_cm` | 投影到板子的位置（評分修正「開」用的） |
| `x_camera_cm`、`y_camera_cm` | 畫面上看到的位置（「關」用的） |
| `x_ref`、`x_est`、`x_e`、`x_p`、`x_i`、`x_d`、`x_ff` | 參考點、估計位置、誤差、P、I、D、前饋。垂直方向是 `z_` 開頭 |
| `rc_a`、`rc_b`、`rc_c` | 送出的指令：左右、前後、上下（−100～100） |
| `gap_cm`、`gap_span_cm` | 離板距離，目標 65：控制器當時以為的、由機身寬度量的（比較準） |
| `guard` | 大於 0 表示防墜保護正在作用 |
| `loop_ms`、`bat` | 每圈時間、電量 |

`info.json` 有無人機、速度、起飛延遲等摘要；`events.csv` 是每個指令和飛機的回應；`landing.csv` 是降落過程的高度。

**第三關**（`classmate/logs/<飛行>/data.csv`）

| 欄位 | 意思 |
| :--- | :--- |
| `race_s`、`phase` | 起飛指令後的秒數；階段依序是 UP1、LEFT、UP2、RIGHT、ARC、LIGHT B、GUIDE、ALIGN、LAND |
| `x`、`z` | 位置 cm，z 向下為正，地面是 0 |
| `depth_est` | 相機到飛機的距離 cm |
| `red_error` | 離紅色中線多遠，超過 10 就是出界 |
| `goal_x`、`goal_z` | 目前的目標點 |
| `tof`、`h` | 測距儀、氣壓計高度 cm |
| `state_age_ms` | 飛機遙測有多舊，超過 500 表示斷線 |

`config.yaml` 的 `profile` 是這一趟實際用的參數，`session_id` 記著是哪一台飛機。

## 飛完一趟後怎麼回報

1. 估計成績，和 [docs/SCORING.md](docs/SCORING.md) 第 4 節的 12/25 成績比較。
2. 哪一段有問題：起飛、轉角、直線、經過 C、降落。附上秒數和 cm。
3. 原因：看得出來就說明依據，看不出來就直接說看不出來。
4. 下一步：重飛、檢查器材，或只改一個參數。飛不到 3 趟，不要下「變好」或「變差」的結論。

## 已經查清楚的事，不要重踩

- Tello 收到第二次 `land` 會**取消**降落，停在半空。
- 起飛指令送出後約 3 秒才開始聽 `rc`，沒暖機時會更久。這是韌體行為，程式縮短不了。
- 推力有死區：左右約 6、上下約 11～18 RC。指令到反應的延遲約 0.1～0.2 秒。
- 往下飛太快會突然失去升力（渦環），所以下降速度有上限，防墜保護會全力往上推。
- 飛機在畫面上的寬度差 1 個像素，離板距離就差約 8 cm。
- 一號機長時間懸停時失去升力過 4 次，所以報告的定點實驗每趟不超過 40 秒。
- 二號機偶爾會斷線，飛機會維持最後的指令（12/26 有 2 趟因此中止）。
- 剛換電池的第一趟，飛機可能一起飛就往鏡頭飄，所以一定要先按 `W` 暖機。
- 相機自動曝光變暗 13 % 時，紅色底會被當成機身。P3 會先補償亮度再量（`SpanWidth.relight`）。
- 用電池時筆電會變慢，控制從 30 Hz 掉到 20 Hz。
- `python` 指令在有些電腦會開啟 Microsoft Store，請用 `.venv\Scripts\python`。
