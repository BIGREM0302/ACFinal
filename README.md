# R423 圓形與方形循跡

開啟 **`ACFinal.cmd`**，先按 **C** 選圓形、**S** 選方形，按 Enter。選單保持開啟時可再輸入 C 或 S 切換。每趟手動輸入一次指令，沒有連飛或預設起飛。Q 離開選單。

| 選單 | 校正檔 | official 正式 | backup 備選 | 起飛點相對中線 |
|---|---|---|---|---|
| C · 圓形 | `config.yaml` | R10 | R8 | 向右 50 cm |
| S · 方形 | `square.yaml` | S16 | S18 | 向右 75 cm，右側白線正下方 |

| 用途 | 正式 | 備選 |
|---|---|---|
| 模擬 | `SIM official` | `SIM backup` |
| 真機 | `LIVE official` | `LIVE backup` |

- 圓形從右下弧切入。R10 在右側上升段加橫滾修正，若同樣擺位下反覆內縮，可在下一趟手動選 R8。[圓形實飛紀錄與後續方向](TRIAL_HISTORY.md)
- 方形沿右側上升，經右上、左上、左下、右下，再回到切入高度。S16 在左上和右下有換軸距離補償。S18 加入左下內切修正、底邊定深補償和高點接管條件。[方形實飛紀錄與後續方向](SQUARE_TRIAL_HISTORY.md) · [逐趟摘要](SQUARE_RESULTS.csv)

## 第一次安裝

使用 Windows 64 位元與 Python 3.12。接上 Tello Wi-Fi 前，先在專案根目錄開 PowerShell 安裝依賴。若實驗室電腦已有虛擬環境，直接開 `ACFinal.cmd`。它先找專案內的 `.venv`，再找上一層的 `.venv`。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\ACFinal.cmd
```

## 架設與校正

1. **先切到要飛的圖形。** 白色中心線直徑或邊長 150 cm，最低點離地 60 cm，最高點 210 cm。鏡頭中心高約 110 cm，正對所選圖形的垂直中線，到板面垂直距離約 430 cm。實測位置有差異時，分別更新 `config.yaml` 的 `circle_geometry` 或 `square.yaml` 的 `square_geometry`。相機或看板移動過就重新校正當前圖形。兩份 ROI、比例、紅色閾值和擺位參考分開儲存。
2. **標記起飛點。** 站在鏡頭後面朝看板，從圖形中線正下方向右量圓形 50 cm 或方形 75 cm，再沿板面法線朝鏡頭量 65 cm，對準**機身中心**。65 cm 已含半機長。機頭黑鏡頭垂直朝板，方形正對右側白線。鏡頭至起始飛行平面約 365 cm，飛行中的深度由機身寬度動態估計。實飛前確認實驗室隔離防護、淨空、護槳與機況，條件不足就只做 SIM。
3. **選 1 檢查 StreamCam。** 預覽正常時按 S 保存，Q 放棄。現場參考為 1280 × 720、MJPG、實測約 28–30 FPS。若啟動時格式或幀率異常，程式會重新初始化一次。仍異常就關閉其他相機程式、拔插相機，重做檢查。空中不重開相機。
4. **選 2 自動校正。** 保持空景，確認選到正確圖形，整條軌跡和起降地面都在畫內，按 S 保存。若選錯按 Q，依序用 3–5 手動修正。視角與板面未移動可沿用 ROI。
5. **先跑 `SIM official`。** 確認用的是現場相機。青線應貼合板面白線，金線是預期的機身影像路徑，粉紅 X 是起飛位置提示。點 HUD，按一次空白鍵，等摘要顯示 `path_end`。若標示 synthetic，僅驗證合成影像，仍需確認現場構圖。SIM 不會連線 Tello。

| 手動校正 | 操作 |
|---|---|
| 3 · ROI | 拖曳範圍包含完整圖形、外側飛行軌跡和起降地面。Enter 或空白鍵儲存。 |
| 4 · 比例 | 圓形點白線直徑兩端，方形點同一條白邊的兩個相鄰頂點，按 150 cm 換算。R 重點，S 儲存。 |
| 5 · 紅色 HSV | 右側遮罩應完整留下紅帶，地面和牆面保持黑色。S 儲存。 |

## 真機離線操作

1. 保持選單開啟。關閉其他飛控，開啟 Tello 並連接它的 Wi-Fi。選 **6** 檢查連線、電量與遙測，這步不會起飛。地面測試不能排除空中故障。
2. 輸入 **`LIVE official`** 或 **`LIVE backup`**。每趟先清空視野，程式在現有 ROI 內自動校正、學背景。等 **WAIT_START** 才把機身放到標記。確認版本、方向、地面和追蹤。黃色十字提示機身位置，青色標記可對照同一工作階段首次有效擺位。若需要重學背景按 B，重校正按 C，操作前先清空視野。
3. 人員退出飛行區，點 HUD **只按一次空白鍵**。EARLY 表示程式根據影像和遙測提早接管，圓形最早在起飛指令送出 2.90 秒後、方形 2.50 秒後才可能符合條件。ACK 表示先收到起飛回覆。不要因為等回覆而重按。OBS 為診斷資訊。
4. **若追蹤失準、持續靠板、明顯掉高、偏離飛行區或通訊異常，結束本批。** L 請求降落，飛行中 Q／Esc 請求降落並退出。降落觀察畫面可隔至少 1 秒再按 L。目視確認已落地停槳，才可依畫面提示按 G。E 為緊急停槳，會失去升力。
5. 正常落地、確認停槳並查看摘要後，依電量、機況及場地狀況手動選下一趟。換電後重連 Wi-Fi，再選 6。整批結束後按 Q 離開選單、切回網路。程式不自動連飛。

## 怎麼看結果

- `summary.csv` 先看 `reason=path_end`。圓形核對 `net_deg`，方形核對 `corners=4`、`lap_complete` 和 `lap_pct`。LIVE 的 `score_duration_s` 從機身中心沿板面法線投影首次進入紅帶，算到控制器由 TRACKING 進入 LAND_ALIGN。碰紅後的爬升及等待接管都計入。目標是穩定少於 20 秒。`tracking_s` 只算循跡，`airborne_s_est` 估算離地至落地。後者另有 20 秒工程目標。
- 比較全程 `zone_all_in_pct`、`zone_all_in_s`、`zone_all_near_s`、`zone_all_far_s` 和 `zone_all_unknown_s`。第一區 ≤ 2.5 cm，第二區 > 2.5 且 < 5 cm，第三區 ≥ 5 cm。以時間戳積分，缺測另列。單一正面相機僅能估計深度與偏差，分界與權重仍待助教確認。
- 圓形 SIM 的整圈模型成績看 `sim_red_lap_s`、`sim_red_in_pct`，方形看 `score_source=sim_truth` 的 `score_duration_s`、`zone_all_in_pct`。模擬無法驗證真機通訊、絕對深度或落地時間。
- 每趟自動寫入 `logs/`，名稱含圖形、角色、版本和模式。用 `config.yaml` 快照內的 `project.session_id` 及 `trial` 核對同批紀錄。原片、HUD、命令、遙測、投影與其他完整紀錄只存本機。保留樣本為 `r10_log_01`、`r8_log_01`、`s16_log_01`、`s18_log_01` 及各自的 `_02`。原始快照沿用當時的版本名稱，新安裝無須下載。

## 整合驗證

每版用合成場景跑兩趟，另以第一趟保留的實飛空景圖加入模擬機身跑一趟。12 次均為 `path_end`，都使用視覺辨識及控制迴路。下表是模型輸出，時間從首次碰紅到確認完圈。每次執行的時間與擾動會略有差異。

| 版本 | 合成兩趟計分秒 | 合成兩趟第一區 | 現場空景 SIM 計分秒 | 空景 SIM 第一區 |
|---|---:|---:|---:|---:|
| R10 | 15.15 / 15.15 | 67.87% / 67.35% | 14.99 | 73.90% |
| R8 | 15.20 / 15.31 | 72.55% / 71.48% | 15.05 | 78.62% |
| S16 | 18.89 / 18.90 | 83.09% / 84.96% | 19.04 | 81.34% |
| S18 | 19.05 / 18.94 | 81.68% / 83.30% | 19.28 | 80.44% |

另將八趟實飛的已記錄位置、寬度、時間步長及觀測狀態，同時送入整合前後控制器。3,699 筆的四軸 RC、階段與降落請求一致。回放只能比較歷史輸入下的控制輸出。

`python/field_session.py` 提供選單，`field_profile.py` 定義四版，`main.py` 共用相機、接管、控制迴路、錄影和降落。圓形與方形分別使用 `mission_manager.py` 和 `square_mission.py`。方形的預測與完圈進度見 `square_predict.py`、`square_path.py`。兩種圖形共用 `zone_metrics.py` 的時間積分。

在專案根目錄啟用虛擬環境後可執行以下離線驗證。無視窗 SIM 使用合成場景，會寫入本機紀錄。另可在圓形 SIM 加上 `--slow-start` 測試首趟延遲。

```powershell
python -B -m unittest discover
python -B python/main.py SIM official --shape circle --headless
python -B python/main.py SIM backup --shape circle --headless
python -B python/main.py SIM official --shape square --headless
python -B python/main.py SIM backup --shape square --headless
```
