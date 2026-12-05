# 組員交接快速上手指南 (Handout README)

這份文件是給**新接手的組員**在自己電腦上 **5 分鐘內接手開跑、進實驗室 R422 直接實飛＋出報告** 用的。  
*(完整參數調校與選單 `1`~`16` 詳細對照請看 [`README.md`](README.md)。)*

---

## 一、 第一次拿到 Repo：電腦環境安裝（3 分鐘）

```bash
git clone https://github.com/BIGREM0302/ACFinal.git
cd ACFinal
pip install -r requirements.txt
```

- **Python 版本**：建議 `3.10` ~ `3.12`，套件在 [`requirements.txt`](requirements.txt)（`numpy`, `opencv-python`, `scipy`, `PyYAML`）。
- **啟動方式**：在 Windows 上直接雙擊 **`run_final.bat`**（或在 `ACFinal\` 執行 `.\run_final.bat`）。
  - *註：`run_final.bat` 會先找本機 conda 環境，找不到就會自動改用你系統 PATH 裡的 `python`。*
- **MATLAB（可選）**：只有飛完要跑數據分析/出報告圖（選單 `13`~`15`）才需要 MATLAB（建議含 Control System Toolbox、System Identification Toolbox）。

---

## 二、 先在自己電腦確認環境裝對（免無人機、免相機）

1. 雙擊開啟 `run_final.bat`。
2. 試跑實景照片乾跑模擬（Theme 1 已統一為 `theme1` 任意封閉形狀演算法，免區分圓/方）：
   - **`4`**：Theme 1 圓形實拍 (`realPhotos/Circle_crop.jpg`)
   - **`5`**：Theme 1 方形實拍 (`realPhotos/Square_crop.jpg`，可觀察歪斜看板貼合與轉角圓滑化)
   - **`6`**：Theme 2 計時賽 (`realPhotos/LaserDirect (1).jpg`，進雷射階段後用**滑鼠移動**模擬雷射筆)
   - **`7`**：Theme 1 合成牆測試（可任選圓形 / 歪斜四邊形 / 五邊形）
3. 視窗出現後按 **`SPACE`** 起飛，看到綠色追蹤框沿著青色路線飛完一圈並自動存檔到 `logs/`，就代表你電腦的環境 **100% OK**！

---

## 三、 目前專案進度與 R422 實飛交接重點

### 目前系統狀態（已驗證可飛）
- **Theme 1（`1`，`--mode theme1`）**：已整合為**通用任意封閉軌跡演算法**（距離場中線＋自動貼齊紅帶內白色線＋紅帶內轉角圓滑化），無論鏡頭拍到圓形、方形、傾斜看板或其他封閉圖形皆可直接飛行。
- **起飛地板殘影問題已修好**：`vision_tracker.py` 已開啟 `suppress_brighter_hole: true`，起飛後不會再誤鎖地上殘影。
- **Theme 2（`2`，`--mode theme2_race`）**：無 BFS 修剪中線追蹤＋轉角圓滑化，且綠光雷射筆已校正（`vision_laser.color: "green"`、`green_hsv_low: [45, 28, 200]`、`green_hsv_high: [96, 255, 255]`、`min_brightness_v: 200`）。

### 換你的筆電／換場地去 R422 時必檢查 3 件事
1. **確認 USB 攝影機編號（`camera.index`）**：
   - 先插上外接 USB Webcam 再跑選單 **`9`** 或 **`10`**；如果跳出來的是「筆電內建鏡頭」，去 [`config.yaml`](config.yaml) 把 `camera.index: 0` 改成 `1`（`backend: "dshow"` 保持不變，避免 Windows 卡住）。
2. **腳架移動或換角度後重做校正（全部在 `run_final.bat` 按數字即可）**：
   - **`10`**：滑鼠框出白牆 `ROI`（Enter 用實機鏡頭，框好按 `ENTER` 自動存回 `config.yaml`）。
   - **`11`**：點牆上已知 `150 cm` 兩端點（連按兩次 `Enter`，點完按 `Enter` 自動存回 `px2cm`）。
   - **`12`**：檢查 `red` / `blue` / `laser_green` 遮罩（現場燈光差異大時微調，按 **`S` 或 `Enter`** 直接存回 `config.yaml`）。
   - **`9`**：不連飛機純開實機鏡頭預覽，確認**青色理想路徑**貼合白線（與黃色起步方向箭頭）、手持飛機移動與靜止都抓得到綠框。
3. **連 `TELLO-xxxxxx` Wi-Fi 前**：
   - 先取消筆電常用 Wi-Fi 的「自動連線」（避免無網路自動斷線），裝上槳葉保護罩後按 **`8`** 測連線與手動方向。
   - 無人機擺牆前 **`60 ~ 80 cm`**、**機頭（黑鏡頭端）朝牆**、人員退開後按 **`1`**（Theme 1 任意封閉軌跡）或 **`2`**（Theme 2 計時賽），等 1 秒學完背景按 **`SPACE`** 起飛。

---

## 四、 飛完立刻出報告圖 & 調參數

- 每次飛行紀錄都會存在本機 `logs/<時間>_<模式>_<sim|live>/`（已被 `.gitignore` 排除，不會推上 Git）。
- 若要同步最新實飛影片與數據給組員，執行 `run_final.bat` 的 **`16`**（或 `python python/collect_latest_exp.py`）會自動抓取最新實飛資料到 **[`latest_exp/`](latest_exp/MANIFEST.md)** 供 `git push`；簡報預覽為 **[`Preview_Presentation.pptx`](Preview_Presentation.pptx)**。
- 在 `run_final.bat` 按：
  - **`13`**：自動抓最新一筆紀錄算出 $t_r, t_s, M_p, e_{ss}, \text{RMSE}$ 並匯出 **4 張 300 DPI 報告圖**到 `logs/.../plots/`。
  - **`14`**：用實飛資料反推真實受控體模型（SysID）並產出重調後 PIDF（選 `y` 可直接寫回 `config.yaml`）。
- 常見熱鍵（滑鼠焦點留在 HUD 視窗）：**`SPACE`** 起飛 / 手動切下一階段｜**`L`** 安全降落｜**`E`** 緊急停槳｜**`Q`/`ESC`** 降落並存檔離開。
