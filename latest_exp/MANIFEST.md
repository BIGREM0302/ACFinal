# Latest Experiment Snapshots (`latest_exp/`)

自動由 `python/collect_latest_exp.py` 從 `logs/` 收集三種場景各自最新一筆完整飛行紀錄。

| 場景模式 | 來源紀錄資料夾 | 總時長 (s) | TRACKING RMSE (cm) | 執行階段 |
| :--- | :--- | :---: | :---: | :--- |
| `theme1_circle` | `20261129_160350_theme1_circle_live` | 49.0 | 3.80 | `GO_TO_START -> TRACKING -> LAND_ALIGN -> LANDED` |
| `theme1_square` | `20261129_160106_theme1_square_live` | 72.6 | 3.50 | `GO_TO_START -> TRACKING -> LAND_ALIGN -> LANDED` |
| `theme2_race` | `20261129_161835_theme2_race_live` | 56.3 | 3.51 | `GO_TO_START -> TRACKING -> LASER_GUIDANCE -> LAND_ALIGN -> LANDED` |
