# Handover Report for Claude — NTUEE Automatic Control Final Project (Real Tello Flight Optimization)

> **Date:** 2026-12-23 (post 2026-12-22 R422 live-flight campaign)
> **Workspace:** `c:\Users\maxch\OneDrive\文件\MATLAB\Final`
> **Python Runtime:** `C:\Users\maxch\miniconda3\envs\bci_env\python.exe`
> **Git Repo:** `Final/` (branch `main`, remote `origin` = `BIGREM0302/ACFinal.git`, last pushed commit `7e22a3a`; local uncommitted working-tree changes are the latest 2026-12-22 flight fixes — **do NOT revert them**).

---

## 1. Mission Goal & Hard Acceptance Criteria

We are flying a **real Ryze Tello** in front of a vertical white wall (`R422`) tracked by an external **30 FPS USB webcam** (`1280×720`, cropped ROI). The competition runs groups simultaneously from pressing `SPACE`.

### User's Ideal Target Performance (Live Real Tello)
1. **Total Flight Time `<= 20.0 s`** (from `SPACE` press -> takeoff -> full 360° closed loop -> `LANDED`!). Currently our fastest clean live run (`20261222_172748`) is **`22.98 s` total** (`18.31 s` pure tracking) — we need to shave **~3.5–5.0 s** cleanly.
2. **Tight Trajectory Tracking (Stay strictly INSIDE the red band!)**:
   - Red tape band half-width is roughly **~7–8 cm** around the cyan centerline.
   - Currently `RMSE = 6.2–7.7 cm`, `maxErr = 15–18 cm`, with `19–26%` of frames `> 10 cm` (clearly bulging outside the red tape at Top-Left `9:30–11:30` and zig-zagging on the left vertical edge!).
   - **Target:** `RMSE <= 4.0–4.5 cm`, `P90 <= 7.5 cm`, `maxErr <= 10.0 cm` (visually glued inside the red band on **both Circle AND Square / arbitrary closed loops**!).
3. **Zero Mid-Flight Drops / Crashes (100% Safety Invariant)**:
   - NEVER weaken or bypass the closed-loop vertical fall-arrest guard (`_apply_fall_arrest_guard` + `+85 RC` emergency climb override). Earlier runs without it suffered Vortex Ring State (VRS) floor crashes on the left descent!
4. **Fast, Zero-Overshoot Takeoff-to-Track Entry**:
   - Currently still takes `3.4–5.1 s` from `SPACE` until the drone starts moving along the circle (user still feels entry is too late!). Target: start moving smoothly along the track by **`~3.0–3.5 s`** with zero vertical stall and zero overshoot.
5. **Close-to-Wall Constant Depth (`depth_hold`)**:
   - User wants the drone to fly **close to the wall (without touching it, holding a steady safe gap ~35–50 cm)** at high speed along the track.
6. **Generalization**:
   - Must work seamlessly on **Theme 1 Circle**, **Theme 1 Square / Tilted Quad / Custom closed loop**, and **Theme 2 Race** (open S-track + laser guidance).

---

## 2. Hard Workspace Rules & Pitfalls (READ BEFORE EDITING!)

1. **`Final/run_final.bat` MUST BE STRICT WINDOWS `CRLF (\r\n)`**:
   - Text-editing tools often rewrite `.bat` files as LF (`\n`), which breaks Windows `cmd.exe` `call`/`goto` labels and causes the shell to crash/exit!
   - **Mandatory check after any edit to `run_final.bat`:** verify `data.count(b'\n') == data.count(b'\r\n')`.
2. **NEVER overwrite `Final/config.backup.yaml`** (user's original backup).
3. **Preserve live R422 camera calibration** in `Final/config.yaml` (`camera.index: 0`, `camera.backend: "dshow"`, `camera.roi`, `camera.px2cm`, `vision_track.red_hsv_*`, `vision_drone.shadow_thresh`). Only tune control/tracking/driver parameters unless intentionally improving calibration algorithms.
4. **Clean up temporary logs**: Whenever running `main.py --headless --dry-run` for testing, delete the newly created `Final/logs/*_sim` test directories afterward so `Final/logs/` stays clean.
5. **PowerShell 5.1**: Do not rely on bash `&&` or complex inline `python -c` quoting; write Python analysis/test scripts to scratch files instead.
6. **Current uncommitted modified files** (already live-tested and working — build on top of these!):
   - `Final/config.yaml`
   - `Final/python/auto_calibrate.py` (wooden-floor flat-box bug FIXED & verified!)
   - `Final/python/hud_visualizer.py` (cropped-ROI text overlap FIXED & `TAKING OFF...` banner added!)
   - `Final/python/main.py` (asymmetric presets + pre-dir battery check + low-bat warning)
   - `Final/python/mission_manager.py` (asymmetric Z limits/FF + closed-loop `vz` fall-arrest guard + `vx` governor + launch boost + physical `depth_ref` guard)
   - `Final/python/pid_controller.py` (asymmetric `output_min`/`output_max` anti-windup)
   - `Final/python/tello_driver.py` (`SO_REUSEADDR` + UDP buffer drain + 5s `WAIT_START` keepalive + `early_takeoff_handoff_s: 2.3`)
   - `Final/run_final.bat` (updated speed preset menu, strict CRLF verified)

---

## 3. Complete Real-Flight Dataset Inventory (`Final/logs/`)

Every run directory contains `data.csv`, `data.mat`, `config.yaml`, `bg.jpg`, `raw.mp4`, and `hud.mp4`. **You have 13 real live flights from 2026-12-22 plus 3 from 2026-11-29 — use this rich dataset for exact empirical System Identification & offline replay!**

### A. Latest Round (2026-12-22 17:27–17:32) — **5/5 Completed, 0 Crashes, 0 Disconnects!**

| Run Folder | Preset / Active Config | `t0` -> `t_end` (Track) | `t_mov` (lag) | RMSE / P90 / Max | `>10cm` / `>15cm` | `max\|vx\|` / `max_vy↓` | `Bat` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`20261222_172748_theme1_live`** | **Fast** (`ff 26/48/-22`, `max 46/62/-25`) | `2.34 -> 22.98s` (**18.31s**) | `5.11s` (+2.77s) | **7.30** / 13.0 / 18.0 cm | 18.7% / 2.6% | `104` / `+31` cm/s | 74->63% | Fastest clean lap! `GO_TO_START` stall 2.0s; Top-Left RMSE `10.0cm`; left half took `11.5s`! |
| **`20261222_172834_theme1_live`** | **Fast** (`ff 26/48/-22`, `max 46/62/-25`) | `2.34 -> 24.22s` (**19.48s**) | `4.46s` (+2.12s) | **7.53** / 14.2 / 17.6 cm | 20.4% / 4.4% | `105` / `+25` cm/s | 52->39% | Started `27cm` above START (`GO_TO_START` 2.0s); Top-Left RMSE `10.8cm`, left half `12.1s`. |
| **`20261222_172944_theme1_live`** | **Safe** (`ff 22/36/-18`, `max 38/50/-22`) | `2.34 -> 24.19s` (**19.66s**) | `4.26s` (+1.92s) | ~7.4 cm | — | — | 29->29% | Completed cleanly even at 29% bat! `GO_TO_START` 1.8s. |
| **`20261222_173027_theme1_live`** | **Safe** (`ff 22/36/-18`, `max 38/50/-22`) | `2.32 -> 24.23s` (**21.40s**) | **`3.38s`** (+1.07s) | **7.68** / 12.7 / 15.0 cm | 26.2% / 0.0% | `88` / `+25` cm/s | 29->25% | Skipped `GO_TO_START`! Moved by `3.38s`! Survived 25% bat! Left half `13.4s` & cut inside Bottom-Left. |
| **`20261222_173212_theme1_live`** | **Cons.** (`ff 17/28/-16`, `max 32/42/-20`) | `2.34 -> 28.85s` (**26.03s**) | `5.14s` (+2.80s) | **6.17** / 10.2 / 11.8 cm | 11.8% / 0.0% | `74` / `+22` cm/s | 47->33% | Tightest RMSE (`6.17cm`), but `launch_boost` expired at `3.54s` before Tello accepted `rc`! |

### B. Earlier 2026-12-22 Flights (CRITICAL for VRS/Failure Modeling & SysID!)
- **`20261222_161000_theme1_live`**: Old `Biquad` + `ff_lead_x=1.15` + `max=65`. Violent `+65↔-65` X oscillation (`t=8.4..13.9s`) + `rc_c = -33..-41` triggered `-147 cm/s` VRS floor crash (`t=20.2..21.8s`).
- **`20261222_164456_theme1_live`** *(goldmine for VRS modeling!)*: `bat=63->52%`, Safe (`max_z_up=44, max_z_down=20`, NO `vz` guard). Smooth to Top-Left, then at `t=16.64s` (`h=190`, `rc_c=-20`) slipped from `16 -> 56 -> 116 cm/s` while lookahead `ez` stayed `+7.5cm` (blinding `Kd`!). Even `+44` couldn't exit VRS (`vy` locked at `+46..+48 cm/s` to floor).
- **`20261222_164612_theme1_live`** *(goldmine for low-bat VRS modeling!)*: `bat=33->21%`, Safe (`max_z_up=44, max_z_down=20`, NO `vz` guard). Smooth down to `h=120`, then at `t=21.74s` slipped `24 -> 94 cm/s`; `+44` only slowed sink to `+56 cm/s` into floor.
- **`20261222_164951_theme1_live`** & **`20261222_165255_theme1_live`**: Clean full-circle completions (RMSE `6.35 / 7.31 cm`, `t_end = 30.3 / 26.7 s`) with earlier `rc_c = -20 / -23`. Great for measuring static roll deadzone (`164951` froze 2.65 s at `rc_a = +14`!).
- **`20261222_164718`**, **`164735`**: Low-battery (`<20%`) startup aborts (no `data.csv`).
- **`20261222_165211_theme1_live`**: **IGNORE** (user noted auto-calib was bad & aborted early; also revealed the `16 px` `depth_ref` bug which is already fixed).

### C. Earlier 2026-11-29 Flights (Square & Theme 2 Real Data!)
- **`20261129_160106_theme1_square_live`**: Real Square live flight!
- **`20261129_160350_theme1_circle_live`**: Real Circle live flight!
- **`20261129_161835_theme2_race_live`**: Real Theme 2 live flight!

---

## 4. Empirically Identified Real-Tello Physics (CRITICAL — Differs Sharply from Lab 1 Sim!)

Do **NOT** tune solely on the zero-delay Lab 1 simulator (`Gx: wn=1.0, zeta=0.45, delay=0`). Real Tello in R422 behaves very differently:

| Physical Property | Lab 1 Dry-Run Sim | **Measured Real Tello (Across 10+ R422 Live Flights)** |
| :--- | :---: | :--- |
| **Total Loop Transport Delay** | `0 ms` | **`210 – 260 ms`** (6–8 frames at 30 Hz: webcam + OpenCV + Wi-Fi + Tello inner loop) |
| **Roll (`rc_a`) Static Deadzone** | `0` | **`~14 – 16 RC`** from hover! (`rc_a = +14` gave `0 cm/s` for 2.65 s in `164951`; `rc_a = ±12` barely nudges on left vertical edge -> causes zig-zag!). Kinetic deadzone while moving is `~8 – 10 RC`. |
| **Roll (`rc_a`) Dynamics** | `wn=1.0, zeta=0.45, K=1.4` | **`wn = 2.4–3.1 rad/s`, `zeta = 0.50–0.85`**, `K_x = 1.2–2.2 cm/s/RC`. **Low drag at high speed**: sustained `rc_a = -27..-30` across the top arc accelerates up to **`-88..-105 cm/s`**! |
| **Throttle UP (`+rc_c`)** | `K=1.4` | Deadzone `~10–14 RC`; linear & safe: `+30 -> 20 cm/s`, `+45 -> 32 cm/s`, `+58 -> 40–45 cm/s`. |
| **Throttle DOWN (`-rc_c`)** | `K=1.4` | **BISTABLE NONLINEARITY!** `-10..-15`: deadzone (`0–2 cm/s`). `-16..-25`: slow VPS shelf (`11–18 cm/s` steady!). **`<= -28`** (or VPS glitch / low bat at `-20` without `vz` braking): **VRS runaway (`60 -> 150 cm/s`)!** Once in VRS, `+44` is NOT enough to arrest (`-75 + 28 = -47 cm/s` sink); needs **`+80..+85` emergency override** triggered immediately on measured `vz_down`! |
| **Tello `takeoff` Timing** | Instant | Lifts off at `~0.9 s`; reaches hover `h = 50–70 cm` (`y = 168–188 cm`, **10–27 cm ABOVE circle bottom `y=195 cm`**) by `~2.3–2.5 s`; Tello firmware starts obeying `rc` around **`t ≈ 3.0–3.5 s`** (`173027` moved at `3.38 s`!); SDK `"ok"` arrives late at `4.4–5.6 s`. |
| **BBox Width (`depth_hold`)** | Static silhouette | Real Tello width = `17.5 cm` -> `~37–46 px` at `px2cm = 0.476`. Hard banking transiently narrows apparent `bbox_w` by ~10–15%. |

---

## 5. Deep Diagnosis of the 3 Remaining Gaps (From `172748`–`173212`)

### Gap 1 — Takeoff Entry Still Too Late (`t_mov = 3.38–5.14 s`)
Look at `172748`, `172834`, `172944`, `173027`, `173212`:
1. **`GO_TO_START` Vertical Descent Stall (`-1.8 to -2.0 s` wasted!)**:
   - In `172748`, `172834`, `172944`, Tello's built-in `takeoff` rose to `y = 168–177 cm` (`18–27 cm` directly ABOVE `START` at `y = 195 cm`).
   - Because `er = 18.1–26.9 cm > go_to_start.tolerance_cm (18.0)`, `MissionManager` entered `GO_TO_START` and crept **straight down** at `vy = 3–8 cm/s` for **`2.0 FULL SECONDS` (`t = 2.34 -> 4.32 s`)** before even starting `TRACKING`!
   - Meanwhile `173027` happened to hover at `y = 182.8 cm` (`er = 12 cm <= 18 cm`), skipped `GO_TO_START` completely, and started moving right at **`t = 3.38 s`** (`1.7 s` faster than `172748`!).
   - **Key Insight:** When `|err_x_to_start| <= 20 cm` and Tello is `0..32 cm` **above** `START` (normal Tello takeoff height!), **NEVER waste 2 s descending vertically in `GO_TO_START`!** Immediately enter `TRACKING` (or a smooth diagonal curved intercept onto the lower-right arc) so Tello accelerates forward while smoothly dropping onto the red line!
2. **`launch_boost_window_s = 1.2 s` Expired Prematurely (`173212` bug!)**:
   - Early handoff triggers at `t = 2.34 s`, while Tello firmware ignores `rc` until `~3.0–3.5 s`.
   - In `173212`, `launch_boost` timed out at `t = 2.34 + 1.2 = 3.54 s`, dropping `rc_a` from `+26` back to `+15` (deadzone!) right when Tello woke up, wasting another `1.6 s`!
   - **Fix:** Gate `launch_boost` on **actual motion achieved** (`abs(vx) < 15 cm/s` and displacement `< 12 cm`) with a `3.5 s` safety ceiling instead of `1.2 s`!

### Gap 2 — Flying Off-Track / Not Tight Enough (`RMSE = 6.2–7.7 cm`, `maxE = 15–18 cm`)
Every single one of the 5 HUD trajectory images (`172748`–`173212`) shows the **EXACT same 3 geometric defects**:
1. **Top-Left Bulge Outside Red Band (`Top-Left 90°..180°`: `RMSE = 9.4–10.8 cm`, `maxE = 15.0–15.6 cm`!)**:
   - Across the top (`12:00`), `max|vx|` STILL hit **`88–105 cm/s`** even with `max_vx_cm_s = 54` (`vx_brake_gain = 0.55` was too gentle against `ff_x = 26` + `230 ms` transport delay!).
   - Because there is **NO 230 ms latency prediction (Smith Predictor / lead position)** and **NO centripetal inward feedforward (`a_c = v^2 * kappa`)**, `100 cm/s` horizontal momentum flings Tello `15 cm` outside the circle at `10:30`!
2. **Left-Edge Horizontal Zig-Zag Ripples (`9:00–10:30` clock)**:
   - Visible on ALL 5 trajectories! Why? On the vertical left descent, `unit_tan[0] ≈ 0`, so `ff_x ≈ 0`. Small cross-track X errors output `rc_a = ±12` (`min_effective_rc = 12`), which is **STILL inside Tello's `~14–16 RC` static roll deadzone**! So X drifts off-line until `ex` grows big enough to break `16 RC`, then snaps back abruptly -> 2–3 zig-zag kinks down the left side!
3. **Bottom-Left Inside Cut (`7:00–8:00` clock, `RMSE = 7.4–8.6 cm` on `173027`/`173212`)**:
   - When descending slowly (`14–15 cm/s`) with fixed `lookahead_cm = 7.5 cm`, the lookahead target sits well to the right of the drone, pulling X inward faster than Z can descend -> cuts inside the red circle!

### Gap 3 — Where the Remaining ~4 Seconds Are Hiding to Hit `<= 20.0 s` Total!
Look at the quadrant time budget of `172748` (`22.98 s` total, `18.31 s` tracking):
- `0.00 -> 2.34 s`: Tello physical liftoff (`2.34 s` — hardware floor)
- `2.34 -> 5.11 s`: **`2.77 s` wasted** in `GO_TO_START` + deadzone launch! -> Cut to **`~1.0 s`** (**saves `-1.8 s`**!)
- **Right Half Climb** (`Bottom-Right 4.0 s + Top-Right 2.9 s`): **`6.9 s`** at `33–40 cm/s` with great **`4.4 cm` RMSE**! (Can cleanly hit **`~6.0 s`**!)
- **Left Half Descent** (`Top-Left 6.0 s + Bottom-Left 5.5 s`): **`11.5 s` (63% of the entire tracking time!!)** creeping at only **`15–18 cm/s`** (`rc_c = -25`, `emg_up_frames = 0`!).
  - Notice `emg_up_frames` was **ZERO** across all 5 flights (`max_vy_down = +22..+31 cm/s`)!
  - If we regulate descent cleanly at **`26–30 cm/s`** via a **Closed-Loop Descent Velocity Servo** (actively modulating `-c` based on real-time `vz_down` feedback, backed by the unbreakable `+85 RC` fall-arrest guard!), the left half drops from **`11.5 s` -> `~7.0–7.5 s` (saves `-4.0 to -4.5 s`!)**.
- **Projected Total Time (`SPACE` -> `LANDED`):** `2.3 s + 1.0 s + 6.2 s + 7.3 s + 0.4 s` = **`~17.2 – 18.5 s` TOTAL** (safely under `20.0 s`!), with **`RMSE <= 4.0 cm`**!

---

## 6. Recommended Overnight Engineering Plan for Claude

### Step 1 — Build a Calibrated Real-Tello Replay & System-ID Digital Twin (HIGHEST LEVERAGE!)
- Write an offline SysID + benchmark script (put scratch scripts outside `Final/` or clean up, OR put a clean reusable tool in `Final/python/` if helpful) that fits a realistic nonlinear Tello plant directly to the 2026-12-22 live flights (`164951`, `165255`, `172748`, `172834`, `172944`, `173027`, `173212`, plus `164456` & `164612` VRS drop cases, plus `1129` Square!):
  - Include: **`230 ms` (7-frame) transport delay**, **static (`15 RC`) vs kinetic (`9 RC`) roll deadzone**, **nonlinear top-arc low-drag X acceleration**, **asymmetric Z climb vs VPS-shelf/VRS-cliff descent**, and **battery-sag factor**.
  - Validate the digital twin by replaying `172748`'s exact `rc` commands (open-loop) and closed-loop `MissionManager` to confirm it reproduces:
    - `172748`'s `~18.3 s` tracking, `~7.3 cm` RMSE, `~100 cm/s` top-arc `vx`, and `10 cm` Top-Left bulge!
    - `164456` / `164612`'s VRS drop when the guard is disabled!
- **Every algorithmic change in Steps 2–4 MUST be benchmarked on BOTH:**
  1. This calibrated **Real-Tello Digital Twin** (Circle `172748/bg.jpg` + Square `Square_crop.jpg` + VRS-slip injection + low battery + multiple takeoff offsets!), AND
  2. The existing **Lab 1 `main.py --headless --dry-run`** E2E suite (Circle, Square, Theme 2, AutoCalib)!

### Step 2 — Upgrade Control Architecture in `mission_manager.py` (Precision + Speed!)
1. **230 ms Predictive State Compensation (Smith-Predictor / Lead Position)**:
   - Use smoothed `(vx, vy)` to extrapolate where the drone will actually be when our `rc` command takes effect (`tau_pred ≈ 0.16–0.22 s`, tuned on the real-Tello twin!):
     `pred_px = drone_px + v_px * tau_pred`
   - Computing waypoint projection, cross-track error, and upcoming curvature from `pred_px` eliminates the 7-frame phase lag that caused the Top-Left overshoot (`max|vx|=105 cm/s`) and corner lag on Squares!
2. **Frenet-Serret Decomposition (Cross-Track Normal `e_n` + Along-Track Velocity `v_t`) + Curvature Centripetal Feedforward**:
   - Separate control into:
     - **Along-track (Tangent `t_hat`)**: Regulate tangential speed `v_t` toward a curvature-aware target speed `v_target(kappa)` (e.g. `42–50 cm/s` on straights/right climb, `38–44 cm/s` across top arc so it NEVER rockets to `105 cm/s`!, `26–30 cm/s` on left descent, slowing proactively into 90° square corners!).
     - **Cross-track (Normal `n_hat`, strictly perpendicular to path)**: Dedicated Normal PIDF (`kp_n`, `kd_n`, `ki_n`) driving `e_n -> 0` PLUS **Centripetal Inward Feedforward** (`u_centripetal = k_c * v_t^2 * kappa_signed`, pointing inward toward center of curvature!).
   - This simultaneously eliminates:
     - Top-Left outward bulge (`10 cm` -> `< 4 cm`),
     - Bottom-Left inward cut (`8 cm` -> `< 3 cm`), and
     - Lookahead mixing between along-track speed and cross-track error!
3. **Deadzone-Compensated Smooth Roll Output (Fix Left-Edge Zig-Zag!)**:
   - Instead of jumping straight to `±12` (still stuck inside Tello's `15 RC` static deadzone!) or chattering `±16`, use a smooth deadzone map when `|vx|` is small and `|e_n| > error_deadband_cm`: smoothly bias active cross-track roll across the real `14–16 RC` breakaway threshold proportionally, with velocity damping (`-kd_vx * vx`) so it settles cleanly on the centerline without zig-zagging!
4. **Closed-Loop Descent Velocity Servo + Unbreakable Fall-Arrest Guard**:
   - Currently `rc_c = -25` sat on the slow `17 cm/s` VPS shelf for `11.5 s`.
   - Design a **Closed-Loop Descent Velocity Controller** (PI/proportional servo on `v_desc_err = v_desc_target - vz_down` with `v_desc_target ≈ 26–28 cm/s` Fast / `21 cm/s` Safe):
     - Carefully explore whether gentle closed-loop modulation around `-24..-27` (NEVER letting open-loop hold `<= -28` if `vz_down` is accelerating!) lifts average descent from `17 cm/s` -> `25–28 cm/s` safely — **OR** verify from `161000`/`164456`/`164612`/`172748` where the exact safe threshold lies (remember `161000` jumped to `143 cm/s` at `-26..-33`, so keep `max_z_down` conservative unless closed-loop `vz` feedback proves 100% bounded with `230 ms` delay!).
     - Even if `rc_c` stays capped at `-26`, combining:
       - `-2.0 s` from takeoff fix,
       - `-1.2 s` from brisker right-side climb (`40–48 cm/s`) + smoother top arc (`45–50 cm/s` without overshooting!),
       - `-1.5 to -2.5 s` from faster, cleaner descent (`22–26 cm/s` without left-edge zig-zag stalling!),
       already puts total time solidly at **`17.5 – 19.5 s` TOTAL** with zero VRS risk!

### Step 3 — Ultra-Fast Takeoff-to-Track Entry (`mission_manager.py` & `tello_driver.py`)
1. **Eliminate the 2.0 s `GO_TO_START` Vertical Descent Stall**:
   - When `takeoff` finishes with Tello hovering `0–32 cm` above `START` and `|err_x| <= 22 cm` (like `172748`, `172834`, `172944`), **do NOT enter vertical `GO_TO_START`**! Immediately enter `TRACKING` with a smooth curved intercept onto the lower-right arc (or blend target onto `waypoints[0..12]` ahead of `drone_x`).
   - Only use `GO_TO_START` when Tello is genuinely far off laterally (`|err_x| > 22 cm`) or far below `START` (`err_z < -20 cm`, e.g. board mounted high).
2. **Fix `launch_boost` Expiry Bug (`173212`)**:
   - Keep `launch_boost` active until `abs(vx) >= 15 cm/s` OR `distance_from_launch >= 12 cm` (with a `3.5 s` safety timeout instead of `1.2 s`).
   - Verify no derivative kick on transition into cruise.
3. **Double-Check `tello_driver.py` Early Handoff (`early_takeoff_handoff_s`)**:
   - Confirm `2.0–2.3 s` + `h >= 30 cm` is optimal and clean; check if logging `takeoff` `"ok"` arrival timestamp in console/CSV helps diagnose exact firmware wakeup time on the next live run!

### Step 4 — Polish `depth_hold` for Close-to-Wall High-Speed Flight & Verify All Modes
1. Check `bw` vs `rc_b` in `172748`–`173212`:
   - In `172748`, `ref = 43.0 px`, `bw` dropped to `30.5–35.6 px` during fast segments (`rc_b = -9..-12`), pulling slightly back from wall.
   - Check in `172748/raw.mp4` whether `bw` shrank because the drone genuinely drifted closer to the wall, OR because rolling/pitching narrowed apparent width. If rolling narrows `bw`, slightly compensate or tighten `depth_hold` damping during high `|rc_a|` so it holds a razor-steady close wall distance without touching the wall!
2. Verify **ALL** of the following pass 100% before finishing:
   - `Final/run_final.bat` strict `CRLF (\r\n)` (`0` bare LF).
   - `auto_calibrate.py` all 7 real-photo & wide wooden-floor tests.
   - Calibrated Real-Tello Digital Twin across:
     - **Circle** (`172748/bg.jpg`): **total `<= 19.5 s` (including 2.3s takeoff + 1.0s wakeup!)**, **`RMSE <= 4.5 cm`**, **`maxE <= 10 cm`**, **0 crashes** under normal, VRS-slip, and low-battery (`25%`)!
     - **Square** (`realPhotos/Square_crop.jpg`): **`<= 20–21 s`**, tight 90° corners (`maxX <= 6 cm`), **0 crashes**!
     - **5 takeoff offsets** (`(0, -10)`, `(0, -25)`, `(11, -10)`, `(0, +25)`, `(-15, -15)`): all enter smoothly without stalling!
   - Full `main.py --headless --dry-run` E2E on `172748/bg.jpg` (`--auto-calibrate`), `Circle_crop.jpg`, `Square_crop.jpg`, `LaserDirect (1).jpg` (`theme2_race`), and `--speed-preset safe` (and remove all temp `*_sim` test logs afterward!).
   - Keep `Final/config.yaml` clean, well-commented in Traditional Chinese, and compatible with MATLAB scripts in `Final/matlab/` (`read_config.m`, `analyze_flight.m`, `sysid_and_retune.m`).

---

## 7. Key Files Quick Reference

| File | Responsibility |
| :--- | :--- |
| `Final/config.yaml` | Single source of truth for Python + MATLAB parameters |
| `Final/python/mission_manager.py` | **Primary target for overnight upgrade** (state machine, takeoff entry, Frenet/Smith-predictor path controller, centripetal FF, `vx`/`vz` governors, fall-arrest, `depth_hold`) |
| `Final/python/pid_controller.py` | Parallel PIDF + asymmetric anti-windup (+ optional `BiquadCompensator`, keep disabled for real Tello) |
| `Final/python/tello_driver.py` | Real Tello UDP driver (`SO_REUSEADDR`, buffer drain, 5s keepalive, early takeoff handoff) + Lab 1 `SimulatedTelloDriver` |
| `Final/python/main.py` | Main 30 Hz control loop, CLI speed presets (`fast`/`safe`/`conservative`), logging (`.csv`, `.mat`, `config.yaml`, `raw.mp4`, `hud.mp4`) |
| `Final/python/auto_calibrate.py` | One-click ROI + `px2cm` + HSV + lighting calibration (already fixed & verified) |
| `Final/python/hud_visualizer.py` | Side-by-side live HUD renderer (already fixed for cropped ROI layout) |
| `Final/run_final.bat` | Interactive Windows launcher (**MUST stay strict CRLF!**) |

---

## 8. Suggested Deliverable from Claude in the Morning

When you finish your overnight work, please update/append a brief **`CLAUDE_PROGRESS.md`** (or summary) with:
1. Exact fitted Real-Tello SysID model parameters & validation error against `172748` / `172834` / `173027` / `164456` / `1129_square`.
2. Before-vs-after benchmark table (Circle + Square + VRS-slip + Takeoff offsets) showing total time, tracking time, `RMSE`, `P90`, `maxErr`, and safety margins.
3. Exact list of modified files & any new `config.yaml` keys, so Gemini and the user can immediately review and run the next live R422 flight!
