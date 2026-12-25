@echo off
cd /d "%~dp0.."
set "PY_EXE=.venv\Scripts\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=%USERPROFILE%\miniconda3\envs\bci_env\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"

:menu
cls
echo ========================================================================
echo  NTUEE Automatic Control Lab - Final Project Launcher
echo  All parameters are loaded from Final\config.yaml
echo ========================================================================
echo  [LIVE FLIGHT - Real Tello + USB Camera]
echo    1. LIVE Theme 1 - Any Closed Loop (Circle / Square / Tilted / Custom)
echo    2. LIVE Theme 2 - Race            (S-Track + Laser Guidance + Pad Land)
echo    3. Run main.py strictly following config.yaml
echo.
echo  [SIMULATION / DRY-RUN - No Drone or Field Needed]
echo    4. SIM on RealPhoto - Theme 1 on Circle (Circle_crop.jpg)
echo    5. SIM on RealPhoto - Theme 1 on Square (Square_crop.jpg)
echo    6. SIM on RealPhoto - Theme 2 Race      (LaserDirect (1).jpg)
echo    7. SIM on Synthetic Wall - Theme 1 (Choose Circle / Tilted Square / Pentagon)
echo.
echo  [LIVE CALIBRATION and HARDWARE CHECK - Run via Menu, Zero CLI Needed]
echo    A. ONE-CLICK AUTO-CALIBRATE          [Auto ROI + px2cm + HSV + Lighting!]
echo    8. Tello Wi-Fi Diagnostics + Manual RC Test (tello_manual_test.py)
echo    9. LIVE Camera Preview - Dry-Run No Drone (Check ROI / Track / Mask)
echo   10. Manual Calibrate Camera ROI Crop   [saves camera.roi]
echo   11. Manual Calibrate Pixel Scale px2cm [saves camera.px2cm]
echo   12. Manual Calibrate HSV Color Mask    [saves red/blue/laser HSV]
echo.
echo  [POST-FLIGHT MATLAB ANALYSIS and TUNING - Headless]
echo   13. MATLAB Analyze Latest Flight + Export 300 DPI Plots (analyze_flight.m)
echo   14. MATLAB Real-Flight SysID + PIDF Re-Tune (sysid_and_retune.m)
echo   15. MATLAB Pre-Flight Lab1/Lab3 Verification (sync + verify_controller_sim)
echo   16. Collect Latest Theme 1 / Theme 2 Logs to latest_exp\ (for Git Push)
echo.
echo  [MODEL and SIMULATION TOOLS - Python]
echo   17. Update Tello Model from Latest Live Flights (fit_tello_model.py)
echo   18. Monte-Carlo Benchmark on the Identified Tello (twin_benchmark.py)
echo   19. Report Figures: Model Fit, Kp/Ki/Kd Effect, Actual vs Ideal (report_figures.py)
echo.
echo    0. Exit
echo ========================================================================
set "choice="
set /p "choice=Select option (0-19 or A, Enter = 3): "
if "%choice%"=="" set "choice=3"

if /i "%choice%"=="a" goto :optA
if "%choice%"=="0" goto :eof
if "%choice%"=="1" goto :opt1
if "%choice%"=="2" goto :opt2
if "%choice%"=="3" goto :opt3
if "%choice%"=="4" goto :opt4
if "%choice%"=="5" goto :opt5
if "%choice%"=="6" goto :opt6
if "%choice%"=="7" goto :opt7
if "%choice%"=="8" goto :opt8
if "%choice%"=="9" goto :opt9
if "%choice%"=="10" goto :opt10
if "%choice%"=="11" goto :opt11
if "%choice%"=="12" goto :opt12
if "%choice%"=="13" goto :opt13
if "%choice%"=="14" goto :opt14
if "%choice%"=="15" goto :opt15
if "%choice%"=="16" goto :opt16
if "%choice%"=="17" goto :opt17
if "%choice%"=="18" goto :opt18
if "%choice%"=="19" goto :opt19
goto :menu

:optA
echo.
echo  [ONE-CLICK AUTO-CALIBRATION]
echo  Automatically detects wall ROI, Red/Blue HSV, px2cm scale and room lighting!
echo    Enter = camera, Theme 1 board (LIVE, save)      p = photo test,  s = synthetic test (no save)
echo    2     = camera, Theme 2 race board (LIVE, save)  2p = Theme 2 photo test (no save)
set "ac_src="
set /p "ac_src=Source [Enter / 2 / p / 2p / s]: "
if /i "%ac_src%"=="2" goto :optA_race
if /i "%ac_src%"=="2p" goto :optA_race_photo
set "ac_cm="
set /p "ac_cm=Known Theme 1 circle diameter / square side in cm (Enter=150): "
if "%ac_cm%"=="" set "ac_cm=150"
if /i "%ac_src%"=="p" goto :optA_photo
if /i "%ac_src%"=="s" goto :optA_syn
"%PY_EXE%" python\auto_calibrate.py --video camera --mode theme1 --known-cm %ac_cm%
goto :after_cmd
:optA_photo
"%PY_EXE%" python\auto_calibrate.py --video "realPhotos\SquareCircle (4).jpg" --mode theme1 --known-cm %ac_cm% --no-save
goto :after_cmd
:optA_syn
"%PY_EXE%" python\auto_calibrate.py --video synthetic_square --mode theme1 --known-cm %ac_cm% --no-save
goto :after_cmd
:optA_race
"%PY_EXE%" python\auto_calibrate.py --video camera --mode theme2_race
goto :after_cmd
:optA_race_photo
"%PY_EXE%" python\auto_calibrate.py --video "realPhotos\LaserDirect (1).jpg" --mode theme2_race --no-save
goto :after_cmd

:opt1
call :ask_speed
"%PY_EXE%" python\main.py --mode theme1 --live --video camera --auto-calibrate %SPD_ARGS%
goto :after_cmd

:opt2
call :ask_speed
"%PY_EXE%" python\main.py --mode theme2_race --live --video camera --auto-calibrate %SPD_ARGS%
goto :after_cmd

:opt3
call :ask_speed
"%PY_EXE%" python\main.py %SPD_ARGS%
goto :after_cmd

:opt4
call :ask_speed
"%PY_EXE%" python\main.py --mode theme1 --dry-run --auto-calibrate --video "realPhotos\Circle_crop.jpg" %SPD_ARGS%
goto :after_cmd

:opt5
call :ask_speed
"%PY_EXE%" python\main.py --mode theme1 --dry-run --auto-calibrate --video "realPhotos\Square_crop.jpg" %SPD_ARGS%
goto :after_cmd

:opt6
call :ask_speed
"%PY_EXE%" python\main.py --mode theme2_race --dry-run --auto-calibrate --video "realPhotos\LaserDirect (1).jpg" %SPD_ARGS%
goto :after_cmd

:opt7
set "syn_s="
set /p "syn_s=Synthetic shape [1=circle, 2=tilted square, 3=pentagon] (Enter=1): "
if "%syn_s%"=="" set "syn_s=1"
set "syn_arg=synthetic_circle"
if "%syn_s%"=="2" set "syn_arg=synthetic_square"
if "%syn_s%"=="3" set "syn_arg=synthetic_custom"
call :ask_speed
"%PY_EXE%" python\main.py --mode theme1 --dry-run --video %syn_arg% %SPD_ARGS%
goto :after_cmd

:opt8
"%PY_EXE%" python\tello_manual_test.py
goto :after_cmd

:opt9
set "cam_m="
set /p "cam_m=Mode [1=theme1 (any closed loop), 2=theme2_race (open S-track)] (Enter=1): "
if "%cam_m%"=="" set "cam_m=1"
set "mode_arg=theme1"
if "%cam_m%"=="2" set "mode_arg=theme2_race"
call :ask_speed
"%PY_EXE%" python\main.py --mode %mode_arg% --dry-run --video camera %SPD_ARGS%
goto :after_cmd

:opt10
set "roi_src="
set /p "roi_src=Source [Enter=camera (LIVE), p=photo practice, r=reset ROI]: "
if /i "%roi_src%"=="r" goto :opt10_reset
if /i "%roi_src%"=="p" goto :opt10_photo
"%PY_EXE%" python\calibrate_roi.py --video camera
goto :after_cmd
:opt10_reset
"%PY_EXE%" python\calibrate_roi.py --reset
goto :after_cmd
:opt10_photo
"%PY_EXE%" python\calibrate_roi.py --video "realPhotos\SquareCircle (4).jpg" --no-save
goto :after_cmd

:opt11
set "sc_src="
set /p "sc_src=Source [Enter=camera (LIVE), p=photo practice (--no-save)]: "
set "known_cm="
set /p "known_cm=Known distance in cm (Enter=150): "
if "%known_cm%"=="" set "known_cm=150"
if /i "%sc_src%"=="p" goto :opt11_photo
"%PY_EXE%" python\calibrate_scale.py --video camera --known-cm %known_cm%
goto :after_cmd
:opt11_photo
"%PY_EXE%" python\calibrate_scale.py --video "realPhotos\Circle_crop.jpg" --known-cm %known_cm% --no-save
goto :after_cmd

:opt12
set "hsv_src="
set /p "hsv_src=Source [Enter=camera (LIVE), p=photo practice (--no-save)]: "
set "hsv_target="
set /p "hsv_target=Target [red/blue/laser_red/laser_green/marker] (Enter=red): "
if "%hsv_target%"=="" set "hsv_target=red"
if /i "%hsv_src%"=="p" goto :opt12_photo
"%PY_EXE%" python\calibrate_hsv.py --video camera --target %hsv_target%
goto :after_cmd
:opt12_photo
set "hsv_photo=realPhotos\Circle_crop.jpg"
if /i "%hsv_target%"=="blue" set "hsv_photo=realPhotos\LaserDirect (1).jpg"
"%PY_EXE%" python\calibrate_hsv.py --video "%hsv_photo%" --target %hsv_target% --no-save
goto :after_cmd

:opt13
matlab -batch "addpath('matlab'); run('matlab/analyze_flight.m');"
goto :after_cmd

:opt14
set "apply_cfg="
set /p "apply_cfg=Auto-write tuned PID to config.yaml? [y/N]: "
if /i "%apply_cfg%"=="y" goto :opt14_yes
matlab -batch "addpath('matlab'); autoUpdateConfig=false; run('matlab/sysid_and_retune.m');"
goto :after_cmd
:opt14_yes
matlab -batch "addpath('matlab'); autoUpdateConfig=true; run('matlab/sysid_and_retune.m');"
goto :after_cmd

:opt15
matlab -batch "addpath('matlab'); run('matlab/sync_pid_from_lab3.m'); run('matlab/verify_controller_sim.m');"
goto :after_cmd

:opt16
"%PY_EXE%" python\collect_latest_exp.py
goto :after_cmd

:opt17
set "fit_n="
set /p "fit_n=Number of latest live flights to use (Enter=2): "
if "%fit_n%"=="" set "fit_n=2"
"%PY_EXE%" python\fit_tello_model.py --last %fit_n%
set "fit_w="
set /p "fit_w=Write these values to config.yaml? [y/N]: "
if /i "%fit_w%"=="y" "%PY_EXE%" python\fit_tello_model.py --last %fit_n% --apply
goto :after_cmd

:opt18
"%PY_EXE%" python\twin_benchmark.py
goto :after_cmd

:opt19
"%PY_EXE%" python\report_figures.py
goto :after_cmd

:after_cmd
echo.
pause
goto :menu

:ask_speed
set "SPD_ARGS="
echo.
echo  Speed Profile (runtime only, does NOT edit config.yaml; also press [ / ] in HUD):
echo    1. Fast [Enter]           (horizontal 44, up 46, down 26 cm/s; Theme 2: 50 / 52 / 30)
echo    2. Safe First-Flight      (horizontal 32, up 32, down 20 cm/s)
echo    3. Conservative           (horizontal 26, up 26, down 16 cm/s)
echo    4. Custom (enter scale e.g. 0.85, OR "vx vup vdown" in cm/s e.g. 48 50 26)
echo    5. Legacy controller flown on 2026-12-22 (backup)
set "spd_c="
set /p "spd_c=Select speed [1-5, Enter=1]: "
if "%spd_c%"=="" goto :eof
if "%spd_c%"=="1" goto :eof
if "%spd_c%"=="2" goto :ask_speed_safe
if "%spd_c%"=="3" goto :ask_speed_cons
if "%spd_c%"=="4" goto :ask_speed_custom
if "%spd_c%"=="5" goto :ask_speed_legacy
goto :eof

:ask_speed_safe
set "SPD_ARGS=--speed-preset safe"
goto :eof

:ask_speed_cons
set "SPD_ARGS=--speed-preset conservative"
goto :eof

:ask_speed_legacy
set "SPD_ARGS=--controller legacy"
goto :eof

:ask_speed_custom
set "c_in="
set /p "c_in=Enter scale (e.g. 0.7) OR 'vx vup vdown' in cm/s (e.g. 48 50 26): "
if "%c_in%"=="" goto :eof
for /f "tokens=1-3" %%a in ("%c_in%") do (
    if "%%b"=="" (
        set "SPD_ARGS=--speed-scale %%a"
    ) else if "%%c"=="" (
        set "SPD_ARGS=--vx %%a --vup %%b"
    ) else (
        set "SPD_ARGS=--vx %%a --vup %%b --vdown %%c"
    )
)
goto :eof
