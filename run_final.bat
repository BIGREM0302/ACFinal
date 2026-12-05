@echo off
cd /d "%~dp0"
set "PY_EXE=C:\Users\maxch\miniconda3\envs\bci_env\python.exe"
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
echo    8. Tello Wi-Fi Diagnostics + Manual RC Test (tello_manual_test.py)
echo    9. LIVE Camera Preview - Dry-Run No Drone (Check ROI / Track / Mask)
echo   10. Calibrate Camera ROI Crop        [saves camera.roi]
echo   11. Calibrate Pixel Scale px2cm      [saves camera.px2cm]
echo   12. Calibrate HSV Color Mask         [saves red/blue/laser HSV]
echo.
echo  [POST-FLIGHT MATLAB ANALYSIS and TUNING - Headless]
echo   13. MATLAB Analyze Latest Flight + Export 300 DPI Plots (analyze_flight.m)
echo   14. MATLAB Real-Flight SysID + PIDF Re-Tune (sysid_and_retune.m)
echo   15. MATLAB Pre-Flight Lab1/Lab3 Verification (sync + verify_controller_sim)
echo   16. Collect Latest Theme 1 / Theme 2 Logs to latest_exp\ (for Git Push)
echo.
echo    0. Exit
echo ========================================================================
set "choice="
set /p "choice=Select option (0-16, Enter = 3): "
if "%choice%"=="" set "choice=3"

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
goto :menu

:opt1
"%PY_EXE%" python\main.py --mode theme1 --live --video camera
goto :after_cmd

:opt2
"%PY_EXE%" python\main.py --mode theme2_race --live --video camera
goto :after_cmd

:opt3
"%PY_EXE%" python\main.py
goto :after_cmd

:opt4
"%PY_EXE%" python\main.py --mode theme1 --dry-run --video "realPhotos\Circle_crop.jpg"
goto :after_cmd

:opt5
"%PY_EXE%" python\main.py --mode theme1 --dry-run --video "realPhotos\Square_crop.jpg"
goto :after_cmd

:opt6
"%PY_EXE%" python\main.py --mode theme2_race --dry-run --video "realPhotos\LaserDirect (1).jpg"
goto :after_cmd

:opt7
set "syn_s="
set /p "syn_s=Synthetic shape [1=circle, 2=tilted square, 3=pentagon] (Enter=1): "
if "%syn_s%"=="" set "syn_s=1"
set "syn_arg=synthetic_circle"
if "%syn_s%"=="2" set "syn_arg=synthetic_square"
if "%syn_s%"=="3" set "syn_arg=synthetic_custom"
"%PY_EXE%" python\main.py --mode theme1 --dry-run --video %syn_arg%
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
"%PY_EXE%" python\main.py --mode %mode_arg% --dry-run --video camera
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

:after_cmd
echo.
pause
goto :menu
