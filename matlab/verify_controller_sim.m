%% verify_controller_sim.m
% 讀取 Final/config.yaml 的控制器參數與 Lab 1 受控體模型，進行飛行前閉迴路模擬驗證：
%   1. X / Z 軸 Step Response, Bode Margin, Root Locus
%   2. 自動計算時域規格 (RiseTime, SettlingTime, Overshoot, SteadyStateError)
%   3. 2D 圓形軌跡閉迴路模擬

clear; clc; close all;
thisDir = fileparts(mfilename('fullpath'));
finalDir = fileparts(thisDir);
cfg = read_config(fullfile(finalDir, 'config.yaml'));

logDir = fullfile(finalDir, 'logs');
if ~exist(logDir, 'dir'); mkdir(logDir); end

% 1. 建立 Lab 1 受控體模型
ref = cfg.lab1_lab3_reference;
Gx = tf(ref.Gx_num, ref.Gx_den);
Gz = tf(ref.Gz_num, ref.Gz_den);

% 物理位置空間受控體模型：將 RC 輸入轉換為速度響應 (cm/s) 再積分為位置 (cm)
% G_pos(s) = (sim_rc_to_vel_cm_s * G_norm(s)) / s
k_vel = ref.sim_rc_to_vel_cm_s;
Gx_norm = Gx / dcgain(Gx);
Gz_norm = Gz / dcgain(Gz);
Px_pos = tf(k_vel, [1 0]) * Gx_norm;
Pz_pos = tf(k_vel, [1 0]) * Gz_norm;

% 2. 讀取 config.yaml 中當前的 Track PIDF 參數
px = cfg.controller.track_pid.x;
pz = cfg.controller.track_pid.z;
Cx_phys = pid(px.kp, px.ki, px.kd, px.tf);
Cz_phys = pid(pz.kp, pz.ki, pz.kd, pz.tf);

Tx_cl = feedback(Cx_phys * Px_pos, 1);
Tz_cl = feedback(Cz_phys * Pz_pos, 1);

% 3. 程式化計算時域規格 (Step Info)
tolPct = cfg.analysis.settling_tolerance_pct;
infoX = stepinfo(Tx_cl, 'SettlingTimeThreshold', tolPct/100);
infoZ = stepinfo(Tz_cl, 'SettlingTimeThreshold', tolPct/100);
essX = abs(1 - dcgain(Tx_cl));
essZ = abs(1 - dcgain(Tz_cl));

fprintf('=== 飛行前物理閉迴路模擬規格驗證 (Settling Band = %.1f%%) ===\n', tolPct);
fprintf('X 軸 (Kp=%.3f, Ki=%.3f, Kd=%.3f, Tf=%.3f):\n', px.kp, px.ki, px.kd, px.tf);
fprintf('   RiseTime = %.3f s | SettlingTime = %.3f s | Overshoot = %.2f%% | e_ss = %.4f\n', ...
    infoX.RiseTime, infoX.SettlingTime, infoX.Overshoot, essX);
fprintf('Z 軸 (Kp=%.3f, Ki=%.3f, Kd=%.3f, Tf=%.3f):\n', pz.kp, pz.ki, pz.kd, pz.tf);
fprintf('   RiseTime = %.3f s | SettlingTime = %.3f s | Overshoot = %.2f%% | e_ss = %.4f\n', ...
    infoZ.RiseTime, infoZ.SettlingTime, infoZ.Overshoot, essZ);

% 4. 繪製飛行前驗證圖 (Step + Bode + 2D 圓形軌跡模擬)
fig = figure('Name', 'Pre-flight Controller Verification', 'Position', [80, 80, 1400, 480], 'Color', 'w');

subplot(1, 3, 1);
[yx, tx] = step(Tx_cl, 8);
[yz, tz] = step(Tz_cl, 8);
plot(tx, yx, 'b-', 'LineWidth', 2); hold on;
plot(tz, yz, 'r-', 'LineWidth', 2);
yline(1.0, 'k--');
yline(1 + tolPct/100, 'k:', 'Alpha', 0.6);
yline(1 - tolPct/100, 'k:', 'Alpha', 0.6);
grid on; title('Closed-Loop Step Response (X & Z)');
xlabel('Time (s)'); ylabel('Normalized Position');
legend('X-axis (Roll)', 'Z-axis (Throttle)', 'Ideal', 'Location', 'southeast');

subplot(1, 3, 2);
margin(Cx_phys * Px_pos); grid on;
title('Open-Loop Bode & Margin (X-axis)');

subplot(1, 3, 3);
t_sim = linspace(0, 16, 400);
R_cm = 75.0;
omega = 2*pi / 12.0;
x_ref = R_cm * cos(omega * t_sim - pi/2);
z_ref = R_cm * sin(omega * t_sim - pi/2) + R_cm;
x_sim = lsim(Tx_cl, x_ref, t_sim);
z_sim = lsim(Tz_cl, z_ref, t_sim);
plot(x_ref, z_ref, 'k--', 'LineWidth', 1.8); hold on;
plot(x_sim, z_sim, 'b-', 'LineWidth', 2);
axis equal; grid on;
title('Simulated 2D Circle Tracking (R = 75 cm)');
xlabel('X (cm)'); ylabel('Z (cm)');
legend('Ideal Path', 'Simulated Drone', 'Location', 'best');

outPng = fullfile(logDir, 'preflight_controller_sim.png');
exportgraphics(fig, outPng, 'Resolution', cfg.analysis.figure_dpi);
fprintf('已儲存飛行前控制驗證圖：%s\n', outPng);
