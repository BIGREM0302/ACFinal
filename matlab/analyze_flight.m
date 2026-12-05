%% analyze_flight.m
% NTUEE 自動控制實驗 Final Project - 飛行後數據分析與報告自動出圖腳本
% 嚴格遵守實驗規範：「數據請寫程式計算，勿用視覺、滑鼠擷取數據」
% 功能：
%   1. 自動載入 Final/logs/ 中最新一筆 *_data.mat 實驗數據 (亦可手動指定 matPath)
%   2. 程式化計算時域規格 (Rise Time, Settling Time, Overshoot, Steady-State Error, RMSE)
%   3. 匯出 4 張 300 DPI 高解析度圖檔 + 數據摘要表 (.txt / .mat)

clearvars -except matPath; clc; close all;
thisDir = fileparts(mfilename('fullpath'));
finalDir = fileparts(thisDir);
logDir = fullfile(finalDir, 'logs');
cfg = read_config(fullfile(finalDir, 'config.yaml'));

% 若想分析指定檔案，可取消註解並修改檔名：
% matPath = fullfile(logDir, '20261124_140000_theme1_circle_live_data.mat');
if ~exist('matPath', 'var') || isempty(matPath)
    files = [dir(fullfile(logDir, '*', 'data.mat')); dir(fullfile(logDir, '*_data.mat'))];
    if isempty(files)
        error('在 %s 找不到飛行紀錄 data.mat！請先執行 Python 主程式。', logDir);
    end
    [~, idx] = max([files.datenum]);
    matPath = fullfile(files(idx).folder, files(idx).name);
elseif ~isfile(matPath)
    rootDir = fileparts(finalDir);
    if isfile(fullfile(rootDir, matPath))
        matPath = fullfile(rootDir, matPath);
    elseif isfile(fullfile(finalDir, matPath))
        matPath = fullfile(finalDir, matPath);
    elseif isfile(fullfile(logDir, matPath))
        matPath = fullfile(logDir, matPath);
    end
end

fprintf('正在分析飛行數據：%s\n', matPath);
D = load(matPath);

[matParentDir, baseName, ~] = fileparts(matPath);
if strcmpi(baseName, 'data')
    outPlotDir = fullfile(matParentDir, 'plots');
else
    outPlotDir = fullfile(logDir, ['plots_' baseName]);
end
if ~exist(outPlotDir, 'dir'); mkdir(outPlotDir); end

t = double(D.time_s(:));
phase_id = double(D.phase_id(:));
x_cm = double(D.real_x_cm(:));
z_cm = double(D.real_y_cm(:));
tx_cm = double(D.target_x_cm(:));
tz_cm = double(D.target_y_cm(:));
nx_cm = double(D.nearest_x_cm(:));
nz_cm = double(D.nearest_y_cm(:));
ex_cm = double(D.err_x_cm(:));
ez_cm = double(D.err_z_cm(:));
er_cm = double(D.err_radial_cm(:));
rc_a = double(D.rc_a(:));
rc_c = double(D.rc_c(:));
wps_cm = double(D.waypoints_cm);
wps_px = double(D.waypoints_px);
px_x = double(D.px_x(:));
px_y = double(D.px_y(:));

% 將時間歸零到起飛/開始控制瞬間
t = t - t(1);

% 有效追蹤區間 (Phase >= 2: TRACKING / LASER_GUIDANCE)
activeMask = (phase_id == 2 | phase_id == 3) & ~isnan(x_cm) & ~isnan(z_cm);
trackMask  = (phase_id == 2) & ~isnan(x_cm) & ~isnan(z_cm);

if ~any(trackMask)
    warning('無 TRACKING (phase=2) 資料，改以所有有效資料計算。');
    trackMask = ~isnan(x_cm) & ~isnan(z_cm);
end

t_tr = t(trackMask) - t(find(trackMask, 1, 'first'));
er_tr = er_cm(trackMask);

%% ========================================================================
% 1. 程式化時域規格計算 (禁止視覺/滑鼠擷取)
%% ========================================================================
tolPct = cfg.analysis.settling_tolerance_pct;  % e.g. 5.0%
tailPct = cfg.analysis.steady_state_tail_pct;  % e.g. 40.0%
nTr = numel(er_tr);
tailStart = max(1, floor(nTr * (1 - tailPct/100)));

% 穩態誤差 (Steady-State Error): 取後段穩定飛行區間之平均與 RMS 徑向誤差
ess_mean_cm = mean(er_tr(tailStart:end), 'omitnan');
ess_rms_cm  = sqrt(mean(er_tr(tailStart:end).^2, 'omitnan'));
rmse_all_cm = sqrt(mean(er_tr.^2, 'omitnan'));
max_err_cm  = max(er_tr);

% 若閉迴路軌跡幾何上接近圓形（不再綁定檔名字串，支援通用 theme1 任意封閉形狀），
% 則計算半徑追蹤響應 R(t) 與理想半徑之 stepinfo 指標 (直接對應講義 p.6 的 Mp, ts, tr, ess 定義!)
isClosed = isfield(D, 'closed_loop') && double(D.closed_loop(1)) == 1;
if isClosed && size(wps_cm, 1) >= 12
    cx_w = mean(wps_cm(:,1));
    cz_w = mean(wps_cm(:,2));
    r_w = hypot(wps_cm(:,1) - cx_w, wps_cm(:,2) - cz_w);
    isCircle = (mean(r_w) > 10) && (std(r_w) / mean(r_w) < 0.04);
else
    isCircle = contains(lower(char(D.mode)), 'circle');
end
if isCircle
    cx = mean(wps_cm(:,1));
    cz = mean(wps_cm(:,2));
    R_ideal = mean(hypot(wps_cm(:,1) - cx, wps_cm(:,2) - cz));
    R_actual = hypot(x_cm(trackMask) - cx, z_cm(trackMask) - cz);
    R_dev = R_actual - R_ideal;

    % Settling Time ts: 誤差 |R_dev| 進入並維持在容許帶 (tolPct% of R_ideal) 內的時刻
    band_cm = (tolPct / 100) * R_ideal;
    outside = find(abs(R_dev) > band_cm);
    if isempty(outside)
        ts_s = 0;
    elseif outside(end) == nTr
        ts_s = t_tr(end);
    else
        ts_s = t_tr(outside(end) + 1);
    end
    overshoot_pct = max(0, (max(R_actual) - R_ideal) / R_ideal * 100);
else
    R_ideal = NaN;
    band_cm = 7.5; % 5% of 150 cm
    outside = find(er_tr > band_cm);
    if isempty(outside)
        ts_s = 0;
    elseif outside(end) == nTr
        ts_s = t_tr(end);
    else
        ts_s = t_tr(outside(end) + 1);
    end
    overshoot_pct = (max_err_cm / 150.0) * 100;
end

% Rise Time (暫態對準階段 10%->90% 收斂至穩態誤差)
err0 = er_tr(1);
if err0 > ess_mean_cm + 1.0
    y_norm = (err0 - er_tr) / max(1e-6, err0 - ess_mean_cm);
    i10 = find(y_norm >= 0.1, 1, 'first');
    i90 = find(y_norm >= 0.9, 1, 'first');
    if ~isempty(i10) && ~isempty(i90) && i90 >= i10
        tr_s = t_tr(i90) - t_tr(i10);
    else
        tr_s = NaN;
    end
else
    tr_s = 0.0;
end

total_flight_s = t(end);

fprintf('\n==================== 實驗效能定量分析結果 ====================\n');
fprintf('關卡模式 (Mode)          : %s\n', char(D.mode));
fprintf('PIDF X (Kp, Ki, Kd, Tf)  : [%.3f, %.3f, %.3f, %.3f]\n', D.kp_x, D.ki_x, D.kd_x, D.tf_x);
fprintf('PIDF Z (Kp, Ki, Kd, Tf)  : [%.3f, %.3f, %.3f, %.3f]\n', D.kp_z, D.ki_z, D.kd_z, D.tf_z);
fprintf('總飛行時間 (Total Time)  : %.2f s\n', total_flight_s);
fprintf('Rise Time (t_r)          : %.3f s\n', tr_s);
fprintf('Settling Time (t_s, %.0f%%) : %.3f s (Tolerance Band = %.2f cm)\n', tolPct, ts_s, band_cm);
fprintf('Overshoot (M_p)          : %.2f %%\n', overshoot_pct);
fprintf('Steady-State Error (e_ss): %.2f cm (Mean) | %.2f cm (RMS)\n', ess_mean_cm, ess_rms_cm);
fprintf('全程 RMSE / Max Error    : %.2f cm / %.2f cm\n', rmse_all_cm, max_err_cm);
fprintf('==============================================================\n');

%% ========================================================================
% 2. 匯出 300 DPI 報告圖表
%% ========================================================================
dpi = cfg.analysis.figure_dpi;

% --- Figure 1: 影像疊圖對比 (實際軌跡 vs 理想路線) ---
fig1 = figure('Name', 'Trajectory Overlay', 'Position', [100, 100, 960, 580], 'Color', 'w');
bgCand = '';
if isfield(D, 'bg_image_path') && isfile(char(D.bg_image_path))
    bgCand = char(D.bg_image_path);
elseif isfile(fullfile(matParentDir, 'bg.jpg'))
    bgCand = fullfile(matParentDir, 'bg.jpg');
end
if ~isempty(bgCand)
    bg = imread(bgCand);
    imshow(bg); hold on;
else
    set(gca, 'YDir', 'reverse'); hold on; grid on; axis equal;
end
plot(wps_px(:,1), wps_px(:,2), 'c--', 'LineWidth', 2.5);
validPx = activeMask & ~isnan(px_x);
scatter(px_x(validPx), px_y(validPx), 16, er_cm(validPx), 'filled');
colormap(jet); cb = colorbar; ylabel(cb, 'Radial Error (cm)');
if any(validPx)
    iStart = find(validPx, 1, 'first');
    plot(px_x(iStart), px_y(iStart), 'go', 'MarkerSize', 10, 'LineWidth', 2.5);
end
title(sprintf('Actual Flight Trajectory vs Ideal Path (%s)', strrep(char(D.mode), '_', '\_')));
legend('Ideal Centerline (Ref)', 'Actual Trajectory (Color = Error)', 'Start', 'Location', 'southoutside', 'Orientation', 'horizontal');
exportgraphics(fig1, fullfile(outPlotDir, '01_Trajectory_Overlay.png'), 'Resolution', dpi);

% --- Figure 2: 實體公分座標 (2D Physical Trajectory in cm) ---
fig2 = figure('Name', 'Physical 2D Path (cm)', 'Position', [120, 120, 820, 680], 'Color', 'w');
% 影像 y 軸向下，轉為高度向上 (H = max_y - z_cm) 更符合直觀物理高度
y_flip = max([wps_cm(:,2); z_cm(activeMask)], [], 'omitnan');
plot(wps_cm(:,1), y_flip - wps_cm(:,2), 'b--', 'LineWidth', 2.2); hold on;
plot(x_cm(trackMask), y_flip - z_cm(trackMask), 'r-', 'LineWidth', 2.0);
if any(phase_id == 3)
    laserMask = (phase_id == 3) & ~isnan(x_cm);
    plot(x_cm(laserMask), y_flip - z_cm(laserMask), 'm-', 'LineWidth', 2.2);
    legend('Ideal Reference Path', 'Actual Track Flight', 'Laser Guidance Flight', 'Location', 'best');
else
    legend('Ideal Reference Path', 'Actual Flight Path', 'Location', 'best');
end
axis equal; grid on;
xlabel('Horizontal Position X (cm)'); ylabel('Vertical Height Z (cm)');
title(sprintf('2D Physical Path Comparison (RMSE = %.2f cm, e_{ss} = %.2f cm)', rmse_all_cm, ess_mean_cm));
exportgraphics(fig2, fullfile(outPlotDir, '02_Path_Comparison_2D_cm.png'), 'Resolution', dpi);

% --- Figure 3: 時域規格響應與誤差曲線 (Transient & Steady-State Analysis) ---
fig3 = figure('Name', 'Time-Domain Specs', 'Position', [140, 140, 1100, 720], 'Color', 'w');

subplot(3, 1, 1);
plot(t(activeMask), tx_cm(activeMask), 'k--', 'LineWidth', 1.4); hold on;
plot(t(activeMask), x_cm(activeMask), 'b-', 'LineWidth', 1.8);
grid on; ylabel('X (cm)'); title('X-axis Position Tracking vs Reference');
legend('Reference Target X', 'Actual Drone X', 'Location', 'best');

subplot(3, 1, 2);
plot(t(activeMask), tz_cm(activeMask), 'k--', 'LineWidth', 1.4); hold on;
plot(t(activeMask), z_cm(activeMask), 'r-', 'LineWidth', 1.8);
grid on; ylabel('Z (img-y cm)'); title('Z-axis Position Tracking vs Reference');
legend('Reference Target Z', 'Actual Drone Z', 'Location', 'best');

subplot(3, 1, 3);
plot(t_tr, er_tr, 'm-', 'LineWidth', 1.8); hold on;
yline(band_cm, 'g--', 'LineWidth', 1.5);
yline(ess_mean_cm, 'k:', 'LineWidth', 1.5);
if ~isnan(ts_s) && ts_s > 0 && ts_s < t_tr(end)
    xline(ts_s, 'b--', sprintf('t_s = %.2fs', ts_s), 'LabelVerticalAlignment', 'top');
end
grid on; xlabel('Tracking Time (s)'); ylabel('Radial Error (cm)');
title(sprintf('Path Tracking Error & Tolerance Band (e_{ss}=%.2f cm, M_p=%.2f%%, t_s=%.2fs)', ...
    ess_mean_cm, overshoot_pct, ts_s));
legend('Radial Error e_r(t)', sprintf('Tolerance Band (%.1f cm)', band_cm), 'Steady-State Mean', 'Location', 'best');
exportgraphics(fig3, fullfile(outPlotDir, '03_TimeDomain_Response_and_Specs.png'), 'Resolution', dpi);

% --- Figure 4: 控制器輸出 RC 指令與狀態機流程 ---
fig4 = figure('Name', 'Control Effort RC', 'Position', [160, 160, 1100, 560], 'Color', 'w');
subplot(2, 1, 1);
plot(t, rc_a, 'b-', 'LineWidth', 1.5); hold on;
plot(t, rc_c, 'r-', 'LineWidth', 1.5);
grid on; ylabel('RC Command (-100~100)');
title('PIDF Controller Output (RC Commands)');
legend('RC a (Roll / X)', 'RC c (Throttle / Z)', 'Location', 'best');

subplot(2, 1, 2);
stairs(t, phase_id, 'k-', 'LineWidth', 2);
yticks(0:6);
yticklabels({'WAIT', 'TAKEOFF', 'TRACKING', 'LASER', 'LAND\_ALIGN', 'LANDED', 'GO\_START'});
ylim([-0.5 6.5]); grid on;
xlabel('Time (s)'); ylabel('Mission Phase');
title('Mission State Machine Timeline');
exportgraphics(fig4, fullfile(outPlotDir, '04_Control_Commands_RC.png'), 'Resolution', dpi);

% 儲存定量摘要表
summaryPath = fullfile(outPlotDir, 'metrics_summary.txt');
fid = fopen(summaryPath, 'w', 'n', 'UTF-8');
fprintf(fid, 'File: %s\nMode: %s\n', matPath, char(D.mode));
fprintf(fid, 'Track X PIDF: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', D.kp_x, D.ki_x, D.kd_x, D.tf_x);
fprintf(fid, 'Track Z PIDF: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', D.kp_z, D.ki_z, D.kd_z, D.tf_z);
fprintf(fid, 'Total Time (s): %.3f\n', total_flight_s);
fprintf(fid, 'Rise Time t_r (s): %.3f\n', tr_s);
fprintf(fid, 'Settling Time t_s (s): %.3f\n', ts_s);
fprintf(fid, 'Overshoot M_p (%%): %.3f\n', overshoot_pct);
fprintf(fid, 'Steady-State Error Mean (cm): %.3f\n', ess_mean_cm);
fprintf(fid, 'Steady-State Error RMS (cm): %.3f\n', ess_rms_cm);
fprintf(fid, 'Full-Run RMSE (cm): %.3f\n', rmse_all_cm);
fprintf(fid, 'Max Error (cm): %.3f\n', max_err_cm);
fclose(fid);

save(fullfile(outPlotDir, 'metrics_summary.mat'), 'total_flight_s', 'tr_s', 'ts_s', ...
    'overshoot_pct', 'ess_mean_cm', 'ess_rms_cm', 'rmse_all_cm', 'max_err_cm');

fprintf('\n✅ 所有報告圖檔與數據摘要已儲存至：%s\n', outPlotDir);
