%% sysid_and_retune.m
% NTUEE 自動控制實驗 Final Project - 實飛數據系統鑑別 (Lab 1) + PIDF 重新調校 (Lab 3)
% 功能：
%   1. 從 Final/logs/<run>/data.mat 載入實飛輸入 (rc_a/rc_b, rc_c) 與位置輸出 (real_x_cm, real_y_cm)
%   2. 自動換算為速度響應並使用 System Identification Toolbox (tfest) 估測真實受控體模型 G_v(s) 與位置模型 P(s) = G_v(s)/s
%   3. 計算並比較「原本 config.yaml PIDF」vs「依實機模型重調後 PIDF」之 Step / Margin
%   4. 可選：開啟 MATLAB 互動式 pidTuner GUI，並用 write_pid_to_config() 寫回 config.yaml 給 Python 讀取

clearvars -except matPath openPidTuner autoUpdateConfig; clc; close all;
thisDir = fileparts(mfilename('fullpath'));
finalDir = fileparts(thisDir);
logDir = fullfile(finalDir, 'logs');
cfgPath = fullfile(finalDir, 'config.yaml');
cfg = read_config(cfgPath);

% === 操作開關 (在 MATLAB 桌面實戰時可將 openPidTuner 改為 true 打開拉桿介面) ===
if ~exist('openPidTuner', 'var'); openPidTuner = false; end
if ~exist('autoUpdateConfig', 'var'); autoUpdateConfig = false; end

% 1. 自動尋找最新一筆實飛 data.mat
if ~exist('matPath', 'var') || isempty(matPath)
    files = [dir(fullfile(logDir, '*', 'data.mat')); dir(fullfile(logDir, '*_data.mat'))];
    if isempty(files)
        error('在 %s 找不到飛行紀錄 data.mat！', logDir);
    end
    [~, idx] = max([files.datenum]);
    matPath = fullfile(files(idx).folder, files(idx).name);
end

fprintf('=== 載入實飛數據進行系統鑑別：%s ===\n', matPath);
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
y_cm = double(D.real_y_cm(:));

% 依 config.yaml 的 axis_mapping 還原實體正負號與通道
am = cfg.drone.axis_mapping;
if strcmpi(am.x_channel, 'pitch')
    ux_raw = double(D.rc_b(:));
else
    ux_raw = double(D.rc_a(:));
end
ux = ux_raw * double(am.x_sign);
uz = double(D.rc_c(:)) * double(am.z_sign);

% 擷取有效飛行追蹤區間 (TRACKING / LASER_GUIDANCE)
valid = (phase_id == 2 | phase_id == 3) & ~isnan(x_cm) & ~isnan(y_cm);
if nnz(valid) < 30
    error('有效飛行資料點數過少 (%d 點)，請先飛完至少數秒再進行系統鑑別。', nnz(valid));
end

t_v = t(valid) - t(find(valid, 1, 'first'));
ux_v = ux(valid);
uz_v = uz(valid);
x_v = x_cm(valid);
y_v = y_cm(valid);

% 重採樣至等距取樣時間 Ts (tfest 必須使用均勻取樣)
Ts = median(diff(t_v));
Ts = max(0.01, min(0.1, round(Ts, 4)));
t_u = (0:Ts:t_v(end))';
ux_u = interp1(t_v, ux_v, t_u, 'previous', 'extrap');
uz_u = interp1(t_v, uz_v, t_u, 'previous', 'extrap');
x_u  = smoothdata(interp1(t_v, x_v, t_u, 'linear', 'extrap'), 'movmean', 3);
y_u  = smoothdata(interp1(t_v, y_v, t_u, 'linear', 'extrap'), 'movmean', 3);

% 由位置微分取得實體速度 (cm/s)，建立 iddata
vx_u = gradient(x_u, Ts);
vz_u = gradient(y_u, Ts);

id_vx = iddata(vx_u, ux_u, Ts, 'InputName', 'RC_x', 'OutputName', 'Vel_x_cm_s');
id_vz = iddata(vz_u, uz_u, Ts, 'InputName', 'RC_z', 'OutputName', 'Vel_z_cm_s');

% 2. 系統鑑別：測試 1 階與 2 階模型 (含傳遞延遲估測)，選取穩定且 Fit% 較佳者
[Gv_x, fit_x, modelDesc_x] = fit_best_velocity_model(id_vx, cfg.lab1_lab3_reference.Gx_num, cfg.lab1_lab3_reference.Gx_den, 'X');
[Gv_z, fit_z, modelDesc_z] = fit_best_velocity_model(id_vz, cfg.lab1_lab3_reference.Gz_num, cfg.lab1_lab3_reference.Gz_den, 'Z');

% 位置受控體模型 P(s) = G_v(s) / s
s = tf('s');
P_real_x = Gv_x / s;
P_real_z = Gv_z / s;

fprintf('\n=== 實機系統鑑別結果 ===\n');
fprintf('X 軸速度模型 (%s, Fit = %.1f%%):\n', modelDesc_x, fit_x);
disp(Gv_x);
fprintf('Z 軸速度模型 (%s, Fit = %.1f%%):\n', modelDesc_z, fit_z);
disp(Gv_z);

% 3. 依實機模型自動設計保守穩健 PIDF (Phase Margin >= 60 deg)
px_cur = cfg.controller.track_pid.x;
pz_cur = cfg.controller.track_pid.z;
Cx_old = pid(px_cur.kp, px_cur.ki, px_cur.kd, px_cur.tf);
Cz_old = pid(pz_cur.kp, pz_cur.ki, pz_cur.kd, pz_cur.tf);

optsX = pidtuneOptions('PhaseMargin', 60, 'DesignFocus', 'reference-tracking');
optsZ = pidtuneOptions('PhaseMargin', 62, 'DesignFocus', 'reference-tracking');
[Cx_tuned, infoX_tune] = pidtune(P_real_x, 'PIDF', optsX);
[Cz_tuned, infoZ_tune] = pidtune(P_real_z, 'PIDF', optsZ);

% 限制濾波常數 Tf 不要過小造成高頻雜訊放大 (實機攝影機建議 Tf >= 0.03 s)
Cx_tuned.Tf = max(0.03, Cx_tuned.Tf);
Cz_tuned.Tf = max(0.03, Cz_tuned.Tf);

fprintf('=== 參數對照表 (原本 config.yaml vs 依實機重調建議) ===\n');
fprintf('X 軸原本: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', Cx_old.Kp, Cx_old.Ki, Cx_old.Kd, Cx_old.Tf);
fprintf('X 軸建議: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f (PM=%.1f deg)\n', ...
    Cx_tuned.Kp, Cx_tuned.Ki, Cx_tuned.Kd, Cx_tuned.Tf, infoX_tune.PhaseMargin);
fprintf('Z 軸原本: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', Cz_old.Kp, Cz_old.Ki, Cz_old.Kd, Cz_old.Tf);
fprintf('Z 軸建議: Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f (PM=%.1f deg)\n', ...
    Cz_tuned.Kp, Cz_tuned.Ki, Cz_tuned.Kd, Cz_tuned.Tf, infoZ_tune.PhaseMargin);

% 4. 繪製系統鑑別與重調對比圖
fig = figure('Name', 'Real-Flight SysID & PIDF Re-Tuning', 'Position', [80, 80, 1280, 680], 'Color', 'w');

subplot(2, 2, 1);
[yx_fit, ~] = compare(id_vx, Gv_x);
plot(t_u, vx_u, 'b-', 'LineWidth', 1.2); hold on;
plot(t_u, yx_fit.OutputData, 'r--', 'LineWidth', 1.8);
grid on; title(sprintf('X-axis SysID Validation (%s, Fit=%.1f%%)', modelDesc_x, fit_x));
xlabel('Time (s)'); ylabel('Vel X (cm/s)');
legend('Measured Vel X', 'Identified G_{vx}(s)', 'Location', 'best');

subplot(2, 2, 2);
[yz_fit, ~] = compare(id_vz, Gv_z);
plot(t_u, vz_u, 'b-', 'LineWidth', 1.2); hold on;
plot(t_u, yz_fit.OutputData, 'r--', 'LineWidth', 1.8);
grid on; title(sprintf('Z-axis SysID Validation (%s, Fit=%.1f%%)', modelDesc_z, fit_z));
xlabel('Time (s)'); ylabel('Vel Z (cm/s)');
legend('Measured Vel Z', 'Identified G_{vz}(s)', 'Location', 'best');

subplot(2, 2, 3);
Tx_old = feedback(Cx_old * P_real_x, 1);
Tx_new = feedback(Cx_tuned * P_real_x, 1);
step(Tx_old, 'k--', Tx_new, 'b-', 6); grid on;
title('X-axis Closed-Loop Step on Real Plant (Before vs Re-Tuned)');
legend('Current config.yaml', 'Re-Tuned PIDF', 'Location', 'southeast');

subplot(2, 2, 4);
Tz_old = feedback(Cz_old * P_real_z, 1);
Tz_new = feedback(Cz_tuned * P_real_z, 1);
step(Tz_old, 'k--', Tz_new, 'r-', 6); grid on;
title('Z-axis Closed-Loop Step on Real Plant (Before vs Re-Tuned)');
legend('Current config.yaml', 'Re-Tuned PIDF', 'Location', 'southeast');

outPng = fullfile(outPlotDir, '05_SysID_and_Retune.png');
exportgraphics(fig, outPng, 'Resolution', cfg.analysis.figure_dpi);
save(fullfile(matParentDir, 'sysid_models.mat'), 'Gv_x', 'Gv_z', 'P_real_x', 'P_real_z', ...
    'Cx_old', 'Cz_old', 'Cx_tuned', 'Cz_tuned', 'fit_x', 'fit_z');
fprintf('\n已儲存系統鑑別圖檔：%s\n', outPng);

% 5. 選擇性自動寫回或開啟 PID Tuner GUI
if autoUpdateConfig
    write_pid_to_config(Cx_tuned, Cz_tuned, 'track_pid', cfgPath);
else
    fprintf('\n[下一步] 若滿意上述建議參數，請在 MATLAB Command Window 執行：\n');
    fprintf('   write_pid_to_config(Cx_tuned, Cz_tuned)\n');
    fprintf('即可自動寫入 Final/config.yaml 讓 Python 主程式直接使用！\n');
end

if openPidTuner
    fprintf('正在開啟 MATLAB PID Tuner 視窗 (調完請 Export 為 Cx_tuned / Cz_tuned 後呼叫 write_pid_to_config)...\n');
    pidTuner(P_real_x, Cx_tuned);
    pidTuner(P_real_z, Cz_tuned);
end

%% --- Local Helper ---
function [bestG, bestFit, bestDesc] = fit_best_velocity_model(idData, fallbackNum, fallbackDen, axisLabel)
    opt = tfestOptions('InitializeMethod', 'all');
    candidates = {
        struct('np', 1, 'nz', 0, 'delay', NaN, 'desc', '1P0Z+Delay')
        struct('np', 2, 'nz', 0, 'delay', 0,   'desc', '2P0Z')
        struct('np', 2, 'nz', 0, 'delay', NaN, 'desc', '2P0Z+Delay')
    };
    bestG = [];
    bestFit = -inf;
    bestDesc = 'Fallback';

    for k = 1:numel(candidates)
        c = candidates{k};
        try
            g = tfest(idData, c.np, c.nz, c.delay, opt);
            if isstable(g) && dcgain(g) > 0.05 && dcgain(g) < 20
                fitVal = g.Report.Fit.FitPercent;
                if fitVal > bestFit
                    bestFit = fitVal;
                    bestG = tf(g);
                    bestDesc = c.desc;
                end
            end
        catch
        end
    end

    if isempty(bestG)
        warning('%s 軸現場激勵訊號不足以安定估測，改用 Lab 1 預設受控體結構。', axisLabel);
        g0 = tf(fallbackNum, fallbackDen);
        bestG = 1.4 * (g0 / dcgain(g0));
        [~, fitVec] = compare(idData, bestG);
        bestFit = fitVec(1);
        bestDesc = 'Lab1-Fallback';
    end
end
