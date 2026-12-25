%% report_check.m - 用 MATLAB 官方工具獨立驗證報告的模型與控制器設計
% System Identification Toolbox：用實飛資料估測 G(s)（tfest），和 Python 鑑別的參數比較。
% Control System Toolbox：margin、rlocus、stepinfo 重算相位裕度、臨界增益與步階規格。
%
% 先執行：python report_mode/identify.py（產生 report_mode/output/data/sysid_*.txt）
% 再執行：matlab -batch "run('matlab/report_check.m')"
% 輸出：report_mode/output/matlab.json、matlab_rlocus.png

clear; clc;
root = fileparts(fileparts(mfilename('fullpath')));
out  = fullfile(root, 'report_mode', 'output');
Ts   = 1/60;                                  % 匯出資料的取樣時間 (s)
dz   = struct('x', 4.6, 'z', 10.5);           % 死區 (RC)，由 identify.py 鑑別
used = struct('x', [1.86 2.90 0.91 0.140], 'z', [0.945 5.20 0.98 0.040]);   % 程式使用的 K、wn、zeta、延遲
gain = struct('x', [0.90 0.15 0.50], 'z', [2.20 0.40 0.50]);                % A7「根軌跡 PID」的 Kp、Ki、Kd
res  = struct();

for ax = 'xz'
    zf = load_flights(fullfile(out, 'data', ['sysid_' ax '_fit.txt']),  dz.(ax), Ts);
    zt = load_flights(fullfile(out, 'data', ['sysid_' ax '_test.txt']), dz.(ax), Ts);
    opt = tfestOptions('InitialCondition', 'estimate', 'EnforceStability', true);
    G1 = tfest(zf, 1, 0, NaN, opt);           % 一階＋延遲
    G2 = tfest(zf, 2, 0, NaN, opt);           % 二階＋延遲
    [~, f1] = compare(zt, G1);  [~, f2] = compare(zt, G2);
    [wn, zeta] = damp(G2);
    res.(ax).tfest_order1 = struct('K', dcgain(G1), 'delay', G1.IODelay, 'tau', 1/abs(pole(G1)), 'fit_test', mean_fit(f1));
    res.(ax).tfest_order2 = struct('K', dcgain(G2), 'wn', wn(1), 'zeta', zeta(1), 'delay', G2.IODelay, 'fit_test', mean_fit(f2));

    % 控制器設計：程式使用的模型，加上 30 Hz 取樣造成的半個週期延遲
    q = used.(ax);  s = tf('s');  T = q(4) + 1/60;
    P = q(1) * q(2)^2 / (s * (s^2 + 2*q(3)*q(2)*s + q(2)^2));
    Pd = P * exp(-T*s);
    [gm, ~] = margin(Pd);                     % 純 P 的臨界增益
    k = gain.(ax);  C = pid(k(1), k(2), k(3));
    [Gm, Pm, ~, Wcp] = margin(C * Pd);
    cl = feedback(pade(C * Pd, 4), 1);
    info = stepinfo(cl, 'SettlingTimeThreshold', 0.05);
    res.(ax).design = struct('Ku', gm, 'Ku_no_delay', 2*q(3)*q(2)/q(1), 'PM', Pm, 'GM_dB', 20*log10(Gm), 'wc', Wcp, ...
        'tr', info.RiseTime, 'ts', info.SettlingTime, 'Mp', info.Overshoot);
end

f = figure('Visible', 'off', 'Position', [0 0 1100 480]);
for i = 1:2
    ax = 'xz';  ax = ax(i);  q = used.(ax);  s = tf('s');
    subplot(1, 2, i);
    P = q(1) * q(2)^2 / (s * (s^2 + 2*q(3)*q(2)*s + q(2)^2));
    rlocus(pade(P * exp(-(q(4) + 1/60)*s), 2));
    xlim([-8 3]);  ylim([-8 8]);  title(sprintf('%s: K_u = %.2f', upper(ax), res.(ax).design.Ku));
end
exportgraphics(f, fullfile(out, 'matlab_rlocus.png'), 'Resolution', 150);

fid = fopen(fullfile(out, 'matlab.json'), 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(res, 'PrettyPrint', true));
fclose(fid);
disp(jsonencode(res, 'PrettyPrint', true));


function z = load_flights(file, dead, Ts)
% 每一趟是一組獨立的實驗；輸入先扣掉死區，並去掉每趟固定的漂移
T = readmatrix(file, 'FileType', 'text', 'NumHeaderLines', 1);
z = [];
for n = unique(T(:, 2))'
    q = T(T(:, 2) == n, :);
    if size(q, 1) < 200, continue; end
    u = sign(q(:, 3)) .* max(0, abs(q(:, 3)) - dead);
    d = detrend(iddata(q(:, 4), u, Ts), 0);
    if isempty(z), z = d; else, z = merge(z, d); end
end
end

function m = mean_fit(f)
if iscell(f), f = cellfun(@(v) v(1), f); end
m = mean(f(isfinite(f)));
end
