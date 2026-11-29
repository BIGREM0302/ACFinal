%% sync_pid_from_lab3.m
% 橋接 Lab3/Lab3_workspace.mat 與 Final/config.yaml
% 檢視 Lab 1 鑑別模型 (Gx_hat, Gy_hat, Gz_hat) 與 Lab 3 PIDF 參數 (Cx, Cy, Cz)，
% 並對照 config.yaml 實體飛控之物理單位 (RC / cm) 參數。

clear; clc;
thisDir = fileparts(mfilename('fullpath'));
finalDir = fileparts(thisDir);
rootDir = fileparts(finalDir);

cfg = read_config(fullfile(finalDir, 'config.yaml'));
lab3Mat = fullfile(rootDir, 'Lab3', 'Lab3_workspace.mat');

if ~isfile(lab3Mat)
    error('找不到 Lab3_workspace.mat：%s', lab3Mat);
end

L3 = load(lab3Mat);
fprintf('=== Lab 1 Identified Plants & Lab 3 Tuned PIDF (無因次模擬空間) ===\n');
fprintf('X 軸 (Lab 3 Cx): Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.5f (N = %.2f)\n', ...
    L3.Cx.Kp, L3.Cx.Ki, L3.Cx.Kd, L3.Cx.Tf, 1/L3.Cx.Tf);
fprintf('Y 軸 (Lab 3 Cy): Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.5f (N = %.2f)\n', ...
    L3.Cy.Kp, L3.Cy.Ki, L3.Cy.Kd, L3.Cy.Tf, 1/L3.Cy.Tf);
fprintf('Z 軸 (Lab 3 Cz): Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.5f (N = %.2f)\n', ...
    L3.Cz.Kp, L3.Cz.Ki, L3.Cz.Kd, L3.Cz.Tf, 1/L3.Cz.Tf);

fprintf('\n=== Final/config.yaml 實體飛控 PIDF 參數 (物理空間 RC / cm) ===\n');
px = cfg.controller.track_pid.x;
pz = cfg.controller.track_pid.z;
fprintf('Track X (Roll):     Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.4f\n', px.kp, px.ki, px.kd, px.tf);
fprintf('Track Z (Throttle): Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.4f\n', pz.kp, pz.ki, pz.kd, pz.tf);

lx = cfg.controller.laser_pid.x;
lz = cfg.controller.laser_pid.z;
fprintf('Laser X (Roll):     Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.4f\n', lx.kp, lx.ki, lx.kd, lx.tf);
fprintf('Laser Z (Throttle): Kp = %.4f, Ki = %.4f, Kd = %.4f, Tf = %.4f\n', lz.kp, lz.ki, lz.kd, lz.tf);

% 儲存整合後的參考植物模型與控制器供後續報告分析直接引用
Gx_hat = L3.Gx_hat;
Gy_hat = L3.Gy_hat;
Gz_hat = L3.Gz_hat;
Cx_lab3 = L3.Cx;
Cy_lab3 = L3.Cy;
Cz_lab3 = L3.Cz;
Cx_phys = pid(px.kp, px.ki, px.kd, px.tf);
Cz_phys = pid(pz.kp, pz.ki, pz.kd, pz.tf);

outFile = fullfile(finalDir, 'logs', 'lab1_lab3_bridge.mat');
if ~exist(fullfile(finalDir, 'logs'), 'dir'); mkdir(fullfile(finalDir, 'logs')); end
save(outFile, 'Gx_hat', 'Gy_hat', 'Gz_hat', 'Cx_lab3', 'Cy_lab3', 'Cz_lab3', 'Cx_phys', 'Cz_phys');
fprintf('\n已輸出橋接資料至：%s\n', outFile);
