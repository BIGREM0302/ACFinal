%% run_from_matlab.m
% 從 MATLAB 一鍵執行 Python 即時飛控系統，並在降落後自動執行 analyze_flight.m 產出報告圖表！

clear; clc;
thisDir = fileparts(mfilename('fullpath'));
finalDir = fileparts(thisDir);
mainPy = fullfile(finalDir, 'python', 'main.py');

% 優先使用已安裝 OpenCV/SciPy/PyYAML 的 bci_env Python
pyExe = 'C:\Users\maxch\miniconda3\envs\bci_env\python.exe';
if ~isfile(pyExe)
    pyExe = 'python';
end

cmd = sprintf('"%s" "%s"', pyExe, mainPy);
fprintf('啟動飛控系統：%s\n', cmd);
status = system(cmd);

if status == 0
    fprintf('\nPython 飛控程式正常結束，自動啟動 MATLAB 飛行後數據分析...\n');
    run(fullfile(thisDir, 'analyze_flight.m'));
else
    warning('Python 程式返回非零狀態碼 (%d)，請檢查輸出訊息。', status);
end
