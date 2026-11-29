function write_pid_to_config(Cx, Cz, targetSection, configPath)
% WRITE_PID_TO_CONFIG 將 MATLAB pid / pidstd 物件參數直接寫回 Final/config.yaml，保留註解與格式。
%   用法：
%     write_pid_to_config(Cx_tuned, Cz_tuned)
%     write_pid_to_config(Cx_tuned, Cz_tuned, 'laser_pid')

if nargin < 3 || isempty(targetSection)
    targetSection = 'track_pid';
end
if nargin < 4 || isempty(configPath)
    thisDir = fileparts(mfilename('fullpath'));
    configPath = fullfile(fileparts(thisDir), 'config.yaml');
end

if ~isfile(configPath)
    error('找不到設定檔：%s', configPath);
end

px = extract_pid_fields(Cx);
pz = extract_pid_fields(Cz);

lines = readlines(configPath, 'Encoding', 'UTF-8');
inController = false;
inTarget = false;
curAxis = '';
updated = struct('x_kp', false, 'x_ki', false, 'x_kd', false, 'x_tf', false, ...
                 'z_kp', false, 'z_ki', false, 'z_kd', false, 'z_tf', false);

for i = 1:numel(lines)
    raw = char(lines(i));
    trimmed = strtrim(raw);
    if isempty(trimmed) || startsWith(trimmed, '#')
        continue;
    end

    % 判斷縮排層級
    firstNonSpace = find(~isspace(raw), 1, 'first');
    indent = firstNonSpace - 1;

    if indent == 0
        inController = startsWith(trimmed, 'controller:');
        inTarget = false;
        curAxis = '';
        continue;
    end
    if ~inController
        continue;
    end

    if indent == 2
        inTarget = startsWith(trimmed, [targetSection ':']);
        curAxis = '';
        continue;
    end
    if ~inTarget
        continue;
    end

    if indent == 4
        if startsWith(trimmed, 'x:')
            curAxis = 'x';
        elseif startsWith(trimmed, 'z:')
            curAxis = 'z';
        else
            curAxis = '';
        end
        continue;
    end

    if indent >= 6 && (strcmp(curAxis, 'x') || strcmp(curAxis, 'z'))
        vals = px;
        if strcmp(curAxis, 'z'); vals = pz; end
        for fn = {'kp', 'ki', 'kd', 'tf'}
            key = fn{1};
            if startsWith(trimmed, [key ':'])
                lead = raw(1:indent);
                comment = '';
                hashIdx = strfind(raw, '#');
                if ~isempty(hashIdx)
                    comment = ['  ' strtrim(raw(hashIdx(1):end))];
                end
                lines(i) = string(sprintf('%s%s: %.4f%s', lead, key, vals.(key), comment));
                updated.([curAxis '_' key]) = true;
                break;
            end
        end
    end
end

allDone = all(struct2array(updated));
if ~allDone
    error('寫入 %s.%s 時部分欄位未匹配成功，請檢查 config.yaml 縮排。', 'controller', targetSection);
end

writelines(lines, configPath, 'Encoding', 'UTF-8');
fprintf('✅ 已將 MATLAB 調校結果更新至 %s (%s)：\n', configPath, targetSection);
fprintf('   X -> Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', px.kp, px.ki, px.kd, px.tf);
fprintf('   Z -> Kp=%.4f, Ki=%.4f, Kd=%.4f, Tf=%.4f\n', pz.kp, pz.ki, pz.kd, pz.tf);
end

function s = extract_pid_fields(C)
if isa(C, 'pid') || isa(C, 'pidstd')
    C = pid(C);
    s.kp = round(double(C.Kp), 4);
    s.ki = round(double(C.Ki), 4);
    s.kd = round(double(C.Kd), 4);
    s.tf = max(0.01, round(double(C.Tf), 4));
elseif isstruct(C)
    s.kp = double(C.kp);
    s.ki = double(C.ki);
    s.kd = double(C.kd);
    s.tf = double(C.tf);
else
    error('不支援的控制器型別：%s (請傳入 MATLAB pid 物件)', class(C));
end
end
