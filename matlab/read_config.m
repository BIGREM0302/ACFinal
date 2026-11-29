function cfg = read_config(configPath)
% READ_CONFIG Pure-MATLAB parser for Final/config.yaml (no external toolboxes required).
%   cfg = read_config() reads ../config.yaml relative to Final/matlab/
%   cfg = read_config(path) reads a specific YAML file.

if nargin < 1 || isempty(configPath)
    thisDir = fileparts(mfilename('fullpath'));
    configPath = fullfile(fileparts(thisDir), 'config.yaml');
end

if ~isfile(configPath)
    error('找不到設定檔：%s', configPath);
end

lines = readlines(configPath, 'Encoding', 'UTF-8');
cfg = struct();
stackNames = {};
stackIndents = [];

for i = 1:numel(lines)
    raw = char(lines(i));
    % Strip inline comments outside quotes
    clean = strip_yaml_comment(raw);
    if isempty(strtrim(clean))
        continue;
    end

    indent = length(clean) - length(strtrim(clean));
    if startsWith(clean, ' ')
        % count leading spaces accurately
        idxFirst = find(~isspace(clean), 1, 'first');
        indent = idxFirst - 1;
    else
        indent = 0;
    end
    content = strtrim(clean);

    % Pop stack until parent has strictly smaller indent
    while ~isempty(stackIndents) && stackIndents(end) >= indent
        stackNames(end) = [];
        stackIndents(end) = [];
    end

    colonIdx = strfind(content, ':');
    if isempty(colonIdx)
        continue;
    end
    cPos = colonIdx(1);
    key = matlab.lang.makeValidName(strtrim(content(1:cPos-1)));
    valStr = strtrim(content(cPos+1:end));

    if isempty(valStr)
        % Nested struct header
        cfg = set_nested(cfg, [stackNames, {key}], struct());
        stackNames{end+1} = key; %#ok<AGROW>
        stackIndents(end+1) = indent; %#ok<AGROW>
    else
        val = parse_yaml_value(valStr);
        cfg = set_nested(cfg, [stackNames, {key}], val);
    end
end
end

function out = strip_yaml_comment(s)
inSingle = false;
inDouble = false;
out = s;
for k = 1:length(s)
    ch = s(k);
    if ch == '''' && ~inDouble
        inSingle = ~inSingle;
    elseif ch == '"' && ~inSingle
        inDouble = ~inDouble;
    elseif ch == '#' && ~inSingle && ~inDouble
        out = s(1:k-1);
        return;
    end
end
end

function val = parse_yaml_value(s)
s = strtrim(s);
if strcmpi(s, 'true')
    val = true;
    return;
elseif strcmpi(s, 'false')
    val = false;
    return;
elseif (startsWith(s, '"') && endsWith(s, '"')) || (startsWith(s, '''') && endsWith(s, ''''))
    val = s(2:end-1);
    return;
elseif startsWith(s, '[') && endsWith(s, ']')
    inner = strtrim(s(2:end-1));
    if isempty(inner)
        val = [];
        return;
    end
    parts = strsplit(inner, ',');
    nums = nan(1, numel(parts));
    allNum = true;
    for k = 1:numel(parts)
        n = str2double(strtrim(parts{k}));
        if isnan(n)
            allNum = false;
            break;
        end
        nums(k) = n;
    end
    if allNum
        val = nums;
    else
        val = cellfun(@(x) strtrim(x), parts, 'UniformOutput', false);
    end
    return;
elseif startsWith(s, '{') && endsWith(s, '}')
    inner = strtrim(s(2:end-1));
    val = struct();
    if isempty(inner)
        return;
    end
    pairs = strsplit(inner, ',');
    for k = 1:numel(pairs)
        kv = strsplit(pairs{k}, ':');
        if numel(kv) >= 2
            fk = matlab.lang.makeValidName(strtrim(kv{1}));
            fv = parse_yaml_value(strjoin(kv(2:end), ':'));
            val.(fk) = fv;
        end
    end
    return;
end

num = str2double(s);
if ~isnan(num) && ~isempty(regexp(s, '^[\+\-]?\d+(\.\d+)?([eE][\+\-]?\d+)?$', 'once'))
    val = num;
else
    val = s;
end
end

function S = set_nested(S, pathCells, val)
if numel(pathCells) == 1
    S.(pathCells{1}) = val;
    return;
end
head = pathCells{1};
if ~isfield(S, head) || ~isstruct(S.(head))
    S.(head) = struct();
end
S.(head) = set_nested(S.(head), pathCells(2:end), val);
end
