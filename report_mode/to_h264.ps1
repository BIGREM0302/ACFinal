# H.264（MP4）轉檔：用 Windows 內建的轉檔程式，可以只取一段。PowerPoint 播得動，檔案也小。
# 用法：powershell -ExecutionPolicy Bypass -File report_mode\to_h264.ps1 -In 完整路徑\hud.mp4 -Out 完整路徑\clip.mp4 -Kbps 2600 -Start 1.5 -Stop 22
param([string]$In, [string]$Out, [int]$Kbps = 2500, [int]$Width = 0, [int]$Height = 0, [double]$Fps = 30, [double]$Start = 0, [double]$Stop = 0)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Storage.StorageFolder, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Transcoding.MediaTranscoder, Windows.Media, ContentType = WindowsRuntime]
$null = [Windows.Media.Transcoding.PrepareTranscodeResult, Windows.Media, ContentType = WindowsRuntime]
$null = [Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media, ContentType = WindowsRuntime]
$ext = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
$opTask = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' } | Select-Object -First 1
$prTask = $ext | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' } | Select-Object -First 1
function Wait-Op($op, $type) { $t = $opTask.MakeGenericMethod($type).Invoke($null, @($op)); $null = $t.Wait(-1); $t.Result }
$src = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($In)) ([Windows.Storage.StorageFile])
$dir = Wait-Op ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync([IO.Path]::GetDirectoryName($Out))) ([Windows.Storage.StorageFolder])
$dst = Wait-Op ($dir.CreateFileAsync([IO.Path]::GetFileName($Out), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$p = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD720p)
$p.Audio = $null
$p.Video.Bitrate = [uint32]($Kbps * 1000)
if ($Width) { $p.Video.Width = [uint32]$Width; $p.Video.Height = [uint32]$Height }
$p.Video.FrameRate.Numerator = [uint32]($Fps * 100); $p.Video.FrameRate.Denominator = [uint32]100
$t = New-Object Windows.Media.Transcoding.MediaTranscoder
if ($Stop -gt 0) { $t.TrimStartTime = [TimeSpan]::FromSeconds($Start); $t.TrimStopTime = [TimeSpan]::FromSeconds($Stop) }
$r = Wait-Op ($t.PrepareFileTranscodeAsync($src, $dst, $p)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $r.CanTranscode) { throw "cannot transcode: $($r.FailureReason)" }
$k = $prTask.MakeGenericMethod([double]).Invoke($null, @($r.TranscodeAsync())); $null = $k.Wait(-1)
"{0}  {1:N1} MB" -f [IO.Path]::GetFileName($Out), ((Get-Item $Out).Length / 1MB)
