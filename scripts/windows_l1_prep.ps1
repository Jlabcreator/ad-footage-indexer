# Windows 10/11 Offline L1 Prep Script for ad-footage-indexer v0.2.0
# - 100% offline: NO Google credentials, NO proxy/airport needed on Windows.
# - Never silently installs Python or FFmpeg; verifies prerequisites first.
# - Auto-uses NVIDIA NVENC (with session cap) + HDR->SDR + L1.5 pHash pre-dedup.

param(
    [string]$SourceDir = "",
    [string]$HandoffDir = "D:\adindex_handoff",
    [string]$Encoder = "auto",
    [switch]$NoPreDedup
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== ad-footage-indexer v0.2.0 · Windows 离线 L1 预处理 ===" -ForegroundColor Cyan

# 1. Verify Python >= 3.10
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) {
    Write-Host "[缺少 Python] 请先手动安装 Python 3.12 后重跑本脚本：" -ForegroundColor Red
    Write-Host "  winget install Python.Python.3.12" -ForegroundColor Yellow
    exit 1
}
$pyVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}'); sys.exit(0 if sys.version_info >= (3,10) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "[Python 版本过低: $pyVer] 需要 Python >= 3.10，请安装：" -ForegroundColor Red
    Write-Host "  winget install Python.Python.3.12" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] Python $pyVer ($($pyCmd.Source))" -ForegroundColor Green

# 2. Verify FFmpeg & FFprobe
$ffCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
$fpCmd = Get-Command ffprobe -ErrorAction SilentlyContinue
if (-not $ffCmd -or -not $fpCmd) {
    Write-Host "[缺少 FFmpeg] 请先手动安装 FFmpeg 并重开终端后重跑本脚本：" -ForegroundColor Red
    Write-Host "  winget install Gyan.FFmpeg" -ForegroundColor Yellow
    exit 1
}
Write-Host "[OK] FFmpeg ($($ffCmd.Source))" -ForegroundColor Green

# 3. Prompt for 600GB footage directory if omitted
if (-not $SourceDir) {
    $SourceDir = Read-Host "请输入 600GB 原素材根目录完整路径 (例如 D:\3C素材)"
}
$SourceDir = $SourceDir.Trim('"').Trim()
if (-not (Test-Path -LiteralPath $SourceDir -PathType Container)) {
    Write-Host "[错误] 素材目录不存在: $SourceDir" -ForegroundColor Red
    exit 1
}

if ($HandoffDir -match "[^\x00-\x7F]") {
    Write-Host "[提示] HandoffDir 包含中文路径 ($HandoffDir)，Windows OpenCV 可能兼容性不佳，建议改为纯英文路径如 D:\adindex_handoff。" -ForegroundColor Yellow
}

# 4. Create lightweight L1-only venv (skips heavy Google Cloud SDK on Windows!)
$VenvDir = Join-Path $RepoRoot ".venv_l1"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvAdindex = Join-Path $VenvDir "Scripts\adindex.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "正在创建 Windows 轻量离线 L1 虚拟环境 (.venv_l1)..." -ForegroundColor Cyan
    & python -m venv $VenvDir
}

if (-not (Test-Path $VenvAdindex)) {
    Write-Host "正在安装 L1 离线核心依赖（无需安装 Google Cloud SDK）..." -ForegroundColor Cyan
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install "pydantic>=2.9.0" "pydantic-settings>=2.5.0" "PyYAML>=6.0.2" "python-dotenv>=1.0.1" "opencv-python-headless>=4.10.0" "Pillow>=10.4.0" "numpy>=1.26.0" "typer>=0.12.5" "rich>=13.9.0"
    & $VenvPy -m pip install --no-deps -e $RepoRoot
}

# 5. Run offline L1 prep (resumable if interrupted!)
$prepArgs = @("prep", $SourceDir, "--work-dir", $HandoffDir, "--encoder", $Encoder)
if (Test-Path (Join-Path $RepoRoot "config.yaml")) {
    $prepArgs += @("--config", (Join-Path $RepoRoot "config.yaml"))
}
if ($NoPreDedup) {
    $prepArgs += "--no-pre-dedup"
}

Write-Host "`n开始离线 L1 扫盘 + GPU/CPU 压代理 + pHash 预去重（支持随时 Ctrl+C 断点续跑）..." -ForegroundColor Cyan
& $VenvAdindex @prepArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "`n=== L1 离线预处理完成！下一步将 ~5GB 交接包传给 Mac ===" -ForegroundColor Green
Write-Host "在当前窗口运行下面一行，即可让 Mac 局域网高速拉取（防 SMB 断连）：" -ForegroundColor Yellow
Write-Host "  `"$VenvPy`" scripts\windows_serve_handoff.py `"$HandoffDir`" --port 8765" -ForegroundColor Cyan
