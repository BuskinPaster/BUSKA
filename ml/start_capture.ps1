# Start the launcher with training capture on: while you play, bursts of
# consecutive frames (colour + depth + motion vectors) are written to
# ml\captured\frame_NNNNNN. Then build the training set and train:
#   python ml\build_dataset.py --in ml\captured --out ml\data_real
#   python ml\train.py --real-data ml\data_real
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:LARP_TRAINCAP_DIR = Join-Path $PSScriptRoot 'captured'
$env:LARP_TRAINCAP_EVERY = '900'   # presents between bursts (~45 s at 20 fps)
$env:LARP_TRAINCAP_BURST = '10'    # consecutive frames per burst
$env:LARP_TRAINCAP_MAX = '0'       # 0 = unlimited
$launcher = Join-Path $root 'dist\vodka-win64\vodka-launcher.exe'
if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Launcher not found at $launcher - build the release first (scripts\build-release.ps1)."
}
Write-Host "Capture dir: $env:LARP_TRAINCAP_DIR (burst of $env:LARP_TRAINCAP_BURST every $env:LARP_TRAINCAP_EVERY presents)"
Start-Process -FilePath $launcher
