[CmdletBinding()]
param(
    [ValidateSet("cu132", "cu130", "cpu")]
    [string]$TorchVariant = "cu132",
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if ($env:OS -ne "Windows_NT") {
    throw "This setup must run on Windows."
}

function Find-BasePython {
    $searchRoots = @(
        "$env:LOCALAPPDATA\Programs\Python\Python*\python.exe",
        "$env:ProgramFiles\Python*\python.exe"
    )

    $candidates = @()
    foreach ($pattern in $searchRoots) {
        $candidates += @(Get-ChildItem -Path $pattern -File -ErrorAction SilentlyContinue)
    }

    $pythonFromPath = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonFromPath) {
        $candidates += @(Get-Item $pythonFromPath.Source)
    }

    foreach ($candidate in ($candidates | Sort-Object FullName -Descending -Unique)) {
        & $candidate.FullName -c "import sys, sysconfig; platform = sysconfig.get_platform().lower(); ok = sys.platform == 'win32' and 'mingw' not in platform and 'msys' not in platform and sys.version_info >= (3, 10) and sys.maxsize > 2**32; raise SystemExit(0 if ok else 1)"
        if ($LASTEXITCODE -eq 0) {
            return $candidate.FullName
        }
    }

    throw "No supported 64-bit Python was found. Install 64-bit Python 3.10 or newer."
}

$basePython = Find-BasePython
$baseVersion = & $basePython -c "import sys; print('.'.join(map(str, sys.version_info[:3])))"
Write-Host "Base Python: $basePython ($baseVersion)"

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$venvConfig = Join-Path $venvDir "pyvenv.cfg"

if ($Recreate -and (Test-Path $venvDir)) {
    Write-Host "Removing .venv because -Recreate was requested ..."
    Remove-Item $venvDir -Recurse -Force
}

if (Test-Path $venvDir) {
    $needsRecreate = -not (Test-Path $venvPython)
    if (-not $needsRecreate -and (Test-Path $venvConfig)) {
        $configText = Get-Content -LiteralPath $venvConfig -Raw -Encoding UTF8
        $needsRecreate = -not $configText.Contains($venvDir)
    }

    if (-not $needsRecreate) {
        try {
            & $venvPython -c "import sys; raise SystemExit(0 if sys.platform == 'win32' else 1)"
            $needsRecreate = $LASTEXITCODE -ne 0
        } catch {
            $needsRecreate = $true
        }
    }

    if ($needsRecreate) {
        Write-Host "Removing a moved, non-Windows, or incomplete virtual environment ..."
        Remove-Item $venvDir -Recurse -Force
    }
}

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating the Windows virtual environment ..."
    & $basePython -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv." }
}

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }

$torchVersion = "2.12.1"
$torchvisionVersion = "0.27.1"
$expectedCuda = if ($TorchVariant -eq "cpu") { "None" } elseif ($TorchVariant -eq "cu132") { "13.2" } else { "13.0" }

& $venvPython -c "import importlib.util; ok=importlib.util.find_spec('torch') is not None and importlib.util.find_spec('torchvision') is not None; raise SystemExit(0 if ok else 1)"
if ($LASTEXITCODE -eq 0) {
    & $venvPython -c "import sys; import torch, torchvision; expected_cuda='$expectedCuda'; actual_cuda=str(torch.version.cuda); ok=torch.__version__.startswith('$torchVersion') and torchvision.__version__.startswith('$torchvisionVersion') and actual_cuda==expected_cuda; raise SystemExit(0 if ok else 1)"
    $needsTorchInstall = $LASTEXITCODE -ne 0
} else {
    $needsTorchInstall = $true
}

if ($needsTorchInstall) {
    $pythonTag = & $venvPython -c "import sys; print('cp{}{}'.format(*sys.version_info[:2]))"
    $cacheDir = Join-Path $PSScriptRoot ".wheel-cache"
    New-Item -Path $cacheDir -ItemType Directory -Force | Out-Null

    $torchWheelName = "torch-$torchVersion+$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchvisionWheelName = "torchvision-$torchvisionVersion+$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchWheel = Join-Path $cacheDir $torchWheelName
    $torchvisionWheel = Join-Path $cacheDir $torchvisionWheelName
    $downloadScript = Join-Path $PSScriptRoot "download_wheel.py"
    if (-not (Test-Path -LiteralPath $downloadScript -PathType Leaf)) {
        throw "Missing project download helper: $downloadScript"
    }
    $torchMirrorUrl = "https://mirrors.aliyun.com/pytorch-wheels/$TorchVariant/torch-$torchVersion%2B$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchOfficialUrl = "https://download.pytorch.org/whl/$TorchVariant/torch-$torchVersion%2B$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchvisionMirrorUrl = "https://mirrors.aliyun.com/pytorch-wheels/$TorchVariant/torchvision-$torchvisionVersion%2B$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchvisionOfficialUrl = "https://download.pytorch.org/whl/$TorchVariant/torchvision-$torchvisionVersion%2B$TorchVariant-$pythonTag-$pythonTag-win_amd64.whl"
    $torchHash = if ($TorchVariant -eq "cu132" -and $pythonTag -eq "cp313") { "c9fd658dc3a1ad1f1204abfcac7a9be43489332f824b5ce3f5d0b73ba98c882e" } else { $null }
    $torchvisionHash = if ($TorchVariant -eq "cu132" -and $pythonTag -eq "cp313") { "edd4b85bb56ab2aab8b41d35fa9d7aeba7da418cf34618a5503538f25447d7f9" } else { $null }

    Write-Host "Installing PyTorch $torchVersion ($TorchVariant) ..."
    foreach ($download in @(
        @{ MirrorUrl = $torchMirrorUrl; OfficialUrl = $torchOfficialUrl; Path = $torchWheel; Hash = $torchHash },
        @{ MirrorUrl = $torchvisionMirrorUrl; OfficialUrl = $torchvisionOfficialUrl; Path = $torchvisionWheel; Hash = $torchvisionHash }
    )) {
        Write-Host "Downloading/resuming $($download.Path) ..."
        $downloadArgs = @("--url", $download.MirrorUrl, "--url", $download.OfficialUrl, "--output", $download.Path, "--workers", "64")
        if ($download.Hash) { $downloadArgs += @("--sha256", $download.Hash) }
        & $basePython $downloadScript @downloadArgs
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $($download.Path)." }
    }

    & $venvPython -m pip install --upgrade $torchWheel $torchvisionWheel
    if ($LASTEXITCODE -ne 0) { throw "Failed to install the official PyTorch $TorchVariant wheels." }
} else {
    Write-Host "Required PyTorch build is already installed."
}

& $venvPython -m pip install --upgrade -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Failed to install requirements.txt." }

& $venvPython -c "import torch, torchvision; print('Environment: OK'); print('PyTorch: {}'.format(torch.__version__)); print('torchvision: {}'.format(torchvision.__version__)); print('CUDA runtime: {}'.format(torch.version.cuda)); print('CUDA available: {}'.format(torch.cuda.is_available())); print('Device: {}'.format(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')); x=torch.rand((512,512), device='cuda' if torch.cuda.is_available() else 'cpu'); print('Tensor test: {}'.format(x.device))"
if ($LASTEXITCODE -ne 0) { throw "Environment verification failed." }

if ($TorchVariant -ne "cpu") {
    & $venvPython -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA build was installed, but CUDA is unavailable. Check the NVIDIA driver."
    }
}

Write-Host "Environment setup completed."
