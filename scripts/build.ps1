<#
  Build lfm3_cuda.dll targeting NVIDIA Blackwell (sm_120a) with CUDA 13.5 (tested).
  Run from a Visual Studio x64 Native Tools Developer Prompt (so cl.exe and the Windows SDK are on PATH).
#>
$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $RepoRoot 'build'
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Nvcc = $null
$cmd = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if ($cmd) { $Nvcc = $cmd.Source }
elseif ($env:CUDA_BIN_DIR -and (Test-Path (Join-Path $env:CUDA_BIN_DIR 'nvcc.exe'))) {
    $Nvcc = Join-Path $env:CUDA_BIN_DIR 'nvcc.exe'
}
elseif ($env:CUDA_PATH -and (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
    $Nvcc = Join-Path $env:CUDA_PATH 'bin\nvcc.exe'
}
if (-not $Nvcc) {
    throw 'nvcc.exe not found. Add CUDA bin to PATH or set CUDA_BIN_DIR / CUDA_PATH.'
}

$OutDll = Join-Path $BuildDir 'lfm3_cuda.dll'
$SrcApi = Join-Path $RepoRoot 'src\lfm3_api.cu'
$SrcInc = Join-Path $RepoRoot 'src'

& $Nvcc -std=c++17 -O3 --use_fast_math -gencode 'arch=compute_120a,code=sm_120a' --shared "-I$SrcInc" $SrcApi -o $OutDll
if ($LASTEXITCODE -ne 0) {
    throw "nvcc failed with exit code $LASTEXITCODE"
}
Write-Host "Built $OutDll"
