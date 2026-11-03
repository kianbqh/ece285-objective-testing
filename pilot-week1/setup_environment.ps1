$ErrorActionPreference = 'Stop'
$pilotRoot = $PSScriptRoot
Set-Location -LiteralPath $pilotRoot
foreach($part in @('cache/pip','cache/huggingface','cache/torch','tmp','data','results','logs','notes')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $pilotRoot $part) | Out-Null
}
$env:PIP_CACHE_DIR = Join-Path $pilotRoot 'cache/pip'
$env:HF_HOME = Join-Path $pilotRoot 'cache/huggingface'
$env:TORCH_HOME = Join-Path $pilotRoot 'cache/torch'
$env:TEMP = Join-Path $pilotRoot 'tmp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:HF_HUB_DISABLE_XET = '1'
$env:PYTHONUTF8 = '1'
if (-not (Test-Path -LiteralPath (Join-Path $pilotRoot '.venv/Scripts/python.exe'))) {
    & 'G:\Python3.10\python.exe' -m venv --system-site-packages (Join-Path $pilotRoot '.venv')
    if($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}
$pilotPython = Join-Path $pilotRoot '.venv/Scripts/python.exe'
& $pilotPython -m pip install --disable-pip-version-check 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' --index-url 'https://download.pytorch.org/whl/cu124'
if($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch install failed' }
& $pilotPython -m pip install --disable-pip-version-check 'transformers==4.51.3' 'huggingface-hub==0.30.2' 'psutil==7.0.0' --index-url 'https://pypi.org/simple'
if($LASTEXITCODE -ne 0) { throw 'experiment dependencies install failed' }
& $pilotPython -m pip install --disable-pip-version-check 'pyarrow==19.0.1' --index-url 'https://pypi.org/simple'
if($LASTEXITCODE -ne 0) { throw 'dataset reader install failed' }
& $pilotPython .\environment_witness.py
if($LASTEXITCODE -ne 0) { throw 'CUDA witness failed' }

