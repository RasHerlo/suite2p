# Build a single-folder Windows app. Run from anywhere:  powershell -File apps\mc_v2\build_exe.ps1
# Requires: pip install numpy scipy numba torch tifffile matplotlib pyinstaller
# $env:BUILD_PYTHON picks the interpreter (default: python on PATH).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Resolve-Path (Join-Path $here "..\..")
Set-Location $here
$py = if ($env:BUILD_PYTHON) { $env:BUILD_PYTHON } else { "python" }

# suite2p itself is excluded; only its registration sources are bundled as files
# (see mc_v2_core._install_registration_only_suite2p). lab/ is collected from --paths.
& $py -m PyInstaller --noconfirm --clean --windowed --name Suite2pMcV2 `
  --paths "$root" `
  --add-data "$root\suite2p\default_ops.py;suite2p" `
  --add-data "$root\suite2p\io\binary.py;suite2p\io" `
  --add-data "$root\suite2p\registration\register.py;suite2p\registration" `
  --add-data "$root\suite2p\registration\rigid.py;suite2p\registration" `
  --add-data "$root\suite2p\registration\nonrigid.py;suite2p\registration" `
  --add-data "$root\suite2p\registration\utils.py;suite2p\registration" `
  --add-data "$root\suite2p\registration\bidiphase.py;suite2p\registration" `
  --hidden-import numba --hidden-import torch --hidden-import scipy.ndimage --hidden-import scipy.signal --hidden-import scipy.fft --hidden-import scipy.fftpack --hidden-import tifffile `
  --exclude-module suite2p --exclude-module cellpose --exclude-module rastermap `
  --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module sklearn `
  app.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Output: $here\dist\Suite2pMcV2\Suite2pMcV2.exe"
