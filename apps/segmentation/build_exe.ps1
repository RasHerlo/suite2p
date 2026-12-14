# Build a single-folder Windows app. Run from anywhere:  powershell -File apps\segmentation\build_exe.ps1
# Requires (CPU torch keeps the app near 1 GB):
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
#   pip install "numpy<2" scipy numba scikit-learn natsort tifffile matplotlib importlib-metadata `
#               "cellpose==3.0.11" "opencv-python-headless<4.12" pyinstaller
# The cyto3 weights are bundled from $env:CELLPOSE_LOCAL_MODELS_PATH or ~\.cellpose\models.
# $env:BUILD_PYTHON picks the interpreter (default: python on PATH).
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Resolve-Path (Join-Path $here "..\..")
Set-Location $here
$py = if ($env:BUILD_PYTHON) { $env:BUILD_PYTHON } else { "python" }

$models = if ($env:CELLPOSE_LOCAL_MODELS_PATH) { $env:CELLPOSE_LOCAL_MODELS_PATH } else { Join-Path $HOME ".cellpose\models" }
foreach ($f in "cyto3", "size_cyto3.npy") {
  if (-not (Test-Path (Join-Path $models $f))) {
    throw "Missing $f in $models. Download it with: $py -c `"from cellpose import models; models.Cellpose(model_type='cyto3')`""
  }
}

& $py -m PyInstaller --noconfirm --clean --windowed --name Suite2pSegmentation `
  --paths "$root" `
  --add-data "$root\suite2p\classifiers\classifier.npy;suite2p\classifiers" `
  --add-data "$models\cyto3;cellpose_models" `
  --add-data "$models\size_cyto3.npy;cellpose_models" `
  --hidden-import numba --hidden-import torch --hidden-import cellpose.models --hidden-import cv2 `
  --hidden-import sklearn.decomposition --hidden-import scipy.ndimage --hidden-import scipy.signal `
  --exclude-module suite2p.gui --exclude-module rastermap --exclude-module PyQt5 --exclude-module PyQt6 `
  --exclude-module PySide2 --exclude-module PySide6 --exclude-module qtpy --exclude-module pyqtgraph `
  --exclude-module IPython --exclude-module notebook --exclude-module jupyter_client `
  app.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Write-Host "Output: $here\dist\Suite2pSegmentation\Suite2pSegmentation.exe"
