$ErrorActionPreference = "Stop"
Write-Host "=== Starting PyTorch GPU Setup ==="

$torchWhl = "torch-2.6.0+cu124-cp312-cp312-win_amd64.whl"
$torchUrl = "https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl"

Write-Host "Downloading PyTorch CUDA 12.4 wheel (~2.5 GB) with resume support..."
curl.exe -L -C - --retry 20 --retry-delay 5 -o $torchWhl $torchUrl

if (-not (Test-Path $torchWhl)) {
    Write-Error "Failed to download $torchWhl"
    exit 1
}

Write-Host "Installing PyTorch and TorchVision into .venv..."
.\.venv\Scripts\pip install --no-cache-dir $torchWhl .\torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl

Write-Host "Cleaning up wheel files..."
Remove-Item $torchWhl -ErrorAction SilentlyContinue
Remove-Item .\torchvision-0.21.0+cu124-cp312-cp312-win_amd64.whl -ErrorAction SilentlyContinue

Write-Host "Verifying GPU in .venv..."
.\.venv\Scripts\python.exe -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

Write-Host "=== GPU Setup Complete! ==="
