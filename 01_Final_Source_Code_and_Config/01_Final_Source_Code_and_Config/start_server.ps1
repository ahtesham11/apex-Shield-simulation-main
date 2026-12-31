# Starts the APEX-NAV backend on Windows (the React web-ui/ is not part of this download).
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue |
    ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
Write-Host "Starting backend on http://localhost:8000 (health: /health) - Ctrl+C to stop"
python server.py
