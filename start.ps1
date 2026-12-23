param(
    [int]$Port = 0,
    [string]$BindHost = ""
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$effectiveHost = if ($BindHost) {
    $BindHost
} elseif ($env:HOST) {
    $env:HOST
} else {
    "127.0.0.1"
}

$effectivePort = if ($Port -gt 0) {
    $Port
} elseif ($env:PORT -and ($env:PORT -as [int]) -gt 0) {
    [int]$env:PORT
} else {
    8055
}

$env:HOST = $effectiveHost
$env:PORT = "$effectivePort"

Write-Host "Starting VeriGround on http://${effectiveHost}:${effectivePort} (workers=1)..."
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host $effectiveHost --port $effectivePort --workers 1
