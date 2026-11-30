# Launch the OpenCode compat shim, detached, idempotent.
# Runs opencode_proxy.py from this folder. Picks a python that actually has aiohttp
# (bare `python` on some machines lacks it -> ModuleNotFoundError at import).
# The started process's id goes to .run\shim-<Port>.pid, which the backend uses to stop it.
param([int]$Port = 18788, [string]$BindHost = '127.0.0.1')

$src    = Join-Path $PSScriptRoot 'opencode_proxy.py'
$run    = Join-Path $PSScriptRoot '.run'
$pidf   = Join-Path $run "shim-$Port.pid"
$log    = Join-Path $env:TEMP 'oc_proxy.log'
$err    = Join-Path $env:TEMP 'oc_proxy.err'
$slog   = Join-Path $env:TEMP 'oc_starter.log'
$cands  = @(
    'C:\Users\User\AppData\Local\Programs\Python\Python314\python.exe',
    'C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe',
    'C:\Users\User\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe'
)
$onPath = Get-Command python -ErrorAction SilentlyContinue
if ($onPath) { $cands += $onPath.Source }

# Add-Content opens/writes/closes, so two starters racing at logon cannot
# collide the way a cmd.exe ">>" redirect does (it opens exclusively).
function Log($m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    try { Add-Content -Path $slog -Value $line } catch { }
    Write-Host $line
}

# Already healthy? Then there is nothing to do.
try {
    $h = Invoke-RestMethod -Uri "http://${BindHost}:$Port/health" -TimeoutSec 3
    Log "already listening on ${BindHost}:$Port (default=$($h.default_model)) - no-op"
    exit 0
} catch { }

$py = $null
foreach ($c in $cands) {
    if (Test-Path $c) {
        & $c -c "import aiohttp" 2>$null
        if ($LASTEXITCODE -eq 0) { $py = $c; break }
    }
}
if (-not $py) { Log 'FATAL: no python with aiohttp found'; exit 1 }

Log "interpreter: $py"
New-Item -ItemType Directory -Force -Path $run | Out-Null
$proc = Start-Process -WindowStyle Hidden -PassThru $py -ArgumentList $src, '--host', $BindHost, '--port', $Port `
    -RedirectStandardOutput $log -RedirectStandardError $err
Set-Content -Path $pidf -Value $proc.Id

for ($i = 1; $i -le 20; $i++) {
    Start-Sleep -Seconds 1
    try {
        $h = Invoke-RestMethod -Uri "http://${BindHost}:$Port/health" -TimeoutSec 3
        Log "up after ${i}s on ${BindHost}:$Port (default=$($h.default_model), $($h.free_models.Count) free models)"
        exit 0
    } catch { }
}

Log 'FAILED to start'
if (Test-Path $err) { Get-Content $err -Tail 20 | ForEach-Object { Log "  $_" } }
exit 1
