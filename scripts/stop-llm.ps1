# Stop the llama-server started by scripts/start-llm.ps1 (only that process, by its saved PID).
$repo = Split-Path $PSScriptRoot -Parent
$pidFile = Join-Path $repo 'results\raw\llama-server.pid'
if (Test-Path $pidFile) {
    $id = [int](Get-Content $pidFile)
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -eq 'llama-server') { Stop-Process -Id $id -Force; Write-Host "stopped llama-server pid $id" }
    else { Write-Host "no llama-server with pid $id" }
    Remove-Item $pidFile
} else { Write-Host "no pid file; nothing to stop" }
