# Start the LLM server for this project, reusing the serving project's llama.cpp build and model files
# read-only (nothing in that repo is changed). OpenAI-compatible API on http://127.0.0.1:$Port/v1.
# Usage (repo root):  powershell -ExecutionPolicy Bypass -File scripts/start-llm.ps1 [-Model qwen3-4b|qwen3.5-9b] [-Port 8081]
# Stop with:          powershell -ExecutionPolicy Bypass -File scripts/stop-llm.ps1
param(
    [ValidateSet('qwen3-4b', 'qwen3.5-9b')][string]$Model = 'qwen3-4b',
    [int]$Port = 8081,          # the serving project uses 8080
    [int]$Slots = 8,            # parallel requests
    [int]$Ctx = 32768,          # total KV cache tokens, shared by the slots (4,096 each with 8 slots)
    [switch]$Embeddings,        # embedding-only mode, mean-pooled final layer (representation probe, eval/probe.py)
    [ValidateSet('auto', 'on', 'off')][string]$Reasoning = 'auto'   # thinking models (qwen3.5): 'off' disables thinking (llama-server --reasoning, checked in --help of b13468 on 2026-12-19)
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$serving = Join-Path (Split-Path $repo -Parent) 'llm-serving-bench'
$models = @{
    'qwen3-4b'   = Join-Path $serving 'models\gguf\qwen3-4b-instruct-2507-Q4_K_M.gguf'
    'qwen3.5-9b' = Join-Path $env:USERPROFILE '.ollama\models\blobs\sha256-02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d'
}
$gguf = $models[$Model]
$exe = Join-Path $serving 'vendor\rocm\llama-server.exe'
foreach ($f in $exe, $gguf) { if (-not (Test-Path $f)) { throw "missing: $f" } }

# ROCm libraries (hipBLAS/rocBLAS) from the serving project's venv, prepended to PATH for this process only
$sp = Join-Path $serving '.venv-rocm\Lib\site-packages'
$env:PATH = "$sp\_rocm_sdk_libraries\bin;$sp\_rocm_sdk_core\bin;$env:PATH"

try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { Write-Host "already running on $Port"; exit 0 } } catch {}

New-Item -ItemType Directory -Force (Join-Path $repo 'results\raw') | Out-Null
$log = Join-Path $repo "results\raw\llama-server-$Model.log"
$args = @('-m', $gguf, '-dev', 'ROCm0', '-ngl', '99', '-fa', 'on', '-c', "$Ctx", '-np', "$Slots",
          '--jinja',                    # use the model's chat template, needed for tool calls
          '--reasoning', $Reasoning, '--metrics', '--host', '127.0.0.1', '--port', "$Port", '--alias', $Model)
if ($Embeddings) { $args += @('--embeddings', '--pooling', 'mean') }
$p = Start-Process -FilePath $exe -ArgumentList $args -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
$p.Id | Out-File -Encoding ascii (Join-Path $repo 'results\raw\llama-server.pid')
for ($i = 0; $i -lt 120; $i++) {
    try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { Write-Host "llama-server ($Model) ready on http://127.0.0.1:$Port/v1  pid $($p.Id)"; exit 0 } } catch {}
    if ($p.HasExited) { throw "llama-server exited; see $log" }
    Start-Sleep 1
}
throw "llama-server not healthy after 120 s; see $log"
