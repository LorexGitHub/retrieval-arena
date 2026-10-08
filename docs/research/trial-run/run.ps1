# Trial run: RUNNING-v2 step 3 on a reduced roster, in data/v2-trial, sharing data/v2/cache.
# Every arena stage resumes, so rerunning this continues where it stopped.
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$env:ARENA_DATA_DIR = (Join-Path (Get-Location) "data\v2-trial")
$env:ARENA_CACHE_DIR = (Join-Path (Get-Location) "data\v2\cache")
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$py = ".\.venv-v2\Scripts\python.exe"

$steps = @(
    @("corpus", "--dataset", "repliqa"),
    @("retrieve", "--dataset", "repliqa", "--models", "minilm-l6,minilm-l12,bge-small,bge-base"),
    @("generate", "--dataset", "repliqa", "--limit", "150"),
    @("judge", "--dataset", "repliqa", "--limit", "150"),
    @("similarity", "--dataset", "repliqa"),
    @("score", "--dataset", "repliqa"),
    @("annotate", "--dataset", "repliqa", "--make"),
    @("retest", "--dataset", "repliqa")
)
foreach ($s in $steps) {
    Write-Output "===== trial: $($s -join ' ')  $(Get-Date -Format HH:mm:ss)"
    & $py -m arena @s
    if ($LASTEXITCODE -ne 0) { throw "arena $($s[0]) failed with exit code $LASTEXITCODE" }
}
Write-Output "===== trial done $(Get-Date -Format HH:mm:ss)"
