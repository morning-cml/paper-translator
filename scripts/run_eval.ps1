# Run the golden evaluation harness strictly inside `paper-workbench`.
# If no arguments are supplied, runs the M0 baseline against benchmarks/manifest.json.
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Launcher = Join-Path $PSScriptRoot "run_python.ps1"
if ($args.Count -eq 0) {
    $Manifest = Join-Path $RepoRoot "benchmarks\manifest.json"
    $BaselineOut = Join-Path $RepoRoot "benchmarks\baselines\m0_baseline.json"
    & $Launcher -m eval.benchmark baseline --manifest $Manifest --out $BaselineOut
} else {
    & $Launcher -m eval.benchmark @args
}
exit $LASTEXITCODE
