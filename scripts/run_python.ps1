# Portable isolated Python launcher for PaperTranslator v2.
# Auto-discovers this project's `.venv` or the isolated Conda environment
# `paper-workbench`, and strictly refuses MSYS2 / Conda base / system Python
# (AGENTS.md Section 2).

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$ProjectVenvPython = [System.IO.Path]::GetFullPath((Join-Path $RepoRoot ".venv\Scripts\python.exe"))
$ProjectVenvLower = $ProjectVenvPython.ToLowerInvariant()

function Test-SafeFile {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck)) { return $false }
    try {
        return (Test-Path -LiteralPath $PathToCheck -PathType Leaf -ErrorAction SilentlyContinue)
    } catch {
        return $false
    }
}

function Test-IsValidCondaWorkbenchPath {
    param([string]$PathToCheck)
    if (-not (Test-SafeFile $PathToCheck)) { return $false }
    try {
        $Full = [System.IO.Path]::GetFullPath(($PathToCheck.Trim() -replace '/', '\'))
    } catch {
        return $false
    }
    $Low = $Full.ToLowerInvariant()
    if ($Low -like "*msys64*" -or $Low -like "*mingw*") { return $false }
    return ($Low -like "*\envs\paper-workbench\python.exe")
}

function Find-CondaPaperWorkbenchPython {
    $Candidates = New-Object System.Collections.Generic.List[string]

    # 3. Active Conda env if named `paper-workbench`
    if (-not [string]::IsNullOrWhiteSpace($env:CONDA_PREFIX)) {
        $PrefixClean = $env:CONDA_PREFIX.Trim().TrimEnd('\', '/')
        $Leaf = Split-Path -Leaf $PrefixClean
        if ($Leaf -ieq "paper-workbench") {
            $Candidates.Add((Join-Path $PrefixClean "python.exe"))
        }
        $Candidates.Add((Join-Path $PrefixClean "envs\paper-workbench\python.exe"))
    }

    # 4a. Conda root inferred from $env:CONDA_EXE
    if (-not [string]::IsNullOrWhiteSpace($env:CONDA_EXE)) {
        try {
            $CondaScriptsDir = Split-Path -Parent $env:CONDA_EXE.Trim()
            $CondaRoot = Split-Path -Parent $CondaScriptsDir
            if ($CondaRoot) {
                $Candidates.Add((Join-Path $CondaRoot "envs\paper-workbench\python.exe"))
            }
        } catch {
            # Ignore malformed CONDA_EXE
        }
    }

    # 4b. User-profile .conda env & environments.txt registry
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $UserConda = Join-Path $env:USERPROFILE ".conda"
        $Candidates.Add((Join-Path $UserConda "envs\paper-workbench\python.exe"))
        $EnvsTxt = Join-Path $UserConda "environments.txt"
        if (Test-SafeFile $EnvsTxt) {
            try {
                foreach ($Line in (Get-Content -LiteralPath $EnvsTxt -ErrorAction SilentlyContinue)) {
                    $Trimmed = $Line.Trim().TrimEnd('\', '/')
                    if (-not $Trimmed) { continue }
                    if ((Split-Path -Leaf $Trimmed) -ieq "paper-workbench") {
                        $Candidates.Add((Join-Path $Trimmed "python.exe"))
                    }
                }
            } catch {
                # Ignore unreadable environments.txt
            }
        }
    }

    # Fast check before invoking external `conda info --base`
    foreach ($Cand in $Candidates) {
        if (Test-IsValidCondaWorkbenchPath $Cand) {
            return $Cand
        }
    }

    # 4c. Query `conda info --base` if conda executable is on PATH
    foreach ($CondaName in @("conda.exe", "conda.bat")) {
        $Cmd = Get-Command $CondaName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $Cmd -and $Cmd.Source) {
            $PrevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $BaseOut = & $Cmd.Source info --base 2>$null
                if ($LASTEXITCODE -eq 0 -and $BaseOut) {
                    $BaseDir = ($BaseOut | Select-Object -First 1).ToString().Trim()
                    if ($BaseDir) {
                        $BaseCand = Join-Path $BaseDir "envs\paper-workbench\python.exe"
                        if (Test-IsValidCondaWorkbenchPath $BaseCand) {
                            return $BaseCand
                        }
                    }
                }
            } catch {
                # Ignore conda probe failures
            } finally {
                $ErrorActionPreference = $PrevEap
            }
            break
        }
    }

    # 4d. Common Windows Conda installation roots (no hardcoded username)
    $CommonRoots = New-Object System.Collections.Generic.List[string]
    $RootBases = @()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $RootBases += $env:USERPROFILE
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $RootBases += $env:LOCALAPPDATA
        $RootBases += (Join-Path $env:LOCALAPPDATA "Continuum")
    }
    $RootBases += @("C:\ProgramData", "C:\", "D:\")

    foreach ($Base in $RootBases) {
        foreach ($Distro in @("miniconda3", "anaconda3", "miniforge3", "mambaforge")) {
            $CommonRoots.Add((Join-Path $Base $Distro))
        }
    }
    foreach ($Root in $CommonRoots) {
        $Cand = Join-Path $Root "envs\paper-workbench\python.exe"
        if (Test-IsValidCondaWorkbenchPath $Cand) {
            return $Cand
        }
    }
    return $null
}

$RawPython = $null
if (-not [string]::IsNullOrWhiteSpace($env:PAPER_WORKBENCH_PYTHON)) {
    # 1. Explicit environment override (still strictly validated below)
    $RawPython = $env:PAPER_WORKBENCH_PYTHON
} elseif (Test-SafeFile $ProjectVenvPython) {
    # 2. Project-local `.venv`
    $RawPython = $ProjectVenvPython
} else {
    # 3 & 4. Auto-discovered Conda `paper-workbench`
    $RawPython = Find-CondaPaperWorkbenchPython
}

if ([string]::IsNullOrWhiteSpace($RawPython)) {
    [Console]::Error.WriteLine("[FAIL] No isolated Python environment found (checked .venv and Conda env 'paper-workbench').")
    [Console]::Error.WriteLine("[INFO] Run one-click setup first: .\scripts\setup.ps1")
    exit 2
}

$NormalizedPython = $RawPython.Trim() -replace '/', '\'
try {
    if (-not [System.IO.Path]::IsPathRooted($NormalizedPython)) {
        $NormalizedPython = Join-Path $PWD.ProviderPath $NormalizedPython
    }
    $NormalizedPython = [System.IO.Path]::GetFullPath($NormalizedPython)
} catch {
    [Console]::Error.WriteLine("[FAIL] Invalid Python path: $RawPython")
    exit 2
}

$LowerPath = $NormalizedPython.ToLowerInvariant()
if ($LowerPath -like "*msys64*" -or $LowerPath -like "*mingw*") {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch MSYS2 Python: $NormalizedPython")
    exit 2
}
if (
    $LowerPath -like "*\miniconda3\python.exe" -or
    $LowerPath -like "*\anaconda3\python.exe" -or
    $LowerPath -like "*\miniforge3\python.exe" -or
    $LowerPath -like "*\mambaforge\python.exe"
) {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch Conda base Python: $NormalizedPython")
    exit 2
}

$IsProjectVenv = ($LowerPath -eq $ProjectVenvLower)
$IsCondaWorkbench = ($LowerPath -like "*\envs\paper-workbench\python.exe")

if (-not ($IsProjectVenv -or $IsCondaWorkbench)) {
    [Console]::Error.WriteLine("[FAIL] Refusing to launch Python outside isolated project '.venv' or Conda 'paper-workbench' environment: $NormalizedPython")
    exit 2
}

if ($IsProjectVenv) {
    $PyvenvCfg = Join-Path $RepoRoot ".venv\pyvenv.cfg"
    if (Test-SafeFile $PyvenvCfg) {
        try {
            $CfgContent = (Get-Content -LiteralPath $PyvenvCfg -Raw -ErrorAction SilentlyContinue).ToLowerInvariant()
            if ($CfgContent -like "*msys64*" -or $CfgContent -like "*mingw*") {
                [Console]::Error.WriteLine("[FAIL] Refusing project .venv created from MSYS2 Python: $NormalizedPython")
                exit 2
            }
        } catch {
            # Ignore unreadable pyvenv.cfg
        }
    }
}

if (-not (Test-SafeFile $NormalizedPython)) {
    [Console]::Error.WriteLine("[FAIL] Isolated Python not found: $NormalizedPython")
    [Console]::Error.WriteLine("[INFO] Run one-click setup first: .\scripts\setup.ps1")
    exit 2
}

$EnvDir = Split-Path -Parent $NormalizedPython
$BackendPath = Join-Path $RepoRoot "backend"
$PrevPythonPath = $env:PYTHONPATH
$PrevPythonHome = $env:PYTHONHOME
$PrevPath = $env:PATH

if ($PrevPythonPath) {
    $env:PYTHONPATH = "$RepoRoot;$BackendPath;$PrevPythonPath"
} else {
    $env:PYTHONPATH = "$RepoRoot;$BackendPath"
}
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue

$PathEntries = New-Object System.Collections.Generic.List[string]
if ($IsProjectVenv) {
    $VenvRoot = Split-Path -Parent $EnvDir
    foreach ($Dir in @($EnvDir, $VenvRoot)) {
        if (Test-Path -LiteralPath $Dir -PathType Container -ErrorAction SilentlyContinue) {
            $PathEntries.Add($Dir)
        }
    }
} else {
    foreach ($Dir in @($EnvDir, "$EnvDir\Library\bin", "$EnvDir\Scripts")) {
        if (Test-Path -LiteralPath $Dir -PathType Container -ErrorAction SilentlyContinue) {
            $PathEntries.Add($Dir)
        }
    }
}
$EnvPathPrefix = ($PathEntries -join ";")
if ($EnvPathPrefix) {
    $env:PATH = if ($PrevPath) { "$EnvPathPrefix;$PrevPath" } else { $EnvPathPrefix }
}

$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $NormalizedPython @args
    $code = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEap
    if ($null -eq $PrevPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONPATH = $PrevPythonPath
    }
    if ($null -eq $PrevPythonHome) {
        Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONHOME = $PrevPythonHome
    }
    $env:PATH = $PrevPath
}
exit $code
