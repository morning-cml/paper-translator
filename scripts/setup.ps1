# One-click universal Windows installer for PaperTranslator v2 (GBK-safe).
#
# Automatically sets up an isolated Python 3.11+ environment (either Conda env
# `paper-workbench` or project-local `.venv`), installs backend dependencies
# strictly inside that isolated environment, and builds the frontend ONLY if
# prebuilt `frontend\dist\index.html` is not already present (Release zips do
# NOT require Node.js).
#
# Strictly refuses MSYS2 Python, Conda `base`, raw system Python, and global npm.
#
# Usage:
#   .\scripts\setup.ps1                 # Auto-detect Conda or Python 3.11+ (.venv)
#   .\scripts\setup.ps1 -UseVenv        # Force project-local `.venv` (no Conda)
#   .\scripts\setup.ps1 -Dev            # Also install pytest / ruff dev tools
#   .\scripts\setup.ps1 -CheckOnly      # Inspect planned setup without changes
#   .\scripts\setup.ps1 -DryRun         # Print exact commands without executing

param(
    [switch]$UseVenv,
    [switch]$UseConda,
    [switch]$Dev,
    [switch]$SkipFrontend,
    [switch]$ForceFrontend,
    [switch]$DryRun,
    [switch]$CheckOnly,
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"

if ($UseVenv -and $UseConda) {
    [Console]::Error.WriteLine("[FAIL] Cannot specify both -UseVenv and -UseConda.")
    exit 2
}
if ($UseConda -and -not [string]::IsNullOrWhiteSpace($PythonPath)) {
    [Console]::Error.WriteLine("[FAIL] Cannot specify both -UseConda and -PythonPath.")
    exit 2
}

$ReadOnlyMode = ($DryRun.IsPresent -or $CheckOnly.IsPresent)
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$ProjectVenvDir = Join-Path $RepoRoot ".venv"
$ProjectVenvPython = Join-Path $ProjectVenvDir "Scripts\python.exe"
$BackendDir = Join-Path $RepoRoot "backend"
$FrontendDistIndex = Join-Path $RepoRoot "frontend\dist\index.html"
$FrontendPkgJson = Join-Path $RepoRoot "frontend\package.json"

function Test-SafeFile {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck)) { return $false }
    try {
        return (Test-Path -LiteralPath $PathToCheck -PathType Leaf -ErrorAction SilentlyContinue)
    } catch {
        return $false
    }
}

function Test-SafeDir {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck)) { return $false }
    try {
        return (Test-Path -LiteralPath $PathToCheck -PathType Container -ErrorAction SilentlyContinue)
    } catch {
        return $false
    }
}

function Test-IsForbiddenBasePythonPath {
    param([string]$PathStr)
    if ([string]::IsNullOrWhiteSpace($PathStr)) { return $true }
    $Low = $PathStr.ToLowerInvariant().Replace('/', '\')
    if ($Low -like "*msys64*" -or $Low -like "*mingw*") { return $true }
    if ($Low -like "*\windowsapps\python*.exe") { return $true }
    return $false
}

function Test-IsCondaBasePythonPath {
    param([string]$PathStr)
    if ([string]::IsNullOrWhiteSpace($PathStr)) { return $false }
    $Low = $PathStr.ToLowerInvariant().Replace('/', '\')
    return (
        $Low -like "*\miniconda3\python.exe" -or
        $Low -like "*\anaconda3\python.exe" -or
        $Low -like "*\miniforge3\python.exe" -or
        $Low -like "*\mambaforge\python.exe"
    )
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

function Test-IsMsysVenv {
    param([string]$VenvRootDir)
    $PyvenvCfg = Join-Path $VenvRootDir "pyvenv.cfg"
    if (-not (Test-SafeFile $PyvenvCfg)) { return $false }
    try {
        $CfgContent = (Get-Content -LiteralPath $PyvenvCfg -Raw -ErrorAction SilentlyContinue).ToLowerInvariant()
        return ($CfgContent -like "*msys64*" -or $CfgContent -like "*mingw*")
    } catch {
        return $false
    }
}

function Find-CondaExe {
    if (-not [string]::IsNullOrWhiteSpace($env:CONDA_EXE)) {
        $Cand = $env:CONDA_EXE.Trim()
        if (Test-SafeFile $Cand) { return $Cand }
    }
    foreach ($Name in @("conda.exe", "conda.bat")) {
        $Cmd = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $Cmd -and (Test-SafeFile $Cmd.Source)) {
            return $Cmd.Source
        }
    }
    $RootBases = @()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $RootBases += $env:USERPROFILE }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $RootBases += $env:LOCALAPPDATA
        $RootBases += (Join-Path $env:LOCALAPPDATA "Continuum")
    }
    $RootBases += @("C:\ProgramData", "C:\", "D:\")
    foreach ($Base in $RootBases) {
        foreach ($Distro in @("miniconda3", "anaconda3", "miniforge3", "mambaforge")) {
            foreach ($Sub in @("Scripts\conda.exe", "condabin\conda.bat")) {
                $Cand = Join-Path (Join-Path $Base $Distro) $Sub
                if (Test-SafeFile $Cand) { return $Cand }
            }
        }
    }
    return $null
}

function Find-ExistingCondaWorkbenchPython {
    param([string]$DiscoveredCondaExe)
    $Candidates = New-Object System.Collections.Generic.List[string]

    if (-not [string]::IsNullOrWhiteSpace($env:CONDA_PREFIX)) {
        $PrefixClean = $env:CONDA_PREFIX.Trim().TrimEnd('\', '/')
        if ((Split-Path -Leaf $PrefixClean) -ieq "paper-workbench") {
            $Candidates.Add((Join-Path $PrefixClean "python.exe"))
        }
        $Candidates.Add((Join-Path $PrefixClean "envs\paper-workbench\python.exe"))
    }
    if (-not [string]::IsNullOrWhiteSpace($DiscoveredCondaExe)) {
        try {
            $ParentDir = Split-Path -Parent $DiscoveredCondaExe
            $CondaRoot = Split-Path -Parent $ParentDir
            if ($CondaRoot) {
                $Candidates.Add((Join-Path $CondaRoot "envs\paper-workbench\python.exe"))
            }
        } catch {
            # Ignore
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $UserConda = Join-Path $env:USERPROFILE ".conda"
        $Candidates.Add((Join-Path $UserConda "envs\paper-workbench\python.exe"))
        $EnvsTxt = Join-Path $UserConda "environments.txt"
        if (Test-SafeFile $EnvsTxt) {
            try {
                foreach ($Line in (Get-Content -LiteralPath $EnvsTxt -ErrorAction SilentlyContinue)) {
                    $Trimmed = $Line.Trim().TrimEnd('\', '/')
                    if ($Trimmed -and ((Split-Path -Leaf $Trimmed) -ieq "paper-workbench")) {
                        $Candidates.Add((Join-Path $Trimmed "python.exe"))
                    }
                }
            } catch {
                # Ignore
            }
        }
    }
    foreach ($Cand in $Candidates) {
        if (Test-IsValidCondaWorkbenchPath $Cand) { return $Cand }
    }

    if (-not [string]::IsNullOrWhiteSpace($DiscoveredCondaExe)) {
        $PrevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $BaseOut = & $DiscoveredCondaExe info --base 2>$null
            if ($LASTEXITCODE -eq 0 -and $BaseOut) {
                $BaseDir = ($BaseOut | Select-Object -First 1).ToString().Trim()
                if ($BaseDir) {
                    $BaseCand = Join-Path $BaseDir "envs\paper-workbench\python.exe"
                    if (Test-IsValidCondaWorkbenchPath $BaseCand) { return $BaseCand }
                }
            }
        } catch {
            # Ignore
        } finally {
            $ErrorActionPreference = $PrevEap
        }
    }

    $RootBases = @()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) { $RootBases += $env:USERPROFILE }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $RootBases += $env:LOCALAPPDATA
        $RootBases += (Join-Path $env:LOCALAPPDATA "Continuum")
    }
    $RootBases += @("C:\ProgramData", "C:\", "D:\")
    foreach ($Base in $RootBases) {
        foreach ($Distro in @("miniconda3", "anaconda3", "miniforge3", "mambaforge")) {
            $Cand = Join-Path (Join-Path $Base $Distro) "envs\paper-workbench\python.exe"
            if (Test-IsValidCondaWorkbenchPath $Cand) { return $Cand }
        }
    }
    return $null
}

function Probe-PythonVersion {
    param([string]$ExePath)
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $null }
    if (-not (Test-SafeFile $ExePath)) { return $null }
    if (Test-IsForbiddenBasePythonPath $ExePath) { return $null }
    $PrevEap = $ErrorActionPreference
    $PrevPyHome = $env:PYTHONHOME
    $ErrorActionPreference = "Continue"
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    try {
        $Out = & $ExePath -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{sys.executable}')" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $Out) { return $null }
        $First = ($Out | Select-Object -First 1).ToString().Trim()
        $Parts = $First.Split('|', 2)
        if ($Parts.Length -lt 2) { return $null }
        $VerStr = $Parts[0].Trim()
        $RealExe = $Parts[1].Trim()
        if (Test-IsForbiddenBasePythonPath $RealExe) { return $null }
        $VerNums = $VerStr.Split('.')
        $Major = [int]$VerNums[0]
        $Minor = [int]$VerNums[1]
        if ($Major -lt 3 -or ($Major -eq 3 -and $Minor -lt 11)) { return $null }
        return [ordered]@{
            executable = $RealExe
            version = $VerStr
            is_conda_base = (Test-IsCondaBasePythonPath $RealExe)
        }
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $PrevEap
        if ($null -eq $PrevPyHome) {
            Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONHOME = $PrevPyHome
        }
    }
}

function Find-BasePythonForVenv {
    param([string]$ExplicitPython)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPython)) {
        $ResolvedExplicit = $ExplicitPython.Trim() -replace '/', '\'
        if (-not [System.IO.Path]::IsPathRooted($ResolvedExplicit)) {
            $ResolvedExplicit = Join-Path $PWD.ProviderPath $ResolvedExplicit
        }
        try {
            $ResolvedExplicit = [System.IO.Path]::GetFullPath($ResolvedExplicit)
        } catch {
            [Console]::Error.WriteLine("[FAIL] Invalid -PythonPath: $ExplicitPython")
            exit 2
        }
        if (Test-IsForbiddenBasePythonPath $ResolvedExplicit) {
            [Console]::Error.WriteLine("[FAIL] Refusing MSYS2/WindowsApps Python for -PythonPath: $ResolvedExplicit")
            exit 2
        }
        $Info = Probe-PythonVersion $ResolvedExplicit
        if ($null -eq $Info) {
            [Console]::Error.WriteLine("[FAIL] -PythonPath is not a usable Python 3.11+ interpreter: $ResolvedExplicit")
            exit 2
        }
        return $Info
    }

    $CandidatePaths = New-Object System.Collections.Generic.List[string]

    # 1. Windows Python Launcher (`py -3.11`, `-3.12`, `-3.13`, `-3`)
    $PyLauncher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $PyLauncher -and (Test-SafeFile $PyLauncher.Source)) {
        $PrevEap = $ErrorActionPreference
        $PrevPyHome = $env:PYTHONHOME
        $ErrorActionPreference = "Continue"
        Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
        try {
            foreach ($Tag in @("-3.11", "-3.12", "-3.13", "-3")) {
                try {
                    $ExeOut = & $PyLauncher.Source $Tag -c "import sys; print(sys.executable)" 2>$null
                    if ($LASTEXITCODE -eq 0 -and $ExeOut) {
                        $Resolved = ($ExeOut | Select-Object -First 1).ToString().Trim()
                        if ($Resolved -and -not (Test-IsForbiddenBasePythonPath $Resolved)) {
                            $CandidatePaths.Add($Resolved)
                        }
                    }
                } catch {
                    # Ignore missing version tag
                }
            }
        } finally {
            $ErrorActionPreference = $PrevEap
            if ($null -eq $PrevPyHome) {
                Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
            } else {
                $env:PYTHONHOME = $PrevPyHome
            }
        }
    }

    # 2. Standard standalone Python.org installations on Windows
    $StandBases = @()
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $StandBases += (Join-Path $env:LOCALAPPDATA "Programs\Python")
    }
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $StandBases += $env:ProgramFiles
    }
    $StandBases += "C:\"
    foreach ($Base in $StandBases) {
        foreach ($VerDir in @("Python311", "Python312", "Python313")) {
            $CandidatePaths.Add((Join-Path (Join-Path $Base $VerDir) "python.exe"))
        }
    }

    # 3. `python.exe` entries on PATH (strictly skipping MSYS2 & WindowsApps stubs)
    $PathPythons = Get-Command python.exe -All -CommandType Application -ErrorAction SilentlyContinue
    foreach ($Cmd in $PathPythons) {
        if ($Cmd.Source -and -not (Test-IsForbiddenBasePythonPath $Cmd.Source)) {
            $CandidatePaths.Add($Cmd.Source)
        }
    }

    $FallbackCondaBase = $null
    $Seen = @{}
    foreach ($Cand in $CandidatePaths) {
        $Key = $Cand.ToLowerInvariant()
        if ($Seen.ContainsKey($Key)) { continue }
        $Seen[$Key] = $true
        $Info = Probe-PythonVersion $Cand
        if ($null -eq $Info) { continue }
        if (-not $Info.is_conda_base) {
            return $Info
        }
        if ($null -eq $FallbackCondaBase) {
            $FallbackCondaBase = $Info
        }
    }
    return $FallbackCondaBase
}

function Find-NodeDir {
    if (-not [string]::IsNullOrWhiteSpace($env:PAPER_WORKBENCH_NODE_DIR)) {
        $Explicit = $env:PAPER_WORKBENCH_NODE_DIR.Trim()
        if (Test-SafeFile (Join-Path $Explicit "npm.cmd")) { return $Explicit }
        return $null
    }
    $NpmOnPath = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $NpmOnPath -and (Test-SafeFile $NpmOnPath.Source)) {
        return (Split-Path -Parent $NpmOnPath.Source)
    }
    $Candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $Candidates.Add((Join-Path $env:ProgramFiles "nodejs"))
    }
    $ProgFilesX86 = ${env:ProgramFiles(x86)}
    if (-not [string]::IsNullOrWhiteSpace($ProgFilesX86)) {
        $Candidates.Add((Join-Path $ProgFilesX86 "nodejs"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $Candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\nodejs"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:NVM_SYMLINK)) {
        $Candidates.Add($env:NVM_SYMLINK.Trim())
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $Candidates.Add((Join-Path $env:USERPROFILE "node22"))
        $Candidates.Add((Join-Path $env:USERPROFILE "nodejs"))
    }
    foreach ($Cand in $Candidates) {
        if (Test-SafeFile (Join-Path $Cand "npm.cmd")) { return $Cand }
    }
    return $null
}

function Find-TexLiveXelatex {
    foreach ($EnvKey in @("PAPER_TRANSLATOR_TEXLIVE_BIN", "TEXLIVE_BIN")) {
        $Val = [Environment]::GetEnvironmentVariable($EnvKey)
        if (-not [string]::IsNullOrWhiteSpace($Val)) {
            $P = Join-Path $Val.Trim() "xelatex.exe"
            if (Test-SafeFile $P) { return $P }
        }
    }
    $OnPath = Get-Command xelatex.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $OnPath -and (Test-SafeFile $OnPath.Source)) { return $OnPath.Source }

    $TlRoots = @()
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $TlRoots += (Join-Path $env:USERPROFILE "texlive")
    }
    $TlRoots += @("C:\texlive", "D:\texlive")
    foreach ($Root in $TlRoots) {
        if (-not (Test-SafeDir $Root)) { continue }
        $Years = Get-ChildItem -LiteralPath $Root -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
        foreach ($Yr in $Years) {
            foreach ($Sub in @("bin\windows\xelatex.exe", "bin\win32\xelatex.exe")) {
                $P = Join-Path $Yr.FullName $Sub
                if (Test-SafeFile $P) { return $P }
            }
        }
    }
    return $null
}

function Test-WebView2Installed {
    foreach ($Base in @(
        "C:\Program Files (x86)\Microsoft\EdgeWebView\Application",
        "C:\Program Files\Microsoft\EdgeWebView\Application"
    )) {
        if (Test-SafeDir $Base) {
            $Subs = Get-ChildItem -LiteralPath $Base -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^\d' }
            if ($Subs) { return $true }
        }
    }
    return $false
}

Write-Host "=== PaperTranslator v2 Universal Windows Setup ==="
Write-Host "[INFO] Workspace: $RepoRoot"
if ($CheckOnly) {
    Write-Host "[INFO] Mode: CHECK-ONLY (no environments or packages will be modified)"
} elseif ($DryRun) {
    Write-Host "[INFO] Mode: DRY-RUN (no environments or packages will be modified)"
}

# ------------------------------------------------------------------
# Step 1/3: Discover or create isolated Python environment
# ------------------------------------------------------------------
# If caller explicitly provided -PythonPath, validate immediately and use venv mode.
$HasExplicitPython = -not [string]::IsNullOrWhiteSpace($PythonPath)
if ($HasExplicitPython) {
    $BasePythonInfo = Find-BasePythonForVenv -ExplicitPython $PythonPath
}

$CondaExe = Find-CondaExe
$ExistingVenv = Test-SafeFile $ProjectVenvPython
$ExistingCondaEnv = Find-ExistingCondaWorkbenchPython -DiscoveredCondaExe $CondaExe

$SelectedMode = ""
$TargetPython = ""
$NeedsCreate = $false
if (-not $HasExplicitPython) {
    $BasePythonInfo = $null
}

if ($UseVenv -or $HasExplicitPython) {
    $SelectedMode = "venv"
    if ($ExistingVenv) {
        if (Test-IsMsysVenv $ProjectVenvDir) {
            [Console]::Error.WriteLine("[FAIL] Existing project .venv was created from MSYS2 Python and is refused: $ProjectVenvPython")
            [Console]::Error.WriteLine("[INFO] Delete .venv and re-run .\scripts\setup.ps1 with a standard Python 3.11+ or Conda.")
            exit 2
        }
        $TargetPython = $ProjectVenvPython
    } else {
        if ($null -eq $BasePythonInfo) {
            $BasePythonInfo = Find-BasePythonForVenv -ExplicitPython $PythonPath
        }
        if ($null -eq $BasePythonInfo) {
            [Console]::Error.WriteLine("[FAIL] -UseVenv requested, but no non-MSYS2 Python 3.11+ interpreter was found.")
            [Console]::Error.WriteLine("[INFO] Install Python 3.11 from https://www.python.org/downloads/windows/ or pass -PythonPath.")
            exit 2
        }
        $TargetPython = $ProjectVenvPython
        $NeedsCreate = $true
    }
} elseif ($UseConda) {
    $SelectedMode = "conda"
    if ($ExistingCondaEnv) {
        $TargetPython = $ExistingCondaEnv
    } elseif ($CondaExe) {
        $NeedsCreate = $true
    } else {
        [Console]::Error.WriteLine("[FAIL] -UseConda requested, but conda was not found on this machine.")
        [Console]::Error.WriteLine("[INFO] Install Miniconda or run .\scripts\setup.ps1 -UseVenv with Python 3.11+.")
        exit 2
    }
} else {
    if ($ExistingVenv) {
        if (Test-IsMsysVenv $ProjectVenvDir) {
            [Console]::Error.WriteLine("[FAIL] Existing project .venv was created from MSYS2 Python and is refused: $ProjectVenvPython")
            [Console]::Error.WriteLine("[INFO] Delete .venv and re-run .\scripts\setup.ps1 with a standard Python 3.11+ or Conda.")
            exit 2
        }
        $SelectedMode = "venv"
        $TargetPython = $ProjectVenvPython
    } elseif ($ExistingCondaEnv) {
        $SelectedMode = "conda"
        $TargetPython = $ExistingCondaEnv
    } elseif ($CondaExe) {
        $SelectedMode = "conda"
        $NeedsCreate = $true
    } else {
        $BasePythonInfo = Find-BasePythonForVenv -ExplicitPython $PythonPath
        if ($null -ne $BasePythonInfo) {
            $SelectedMode = "venv"
            $TargetPython = $ProjectVenvPython
            $NeedsCreate = $true
        } else {
            [Console]::Error.WriteLine("[FAIL] Neither Conda nor standalone Python 3.11+ was found (MSYS2 Python is refused).")
            [Console]::Error.WriteLine("[INFO] Install Python 3.11 (https://www.python.org/downloads/windows/) or Miniconda, then re-run .\scripts\setup.ps1.")
            exit 2
        }
    }
}

Write-Host ""
Write-Host "[Step 1/3] Isolated Python Environment ($SelectedMode)"
if (-not $NeedsCreate) {
    $EnvProbe = Probe-PythonVersion $TargetPython
    if ($null -eq $EnvProbe) {
        [Console]::Error.WriteLine("[FAIL] Existing isolated Python is unusable or < 3.11: $TargetPython")
        exit 2
    }
    Write-Host "[OK] Found existing isolated Python $($EnvProbe.version): $TargetPython"
} else {
    if ($SelectedMode -eq "conda") {
        if ($ReadOnlyMode) {
            Write-Host "[DRY-RUN] Would create isolated Conda env: `"$CondaExe`" create -n paper-workbench python=3.11 -y"
            $TargetPython = "<conda-root>\envs\paper-workbench\python.exe"
        } else {
            Write-Host "[INFO] Creating isolated Conda environment 'paper-workbench' (Python 3.11)..."
            $PrevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                & $CondaExe create -n paper-workbench python=3.11 -y
                $CondaCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $PrevEap
            }
            if ($CondaCode -ne 0) {
                [Console]::Error.WriteLine("[FAIL] conda create failed with exit code $CondaCode")
                exit $CondaCode
            }
            $TargetPython = Find-ExistingCondaWorkbenchPython -DiscoveredCondaExe $CondaExe
            if (-not (Test-SafeFile $TargetPython)) {
                [Console]::Error.WriteLine("[FAIL] Created Conda env 'paper-workbench' but could not locate its python.exe.")
                exit 2
            }
            Write-Host "[OK] Created isolated Conda environment: $TargetPython"
        }
    } else {
        if ($ReadOnlyMode) {
            Write-Host "[DRY-RUN] Would create project .venv using Python $($BasePythonInfo.version) ($($BasePythonInfo.executable)): `"$($BasePythonInfo.executable)`" -m venv `"$ProjectVenvDir`""
        } else {
            Write-Host "[INFO] Creating project-local .venv using Python $($BasePythonInfo.version) ($($BasePythonInfo.executable))..."
            $PrevEap = $ErrorActionPreference
            $PrevPyHome = $env:PYTHONHOME
            $ErrorActionPreference = "Continue"
            Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
            try {
                & $BasePythonInfo.executable -m venv $ProjectVenvDir
                $VenvCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $PrevEap
                if ($null -eq $PrevPyHome) {
                    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
                } else {
                    $env:PYTHONHOME = $PrevPyHome
                }
            }
            if ($VenvCode -ne 0) {
                [Console]::Error.WriteLine("[FAIL] python -m venv failed with exit code $VenvCode")
                exit $VenvCode
            }
            if (-not (Test-SafeFile $ProjectVenvPython)) {
                [Console]::Error.WriteLine("[FAIL] .venv created but python.exe missing at: $ProjectVenvPython")
                exit 2
            }
            Write-Host "[OK] Created isolated project .venv: $ProjectVenvPython"
        }
    }
}

# ------------------------------------------------------------------
# Step 2/3: Install backend dependencies into isolated env ONLY
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 2/3] Backend Dependencies"
# Use repo-relative spec after Push-Location so spaces or `[...]` in $RepoRoot never break pip extras
$PipRelSpec = if ($Dev) { ".\backend[dev]" } else { ".\backend" }
if (-not (Test-SafeFile (Join-Path $BackendDir "pyproject.toml"))) {
    [Console]::Error.WriteLine("[FAIL] Missing backend\pyproject.toml at: $BackendDir")
    exit 2
}

if ($ReadOnlyMode) {
    Write-Host "[DRY-RUN] Would install backend into isolated env (cwd=$RepoRoot): `"$TargetPython`" -m pip install -e `"$PipRelSpec`""
} else {
    Write-Host "[INFO] Installing backend dependencies into isolated environment ($PipRelSpec)..."
    $PrevEap = $ErrorActionPreference
    $PrevPyHome = $env:PYTHONHOME
    $PrevPath = $env:PATH
    $EnvDir = Split-Path -Parent $TargetPython
    $PrefixDirs = New-Object System.Collections.Generic.List[string]
    if ($SelectedMode -eq "venv") {
        $VenvRoot = Split-Path -Parent $EnvDir
        foreach ($Dir in @($EnvDir, $VenvRoot)) {
            if (Test-SafeDir $Dir) { $PrefixDirs.Add($Dir) }
        }
    } else {
        foreach ($Dir in @($EnvDir, "$EnvDir\Library\bin", "$EnvDir\Scripts")) {
            if (Test-SafeDir $Dir) { $PrefixDirs.Add($Dir) }
        }
    }
    if ($PrefixDirs.Count -gt 0) {
        $env:PATH = (($PrefixDirs -join ";") + $(if ($PrevPath) { ";$PrevPath" } else { "" }))
    }
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    Push-Location -LiteralPath $RepoRoot
    $ErrorActionPreference = "Continue"
    try {
        & $TargetPython -m pip install -e $PipRelSpec
        $PipCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PrevEap
        Pop-Location
        $env:PATH = $PrevPath
        if ($null -eq $PrevPyHome) {
            Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
        } else {
            $env:PYTHONHOME = $PrevPyHome
        }
    }
    if ($PipCode -ne 0) {
        [Console]::Error.WriteLine("[FAIL] pip install failed with exit code $PipCode")
        exit $PipCode
    }
    Write-Host "[OK] Backend dependencies installed cleanly inside isolated environment."
}

# ------------------------------------------------------------------
# Step 3/3: Frontend bundle check / build
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 3/3] Frontend Bundle"
$HasDist = Test-SafeFile $FrontendDistIndex
$HasFrontendSrc = Test-SafeFile $FrontendPkgJson

if ($SkipFrontend) {
    Write-Host "[INFO] Skipping frontend step (-SkipFrontend)."
} elseif ($HasDist -and -not $ForceFrontend) {
    Write-Host "[OK] Prebuilt frontend bundle already exists ($FrontendDistIndex); Node.js not required."
} else {
    $NodeDir = Find-NodeDir
    if (-not $HasFrontendSrc) {
        [Console]::Error.WriteLine("[FAIL] Both frontend\dist\index.html and frontend\package.json are missing.")
        exit 2
    }
    if ([string]::IsNullOrWhiteSpace($NodeDir)) {
        if ($ReadOnlyMode) {
            Write-Host "[WARN] frontend\dist\index.html is missing and Node.js was not found."
            Write-Host "[INFO] Install Node.js 18+ (22 LTS recommended) to build from source, or download a Release zip with prebuilt frontend\dist."
        } else {
            [Console]::Error.WriteLine("[FAIL] frontend\dist\index.html is missing and Node.js was not found.")
            [Console]::Error.WriteLine("[INFO] Install Node.js 18+ (22 LTS recommended) or use a Release zip with prebuilt frontend\dist.")
            exit 2
        }
    } else {
        if ($ReadOnlyMode) {
            Write-Host "[DRY-RUN] Would build frontend via .\scripts\build_frontend.ps1 (Node at $NodeDir)"
        } else {
            Write-Host "[INFO] Building frontend production bundle using Node at $NodeDir..."
            & (Join-Path $PSScriptRoot "build_frontend.ps1")
            if ($LASTEXITCODE -ne 0) {
                [Console]::Error.WriteLine("[FAIL] Frontend build failed with exit code $LASTEXITCODE")
                exit $LASTEXITCODE
            }
            Write-Host "[OK] Frontend production bundle built: $FrontendDistIndex"
        }
    }
}

# ------------------------------------------------------------------
# Optional Capabilities Summary (never fails installation)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Optional Capabilities]"
$TexExe = Find-TexLiveXelatex
if ($TexExe) {
    Write-Host "[OK]   TeX Live detected ($TexExe) - Track A arXiv/LaTeX compilation enabled."
} else {
    Write-Host "[INFO] TeX Live not detected (optional: only needed for Track A LaTeX compilation; Track B PDF & Track C formats work without TeX Live)."
}

if (Test-WebView2Installed) {
    Write-Host "[OK]   Edge WebView2 runtime detected - native desktop window enabled."
} else {
    Write-Host "[INFO] Edge WebView2 not detected (optional: you can launch via .\scripts\run_workbench.ps1 --browser)."
}

Write-Host ""
if ($ReadOnlyMode) {
    Write-Host "[OK] Setup check completed (no files or environments were modified)."
} else {
    Write-Host "[OK] PaperTranslator v2 setup completed!"
}
Write-Host "[NEXT] Run diagnostics : .\scripts\run_diagnose.ps1"
Write-Host "[NEXT] Launch desktop  : .\scripts\run_workbench.ps1"
Write-Host "[NEXT] Launch browser  : .\scripts\run_workbench.ps1 --browser"
exit 0
