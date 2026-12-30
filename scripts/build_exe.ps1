# Build PaperTranslator v2 frozen Windows desktop app (--onedir) and optional Inno Setup 6 installer.
#
# Pipeline:
#   1. Build frontend/dist via `.\scripts\build_frontend.ps1` (unless -SkipFrontend)
#   2. Build PyInstaller --onedir bundle into `dist\pyinstaller\PaperTranslator\PaperTranslator.exe`
#      using ONLY the isolated project `.venv` or Conda `paper-workbench` environment
#   3. Run real frozen smoke check (`PaperTranslator.exe --check`) and verify zero writes into bundle
#   4. Auto-discover Inno Setup 6 (`ISCC.exe`) and compile `dist\PaperTranslator-<ver>-Setup.exe`
#      if installed locally (otherwise report clean instructions for local/GitHub Actions build)
#
# Usage:
#   .\scripts\build_exe.ps1
#   .\scripts\build_exe.ps1 -AppVersion 2.0.0
#   .\scripts\build_exe.ps1 -SkipFrontend
#   .\scripts\build_exe.ps1 -SkipInstaller

param(
    [string]$AppVersion = "",
    [switch]$SkipFrontend,
    [switch]$SkipSmokeCheck,
    [switch]$SkipInstaller,
    [string]$IsccPath = ""
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$PythonLauncher = Join-Path $PSScriptRoot "run_python.ps1"
$FrontendBuilder = Join-Path $PSScriptRoot "build_frontend.ps1"
$FrontendDistIndex = Join-Path $RepoRoot "frontend\dist\index.html"
$PyprojectPath = Join-Path $RepoRoot "backend\pyproject.toml"
$SpecFile = Join-Path $RepoRoot "desktop\paper_translator.spec"
$IssFile = Join-Path $RepoRoot "desktop\installer.iss"
$DistDir = Join-Path $RepoRoot "dist"
$PyInstallerDistRoot = Join-Path $DistDir "pyinstaller"
$PyInstallerWorkRoot = Join-Path $RepoRoot "build\pyinstaller"
$FrozenAppDir = Join-Path $PyInstallerDistRoot "PaperTranslator"
$FrozenExe = Join-Path $FrozenAppDir "PaperTranslator.exe"

function Test-SafeFile {
    param([string]$PathToCheck)
    if ([string]::IsNullOrWhiteSpace($PathToCheck)) { return $false }
    try {
        return (Test-Path -LiteralPath $PathToCheck -PathType Leaf -ErrorAction SilentlyContinue)
    } catch {
        return $false
    }
}

function Resolve-AppVersion {
    param([string]$ExplicitVersion)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitVersion)) {
        return $ExplicitVersion.Trim().TrimStart("v", "V")
    }
    if (Test-SafeFile $PyprojectPath) {
        $Content = Get-Content -LiteralPath $PyprojectPath -Raw -Encoding UTF8
        if ($Content -match '(?m)^\s*version\s*=\s*"([^"]+)"') {
            return $Matches[1].Trim()
        }
    }
    return "2.0.0"
}

function Find-IsccExe {
    param([string]$ExplicitPath)
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        if (Test-SafeFile $ExplicitPath) { return (Resolve-Path -LiteralPath $ExplicitPath).Path }
        [Console]::Error.WriteLine("[FAIL] Specified -IsccPath does not exist: $ExplicitPath")
        exit 2
    }
    if (-not [string]::IsNullOrWhiteSpace($env:ISCC_EXE) -and (Test-SafeFile $env:ISCC_EXE)) {
        return (Resolve-Path -LiteralPath $env:ISCC_EXE).Path
    }
    foreach ($CmdName in @("iscc.exe", "iscc")) {
        $Cmd = Get-Command $CmdName -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($null -ne $Cmd -and (Test-SafeFile $Cmd.Source)) {
            return $Cmd.Source
        }
    }
    $Candidates = New-Object System.Collections.Generic.List[string]
    $ProgFilesX86 = ${env:ProgramFiles(x86)}
    if (-not [string]::IsNullOrWhiteSpace($ProgFilesX86)) {
        $Candidates.Add((Join-Path $ProgFilesX86 "Inno Setup 6\ISCC.exe"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
        $Candidates.Add((Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"))
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $Candidates.Add((Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"))
    }
    foreach ($Cand in $Candidates) {
        if (Test-SafeFile $Cand) { return $Cand }
    }
    return $null
}

$ResolvedVersion = Resolve-AppVersion -ExplicitVersion $AppVersion
if ($ResolvedVersion -notmatch '^[0-9A-Za-z._-]+$') {
    [Console]::Error.WriteLine("[FAIL] Invalid AppVersion (must be ASCII): $ResolvedVersion")
    exit 2
}

Write-Host "=== PaperTranslator v2 Windows Executable & Installer Build ==="
Write-Host "[INFO] Workspace : $RepoRoot"
Write-Host "[INFO] Version   : $ResolvedVersion"

# ------------------------------------------------------------------
# Step 1/4: Frontend production bundle
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 1/4] Frontend Bundle"
if ($SkipFrontend -and (Test-SafeFile $FrontendDistIndex)) {
    Write-Host "[OK] Using existing frontend bundle: $FrontendDistIndex"
} else {
    & $FrontendBuilder
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("[FAIL] Frontend build failed with exit code $LASTEXITCODE")
        exit $LASTEXITCODE
    }
    if (-not (Test-SafeFile $FrontendDistIndex)) {
        [Console]::Error.WriteLine("[FAIL] frontend\dist\index.html missing after build.")
        exit 2
    }
    Write-Host "[OK] Frontend bundle ready: $FrontendDistIndex"
}

# ------------------------------------------------------------------
# Step 2/4: PyInstaller --onedir build inside isolated Python env
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 2/4] PyInstaller --onedir Build"
if (-not (Test-SafeFile $SpecFile)) {
    [Console]::Error.WriteLine("[FAIL] Missing PyInstaller spec file: $SpecFile")
    exit 2
}

$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $PyVerOut = & $PythonLauncher -m PyInstaller --version 2>&1
    $PyVerCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEap
}
if ($PyVerCode -ne 0) {
    [Console]::Error.WriteLine("[FAIL] PyInstaller is not installed in the isolated Python environment.")
    [Console]::Error.WriteLine("[INFO] Install build extra into isolated env: .\scripts\run_python.ps1 -m pip install -e `".\backend[build]`"")
    exit 2
}
$PyInstallerVer = ($PyVerOut | Select-Object -Last 1).ToString().Trim()
Write-Host "[INFO] Using PyInstaller $PyInstallerVer (isolated env)"

New-Item -ItemType Directory -Path $PyInstallerDistRoot -Force | Out-Null
New-Item -ItemType Directory -Path $PyInstallerWorkRoot -Force | Out-Null

$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $PythonLauncher -m PyInstaller --clean --noconfirm --distpath $PyInstallerDistRoot --workpath $PyInstallerWorkRoot $SpecFile
    $BuildCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEap
}
if ($BuildCode -ne 0) {
    [Console]::Error.WriteLine("[FAIL] PyInstaller build failed with exit code $BuildCode")
    exit $BuildCode
}
if (-not (Test-SafeFile $FrozenExe)) {
    [Console]::Error.WriteLine("[FAIL] Expected frozen executable missing: $FrozenExe")
    exit 2
}
$BundleFiles = Get-ChildItem -LiteralPath $FrozenAppDir -Recurse -File
$BundleSizeMb = [Math]::Round((($BundleFiles | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "[OK] Built frozen bundle: $FrozenExe ($($BundleFiles.Count) files, $BundleSizeMb MB)"

# ------------------------------------------------------------------
# Step 3/4: Real frozen executable smoke check (--check)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 3/4] Frozen Executable Smoke Check (--check)"
if ($SkipSmokeCheck) {
    Write-Host "[INFO] Skipping smoke check (-SkipSmokeCheck)."
} else {
    $TempDataDir = Join-Path ([System.IO.Path]::GetTempPath()) ("pt_v2_build_smoke_" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $TempDataDir -Force | Out-Null

    $SnapshotBefore = @{}
    foreach ($F in (Get-ChildItem -LiteralPath $FrozenAppDir -Recurse -File)) {
        $SnapshotBefore[$F.FullName] = "$($F.Length)|$($F.LastWriteTimeUtc.Ticks)"
    }

    try {
        # Use .NET Process with redirected streams so Windows GUI-subsystem EXE executes
        # synchronously and returns exact ExitCode + stdout/stderr reliably.
        $Psi = New-Object System.Diagnostics.ProcessStartInfo
        $Psi.FileName = $FrozenExe
        $Psi.Arguments = "--check --port 0"
        $Psi.WorkingDirectory = $FrozenAppDir
        $Psi.UseShellExecute = $false
        $Psi.RedirectStandardOutput = $true
        $Psi.RedirectStandardError = $true
        $Psi.CreateNoWindow = $true
        $Psi.EnvironmentVariables["PAPER_TRANSLATOR_DATA_DIR"] = $TempDataDir

        $Proc = New-Object System.Diagnostics.Process
        $Proc.StartInfo = $Psi
        [void]$Proc.Start()

        $StdOutTask = $Proc.StandardOutput.ReadToEndAsync()
        $StdErrTask = $Proc.StandardError.ReadToEndAsync()
        if (-not $Proc.WaitForExit(60000)) {
            try { $Proc.Kill() } catch {}
            [Console]::Error.WriteLine("[FAIL] Frozen --check timed out after 60s.")
            exit 3
        }
        $StdOut = $StdOutTask.GetAwaiter().GetResult()
        $StdErr = $StdErrTask.GetAwaiter().GetResult()
        $CheckExit = $Proc.ExitCode
        $Proc.Dispose()

        if (-not [string]::IsNullOrWhiteSpace($StdOut)) {
            foreach ($Line in ($StdOut -split "`r?`n")) {
                if ($Line.Trim().Length -gt 0) { Write-Host "  $Line" }
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($StdErr)) {
            foreach ($Line in ($StdErr -split "`r?`n")) {
                if ($Line.Trim().Length -gt 0) { [Console]::Error.WriteLine("  [stderr] $Line") }
            }
        }
        if ($CheckExit -ne 0) {
            [Console]::Error.WriteLine("[FAIL] Frozen PaperTranslator.exe --check exited with code $CheckExit")
            exit $CheckExit
        }

        # Verify ZERO files were written or mutated inside the frozen app directory
        $SnapshotAfter = @{}
        foreach ($F in (Get-ChildItem -LiteralPath $FrozenAppDir -Recurse -File)) {
            $SnapshotAfter[$F.FullName] = "$($F.Length)|$($F.LastWriteTimeUtc.Ticks)"
        }
        $BundleDiff = @()
        foreach ($K in $SnapshotAfter.Keys) {
            if (-not $SnapshotBefore.ContainsKey($K) -or $SnapshotBefore[$K] -ne $SnapshotAfter[$K]) {
                $BundleDiff += $K
            }
        }
        if ($BundleDiff.Count -gt 0) {
            [Console]::Error.WriteLine("[FAIL] Frozen --check wrote inside install directory: $($BundleDiff -join ', ')")
            exit 3
        }
        Write-Host "[OK] Frozen --check passed (exit 0) with zero writes inside bundle directory."
    } finally {
        if (Test-Path -LiteralPath $TempDataDir) {
            Remove-Item -LiteralPath $TempDataDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# ------------------------------------------------------------------
# Step 4/4: Inno Setup 6 single-file Windows installer (optional locally)
# ------------------------------------------------------------------
Write-Host ""
Write-Host "[Step 4/4] Inno Setup 6 Single-File Windows Installer"
$ExpectedSetupExe = Join-Path $DistDir ("PaperTranslator-" + $ResolvedVersion + "-Setup.exe")
if ($SkipInstaller) {
    Write-Host "[INFO] Skipping Inno Setup installer compilation (-SkipInstaller)."
    Write-Host "[OK] Frozen app ready for local testing: $FrozenExe"
    exit 0
}

$FoundIscc = Find-IsccExe -ExplicitPath $IsccPath
if ([string]::IsNullOrWhiteSpace($FoundIscc)) {
    Write-Host "[INFO] Inno Setup 6 (ISCC.exe) was not found locally."
    Write-Host "[OK]   Frozen desktop app is READY for immediate local testing:"
    Write-Host "         $FrozenExe"
    Write-Host "[INFO] To also compile the single-file installer ($ExpectedSetupExe):"
    Write-Host "         - Locally : install Inno Setup 6 (https://jrsoftware.org/isinfo.php) and re-run .\scripts\build_exe.ps1"
    Write-Host "         - Via CI  : push a release tag (e.g. v$ResolvedVersion) to trigger .github/workflows/release.yml"
    exit 0
}

if (-not (Test-SafeFile $IssFile)) {
    [Console]::Error.WriteLine("[FAIL] Missing Inno Setup script: $IssFile")
    exit 2
}

Write-Host "[INFO] Compiling installer with ISCC.exe: $FoundIscc"
$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $FoundIscc "/DAppVersion=$ResolvedVersion" "/DSourceDistDir=$FrozenAppDir" "/DOutputDir=$DistDir" $IssFile
    $IsccCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEap
}
if ($IsccCode -ne 0) {
    [Console]::Error.WriteLine("[FAIL] Inno Setup compilation failed with exit code $IsccCode")
    exit $IsccCode
}
if (-not (Test-SafeFile $ExpectedSetupExe)) {
    [Console]::Error.WriteLine("[FAIL] Expected installer missing after ISCC build: $ExpectedSetupExe")
    exit 2
}

$SetupSizeMb = [Math]::Round(((Get-Item -LiteralPath $ExpectedSetupExe).Length / 1MB), 1)
$SetupHash = (Get-FileHash -LiteralPath $ExpectedSetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
Write-Host "[OK] Single-file Windows installer built: $ExpectedSetupExe ($SetupSizeMb MB)"
Write-Host "[OK] SHA-256: $SetupHash"
exit 0
