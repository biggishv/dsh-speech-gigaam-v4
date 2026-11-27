#Requires -Version 5.1
<#
.SYNOPSIS
    Installs the local GigaAM-v4 speech-to-text runtime for the DeepSeek Harness plugin.

.DESCRIPTION
    Creates a Python virtual environment, installs PyTorch (CUDA 12.1 build by
    default) and the runtime dependencies, verifies the Python worker with
    --check, and downloads the ai-sage/GigaAM-v4 (revision rnnt) model.

    Nothing is written to the DSH profile, the registry, PATH, or system
    directories. Administrator rights are not required. Running the script
    again is safe: an existing virtual environment and an already downloaded
    model are reused.

.PARAMETER Cpu
    Install the CPU-only PyTorch build instead of the CUDA 12.1 build.

.PARAMETER VenvPath
    Virtual environment location.
    Default: %USERPROFILE%\.dsh\speech-to-text\gigaam-v4-venv

.PARAMETER ModelPath
    Model directory.
    Default: %USERPROFILE%\.dsh\speech-to-text\gigaam-v4-rnnt

.PARAMETER SkipModel
    Do not download the model; only prepare the runtime.

.PARAMETER Force
    Recreate the virtual environment. Also allows an unsupported Python version.

.PARAMETER Python
    Explicit Python interpreter (path or command) used to create the venv.

.EXAMPLE
    .\setup.ps1

.EXAMPLE
    .\setup.ps1 -Cpu

.EXAMPLE
    .\setup.ps1 -VenvPath D:\dsh\gigaam-venv -ModelPath D:\dsh\gigaam-model

.NOTES
    If script execution is disabled in this session, run:
        powershell -ExecutionPolicy Bypass -File .\setup.ps1
#>

[CmdletBinding()]
param(
    [switch]$Cpu,
    [string]$VenvPath,
    [string]$ModelPath,
    [switch]$SkipModel,
    [switch]$Force,
    [string]$Python
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$SupportedPython = @('3.10', '3.11', '3.12')

function Test-CommandAvailable {
    param(
        [Parameter(Mandatory = $true)][string]$Name
    )

    $command = Get-Command -Name $Name -ErrorAction SilentlyContinue
    return ($null -ne $command)
}

function Get-PythonVersion {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$Prefix
    )

    # Returns "3.12" when the interpreter runs, or $null otherwise.
    $argumentList = @()
    if ($Prefix) {
        foreach ($prefixArgument in $Prefix) {
            $argumentList += $prefixArgument
        }
    }
    # No double quotes inside the -c code: Windows PowerShell 5.1 drops them
    # when it builds the native command line, which would corrupt the snippet.
    $argumentList += @('-c', 'import sys; print(sys.version_info.major, sys.version_info.minor)')

    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'SilentlyContinue'
    $output = $null
    $exitCode = 1
    try {
        $output = & $Exe @argumentList 2>$null
        $exitCode = $LASTEXITCODE
    }
    catch {
        $exitCode = 1
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }

    if ($exitCode -ne 0) {
        return $null
    }

    $text = ($output | Out-String).Trim()
    if ($text -match '^(\d+)\s+(\d+)$') {
        return ($Matches[1] + '.' + $Matches[2])
    }
    return $null
}

function Get-DefaultPathRoot {
    # Same rule as lib/paths.js: $DSH_HOME wins over %USERPROFILE%\.dsh.
    if ($env:DSH_HOME) {
        return (Join-Path -Path $env:DSH_HOME -ChildPath 'speech-to-text')
    }
    $userProfile = $env:USERPROFILE
    if (-not $userProfile) {
        $userProfile = [Environment]::GetFolderPath('UserProfile')
    }
    if (-not $userProfile) {
        throw 'Cannot determine the user profile folder. Pass -VenvPath and -ModelPath explicitly.'
    }
    return (Join-Path -Path $userProfile -ChildPath '.dsh\speech-to-text')
}

# --- Target locations -------------------------------------------------------

if (-not $VenvPath -or -not $ModelPath) {
    $pathRoot = Get-DefaultPathRoot
}
else {
    $pathRoot = $null
}
if (-not $VenvPath) {
    $VenvPath = Join-Path -Path $pathRoot -ChildPath 'gigaam-v4-venv'
}
if (-not $ModelPath) {
    $ModelPath = Join-Path -Path $pathRoot -ChildPath 'gigaam-v4-rnnt'
}

Write-Host ("Runtime location: {0}" -f $VenvPath)
Write-Host ("Model location:   {0}" -f $ModelPath)

# --- Python discovery -------------------------------------------------------

Write-Host 'Locating Python 3.10-3.12...'

$candidates = New-Object System.Collections.ArrayList
if ($Python) {
    [void]$candidates.Add(@{ Exe = $Python; Prefix = @() })
}
else {
    if (Test-CommandAvailable -Name 'py') {
        [void]$candidates.Add(@{ Exe = 'py'; Prefix = @('-3.12') })
        [void]$candidates.Add(@{ Exe = 'py'; Prefix = @('-3') })
    }
    [void]$candidates.Add(@{ Exe = 'python'; Prefix = @() })
}

$selected = $null
foreach ($candidate in $candidates) {
    $foundVersion = $null
    if ($candidate['Prefix']) {
        $foundVersion = Get-PythonVersion -Exe $candidate['Exe'] -Prefix $candidate['Prefix']
    }
    else {
        $foundVersion = Get-PythonVersion -Exe $candidate['Exe']
    }
    if ($foundVersion) {
        $selected = @{
            Exe     = $candidate['Exe']
            Prefix  = $candidate['Prefix']
            Version = $foundVersion
        }
        break
    }
}

if (-not $selected) {
    if ($Python) {
        throw ("Cannot run the Python interpreter '{0}'. Pass a valid Python 3.10-3.12 executable with -Python." -f $Python)
    }
    throw 'No Python interpreter found. Install Python 3.12 from https://www.python.org/downloads/ (enable "Add python.exe to PATH"), then re-run this script or pass -Python <path>.'
}

$pythonExe = $selected['Exe']
$pythonPrefix = $selected['Prefix']
$pythonVersion = $selected['Version']
$pythonLabel = $pythonExe
if ($pythonPrefix) {
    $pythonLabel = $pythonExe + ' ' + ($pythonPrefix -join ' ')
}
Write-Host ("Using Python {0}: {1}" -f $pythonVersion, $pythonLabel)

if ($SupportedPython -notcontains $pythonVersion) {
    Write-Warning ("Python {0} is outside the supported range 3.10-3.12; the pinned PyTorch 2.5.1 wheels are not guaranteed for it." -f $pythonVersion)
    if (-not $Force) {
        throw ("Unsupported Python version {0}. Install Python 3.10-3.12, or pass -Force to continue anyway." -f $pythonVersion)
    }
}

# --- Virtual environment ----------------------------------------------------

$venvPython = Join-Path -Path $VenvPath -ChildPath 'Scripts\python.exe'

if ($Force -and (Test-Path -LiteralPath $VenvPath)) {
    $venvMarker = Join-Path -Path $VenvPath -ChildPath 'pyvenv.cfg'
    if (Test-Path -LiteralPath $venvMarker) {
        Write-Host ("Recreating virtual environment: {0}" -f $VenvPath)
        Remove-Item -LiteralPath $VenvPath -Recurse -Force
    }
    else {
        Write-Warning ("{0} exists but does not look like a virtual environment; leaving it in place." -f $VenvPath)
    }
}

if (Test-Path -LiteralPath $venvPython) {
    Write-Host ("Using existing virtual environment: {0}" -f $VenvPath)
}
else {
    Write-Host ("Creating virtual environment: {0}" -f $VenvPath)
    $venvArguments = @()
    foreach ($prefixArgument in $pythonPrefix) {
        $venvArguments += $prefixArgument
    }
    $venvArguments += @('-m', 'venv', $VenvPath)
    & $pythonExe @venvArguments
    $createExitCode = $LASTEXITCODE
    if ($createExitCode -ne 0) {
        throw ("Failed to create the virtual environment (exit code {0}): {1}" -f $createExitCode, $VenvPath)
    }
    if (-not (Test-Path -LiteralPath $venvPython)) {
        throw ("The virtual environment was created but '{0}' is missing. Check the Python installation." -f $venvPython)
    }
}

# --- pip --------------------------------------------------------------------

Write-Host 'Checking pip in the virtual environment...'
& $venvPython -m pip --version > $null
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'pip is missing from the virtual environment; bootstrapping it with ensurepip.'
    & $venvPython -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) {
        throw 'Failed to bootstrap pip in the virtual environment (ensurepip).'
    }
}

Write-Host 'Upgrading pip...'
& $venvPython -m pip install --upgrade --disable-pip-version-check pip
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Could not upgrade pip (no network?); continuing with the pip bundled in the virtual environment.'
}

# --- Dependencies -----------------------------------------------------------

if ($Cpu) {
    $requirementsFile = Join-Path -Path $PSScriptRoot -ChildPath 'requirements-cpu.txt'
    $torchBuild = 'CPU'
}
else {
    $requirementsFile = Join-Path -Path $PSScriptRoot -ChildPath 'requirements-cuda.txt'
    $torchBuild = 'CUDA 12.1'
}

if (-not (Test-Path -LiteralPath $requirementsFile)) {
    throw ("Requirements file not found: {0}" -f $requirementsFile)
}

Write-Host ("Installing Python dependencies ({0} PyTorch build)." -f $torchBuild)
Write-Host 'This downloads a few gigabytes and can take several minutes...'
& $venvPython -m pip install --disable-pip-version-check -r $requirementsFile
if ($LASTEXITCODE -ne 0) {
    throw ("Dependency installation failed (exit code {0}). Check the network connection or proxy settings, then re-run this script." -f $LASTEXITCODE)
}

# --- Runtime check ----------------------------------------------------------

$serverScript = Join-Path -Path $PSScriptRoot -ChildPath 'gigaam_server.py'
if (-not (Test-Path -LiteralPath $serverScript)) {
    throw ("Worker script not found: {0}" -f $serverScript)
}

Write-Host 'Verifying the runtime (gigaam_server.py --check)...'
& $venvPython $serverScript --check
if ($LASTEXITCODE -ne 0) {
    throw ("Runtime check failed (exit code {0}). Fix the error printed above (a missing NVIDIA driver or a broken package install is the usual cause), then re-run this script." -f $LASTEXITCODE)
}
Write-Host 'Runtime check passed.' -ForegroundColor Green

# --- Model ------------------------------------------------------------------

$modelFile = Join-Path -Path $ModelPath -ChildPath 'model.safetensors'
$modelSummary = $ModelPath

if ($SkipModel) {
    $modelSummary = 'skipped (-SkipModel)'
    Write-Host 'Skipping the model download (-SkipModel).'
}
elseif (Test-Path -LiteralPath $modelFile) {
    Write-Host ("Model already present, skipping: {0}" -f $ModelPath)
}
else {
    Write-Host ("Downloading ai-sage/GigaAM-v4 (revision rnnt) to {0} ..." -f $ModelPath)
    & $venvPython $serverScript --download $ModelPath
    if ($LASTEXITCODE -ne 0) {
        throw ("Model download failed (exit code {0}). Check the network connection or proxy settings, then re-run this script." -f $LASTEXITCODE)
    }
    if (-not (Test-Path -LiteralPath $modelFile)) {
        throw ("The download finished but '{0}' was not found. Check the model folder and re-run this script." -f $modelFile)
    }
}

# --- Summary ----------------------------------------------------------------

Write-Host ''
Write-Host 'GigaAM-v4 local speech-to-text runtime is ready.' -ForegroundColor Green
Write-Host ''
Write-Host ("  venv   : {0}" -f $VenvPath)
Write-Host ("  model  : {0}" -f $modelSummary)
Write-Host ("  python : {0} ({1})" -f $pythonLabel, $pythonVersion)
Write-Host ''
Write-Host 'Next steps:' -ForegroundColor Cyan
Write-Host '  1. Install this plugin bundle into DeepSeek Harness, for example:'
Write-Host '       dsh plugin --profile desktop add link:<absolute-path-to-this-folder>'
Write-Host '     (or install the published npm package once it is available).'
Write-Host '  2. Enable the official bundle @deepseek-ai/dsh-experimental-voice-input-bundle in DSH.'
Write-Host '  3. Open Settings -> Voice input and select the "GigaAM-v4 RNN-T (local GPU)" provider.'
Write-Host ''
Write-Host 'Note: if DSH sandboxes file access, set hfCache and workDir in the provider settings' -ForegroundColor Yellow
Write-Host '      to a folder inside your project (for example <project>\.dsh-gigaam).' -ForegroundColor Yellow
