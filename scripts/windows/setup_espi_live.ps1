[CmdletBinding()]
param(
    [string[]]$AppArguments = @()
)

# Preflight and launcher for the maintained ESPI application.
#
# Python: the app needs Python 3.12 x64, the newest Python with a Windows
# PySpin wheel (FLIR Spinnaker SDK 4.4). When it is missing, this script
# installs it by itself for the current user (no administrator rights): first
# with winget, then with the python.org installer, checked against its SHA-256.
# Only when both fail does it ask the user to install Python by hand.
#
# Packages and the SDK: it installs the versions pinned in requirements.txt and
# the bundled PySpin wheel, and launches the FLIR SDK installer, only after a
# yes/no answer. It launches the application only when a fresh run finds every
# dependency healthy.

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$srcPath = Join-Path $repoRoot 'src'
$appPath = Join-Path $srcPath 'espi_live\__main__.py'
$requirementsPath = Join-Path $repoRoot 'requirements.txt'
$sdkFolder = Join-Path $repoRoot 'third_party\spinnaker-4.4'
$wheelPattern = 'spinnaker_python-*-cp312-cp312-win_amd64.whl'
$sdkInstaller = Join-Path $PSScriptRoot 'install_spinnaker_sdk.bat'

# The Python the app runs on. python.org's last Python 3.12 Windows installer
# is 3.12.10; later 3.12 releases ship as source only.
$pythonVersion = '3.12'
$pythonFolder = 'Python312'
$pythonInstallerUrl = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
$pythonInstallerSha256 = '67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb'
$pythonDownloadPage = 'https://www.python.org/downloads/release/python-31210/'

# Module that must import for each package (PySpin comes from the FLIR wheel,
# the others from requirements.txt).
$moduleChecks = [ordered]@{
    'opencv-python'         = 'cv2'
    'numpy'                 = 'numpy'
    'PySide6'               = 'PySide6.QtWidgets'
    'cv2_enumerate_cameras' = 'cv2_enumerate_cameras'
    'pylablib-lightweight'  = 'pylablib.devices.NI'
    'nidaqmx'               = 'nidaqmx'
    'PySpin'                = 'PySpin'
}

function Write-Status {
    # Print one setup message.
    param([string]$Message)
    Write-Host "[ESPI setup] $Message"
}

function Confirm-Action {
    # Ask a yes/no question; only "y" or "yes" counts as yes.
    param([string]$Question)
    $answer = Read-Host "$Question [y/N]"
    return $answer -match '^(y|yes)$'
}

function Invoke-Native {
    # Run a program and return its standard output lines, or $null when it
    # could not start or exited with an error. Its error output is discarded.
    param(
        [string]$Command,
        [string[]]$Arguments
    )
    # A failing program is an expected answer here, so keep PowerShell from
    # turning its error output into a terminating error.
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = & $Command @Arguments 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return @($output)
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $previousErrorAction
    }
}

function Test-Python {
    # True when the interpreter is Python 3.12 and 64-bit.
    param(
        [string]$Command,
        [string[]]$Prefix = @()
    )
    $answer = Invoke-Native $Command ($Prefix + @('-c', 'import sys; print(sys.version_info[0], sys.version_info[1], sys.maxsize > 2**32)'))
    if (-not $answer) { return $false }
    return (($answer -join ' ').Trim() -eq ($pythonVersion.Replace('.', ' ') + ' True'))
}

function Get-PyLauncher {
    # The Python launcher (py.exe), also when it was installed during this
    # run and is not on PATH yet; $null when there is none.
    $command = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($command) { return $command.Source }
    foreach ($candidate in @(
            (Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher\py.exe'),
            (Join-Path $env:windir 'py.exe'))) {
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

function Find-Python {
    # Find a Python 3.12 x64 interpreter: the usual install folders first
    # (including a PySpin folder next to it), then the Python launcher.
    # Returns @{ Command; Prefix } or $null.
    $candidates = @(
        (Join-Path $env:SystemDrive "$pythonFolder\PySpin\python.exe"),
        (Join-Path $env:SystemDrive "$pythonFolder\python.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Python\$pythonFolder\python.exe"),
        (Join-Path $env:ProgramFiles "$pythonFolder\python.exe")
    )
    foreach ($candidate in $candidates) {
        if ((Test-Path $candidate) -and (Test-Python $candidate)) {
            return @{ Command = $candidate; Prefix = @() }
        }
    }
    $launcher = Get-PyLauncher
    if ($launcher) {
        # "-3.12-64" for the classic launcher; "-3.12" for the newer Python
        # install manager. Test-Python still checks that it is 64-bit.
        foreach ($tag in @("-$pythonVersion-64", "-$pythonVersion")) {
            if (Test-Python $launcher @($tag)) {
                return @{ Command = $launcher; Prefix = @($tag) }
            }
        }
    }
    return $null
}

function Show-InstalledPythons {
    # Report which Pythons this PC has, so a wrong version is easy to spot.
    $launcher = Get-PyLauncher
    $listed = if ($launcher) { Invoke-Native $launcher @('-0p') } else { $null }
    if ($listed) {
        Write-Status 'Pythons installed on this PC:'
        foreach ($line in $listed) { Write-Status "  $line" }
        return
    }
    $onPath = Get-Command python.exe -ErrorAction SilentlyContinue
    $version = if ($onPath) { Invoke-Native $onPath.Source @('--version') } else { $null }
    if ($version) {
        Write-Status "Python on PATH: $($version -join ' ') ($($onPath.Source))"
    } else {
        Write-Status 'No Python installation was found.'
    }
}

function Install-PythonWithWinget {
    # Install Python 3.12 x64 for this user with winget. True on success.
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        Write-Status 'winget is not available on this PC.'
        return $false
    }
    Write-Status "Installing Python $pythonVersion x64 with winget (this can take a few minutes)..."
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $winget.Source install --id "Python.Python.$pythonVersion" --exact --source winget --scope user --silent --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Host
        $ok = ($LASTEXITCODE -eq 0)
    } catch {
        Write-Status "winget failed: $($_.Exception.Message)"
        $ok = $false
    } finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if (-not $ok) { Write-Status "winget did not install Python (exit code $LASTEXITCODE)." }
    return $ok
}

function Install-PythonFromPythonOrg {
    # Download the python.org installer, check its SHA-256 and install Python
    # for this user without any prompts. True on success.
    $installer = Join-Path $env:TEMP 'espi-python-installer-amd64.exe'
    try {
        Write-Status "Downloading $pythonInstallerUrl ..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        $previousProgress = $ProgressPreference
        $ProgressPreference = 'SilentlyContinue'  # the progress bar makes Windows PowerShell's download very slow
        try {
            Invoke-WebRequest -Uri $pythonInstallerUrl -OutFile $installer -UseBasicParsing
        } finally {
            $ProgressPreference = $previousProgress
        }
        $hash = (Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash
        if ($hash -ne $pythonInstallerSha256) {
            Write-Status "The downloaded installer's SHA-256 ($hash) is not the expected one; it was not run."
            return $false
        }
        Write-Status "Installing Python $pythonVersion x64 for this user (no administrator rights needed)..."
        $process = Start-Process -FilePath $installer -Wait -PassThru -ArgumentList @(
            '/quiet', 'InstallAllUsers=0', 'PrependPath=0', 'Include_launcher=1',
            'InstallLauncherAllUsers=0', 'Include_test=0', 'Shortcuts=0')
        # 3010: installed; Windows wants a restart to finish something else.
        if ($process.ExitCode -notin @(0, 3010)) {
            Write-Status "The Python installer failed (exit code $($process.ExitCode))."
            return $false
        }
        return $true
    } catch {
        Write-Status "Could not install Python from python.org: $($_.Exception.Message)"
        return $false
    } finally {
        Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue
    }
}

function Install-Python {
    # Install Python 3.12 x64 by itself (winget, then python.org) and return
    # the new interpreter as @{ Command; Prefix }, or $null when neither worked.
    foreach ($installer in @('Install-PythonWithWinget', 'Install-PythonFromPythonOrg')) {
        if (& $installer) {
            $found = Find-Python
            if ($found) { return $found }
            Write-Status "Python was installed, but Python $pythonVersion x64 still cannot be found."
        }
    }
    return $null
}

function Invoke-SelectedPython {
    # Run the chosen Python with the given arguments; the exit code is left
    # in $script:lastPythonExitCode.
    param(
        [string[]]$Arguments,
        [switch]$Quiet
    )

    # A failed import is the normal signal that a dependency is missing. Keep
    # PowerShell from converting Python's traceback into a terminating native
    # command error before the caller can inspect the process exit code.
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        if ($Quiet) {
            & $script:python.Command @($script:python.Prefix) @Arguments 1>$null 2>$null
        } else {
            & $script:python.Command @($script:python.Prefix) @Arguments
        }
        $script:lastPythonExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorAction
    }
}

function Get-PinnedPackages {
    # The name==version pins in requirements.txt that apply on Windows, as an
    # ordered name -> version table.
    $pins = [ordered]@{}
    foreach ($line in Get-Content -LiteralPath $requirementsPath) {
        $text = ($line -replace '#.*$', '').Trim()
        if ($text -notmatch '^([A-Za-z0-9_.\-]+)==([^\s;]+)\s*(?:;\s*(.*))?$') { continue }
        $name, $version, $marker = $Matches[1], $Matches[2], $Matches[3]
        if ($marker -and $marker -match 'platform_system\s*(==|!=)\s*"([^"]+)"') {
            $matchesWindows = ($Matches[2] -eq 'Windows')
            if (($Matches[1] -eq '==') -ne $matchesWindows) { continue }
        }
        $pins[$name] = $version
    }
    return $pins
}

function Get-WrongVersions {
    # Names of pinned packages that are missing or at another version.
    param($Pins)
    # One "name=version" line per package ("name=" when it is not installed),
    # names compared the way pip does (case, "-", "_" and "." alike). Only
    # single quotes: Windows PowerShell mangles double quotes in arguments.
    $code = @'
import sys, importlib.metadata as m; n = lambda s: s.lower().replace('_', '-').replace('.', '-'); d = {n(x.metadata['Name'] or ''): x.version for x in m.distributions()}; print('\n'.join(a + '=' + d.get(n(a), '') for a in sys.argv[1:]))
'@
    $answer = Invoke-Native $script:python.Command (@($script:python.Prefix) + @('-c', $code) + @($Pins.Keys))
    $wrong = [System.Collections.Generic.List[string]]::new()
    $installed = @{}
    foreach ($line in @($answer)) {
        $name, $version = ([string]$line).Split('=', 2)
        if ($name) { $installed[$name] = ([string]$version).Trim() }
    }
    foreach ($name in $Pins.Keys) {
        if ($installed[$name] -ne $Pins[$name]) {
            $have = if ($installed[$name]) { $installed[$name] } else { 'not installed' }
            Write-Status "  $name needs $($Pins[$name]) ($have)"
            $wrong.Add($name)
        }
    }
    return ,$wrong
}

if (-not (Test-Path $appPath)) {
    throw "The ESPI application was not found: $appPath"
}

$python = Find-Python
if (-not $python) {
    Write-Status "Python $pythonVersion x64 is required but was not found."
    Show-InstalledPythons
    $python = Install-Python
    if (-not $python) {
        Write-Status "Python $pythonVersion x64 could not be installed automatically."
        Write-Status "Install it yourself: open $pythonDownloadPage, download ""Windows installer (64-bit)"", run it, then run this helper again."
        try { Start-Process $pythonDownloadPage } catch { }
        exit 2
    }
    Write-Status "Python $pythonVersion x64 is installed."
}

Write-Status "Using Python: $($python.Command) $($python.Prefix -join ' ')"

$missing = [System.Collections.Generic.List[string]]::new()
foreach ($displayName in $moduleChecks.Keys) {
    $moduleName = $moduleChecks[$displayName]
    Invoke-SelectedPython -Arguments @('-c', "import $moduleName") -Quiet
    if ($lastPythonExitCode -ne 0) {
        $missing.Add($displayName)
    }
}

$pins = Get-PinnedPackages
$wrongVersions = Get-WrongVersions $pins
$packagesNeeded = ($wrongVersions.Count -gt 0) -or
    [bool]($missing | Where-Object { $_ -ne 'PySpin' })

if ($missing.Count -eq 0 -and -not $packagesNeeded) {
    Write-Status 'All dependencies are valid. Starting espi_live.'
    $env:PYTHONPATH = $srcPath
    Invoke-SelectedPython (@('-m', 'espi_live') + $AppArguments)
    exit $lastPythonExitCode
}

if ($missing.Count -gt 0) {
    Write-Status "Missing or unusable dependencies: $($missing -join ', ')"
}

if ($missing -contains 'PySpin') {
    if (-not (Test-Path $sdkInstaller)) {
        throw "The bundled Spinnaker SDK installer helper was not found: $sdkInstaller"
    }
    if (Confirm-Action 'PySpin needs the FLIR Spinnaker SDK 4.4. Launch the bundled SDK installer now?') {
        & $sdkInstaller
        Write-Status 'The SDK installer closed. Run this helper again so it can check PySpin and install the wheel.'
        exit 2
    }
}

if ($packagesNeeded) {
    if (Confirm-Action 'Install the package versions pinned in requirements.txt?') {
        Invoke-SelectedPython @('-m', 'ensurepip', '--upgrade') | Out-Host
        if ($lastPythonExitCode -ne 0) { throw 'Could not prepare pip.' }
        Invoke-SelectedPython @('-m', 'pip', 'install', '-r', $requirementsPath) | Out-Host
        if ($lastPythonExitCode -ne 0) { throw 'Package installation failed.' }
    }
}

if ($missing -contains 'PySpin') {
    $wheel = Get-ChildItem -Path $sdkFolder -Filter $wheelPattern -File -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if ($wheel) {
        if (Confirm-Action "Install the bundled PySpin wheel ($($wheel.Name)) now?") {
            Invoke-SelectedPython @('-m', 'pip', 'install', '--upgrade', $wheel.FullName) | Out-Host
            if ($lastPythonExitCode -ne 0) { throw 'PySpin wheel installation failed.' }
        }
    } else {
        Write-Status "PySpin wheel not found: $(Join-Path $sdkFolder $wheelPattern)"
    }
}

Write-Status 'Setup actions are complete. Run this helper again; it will launch the app only after every dependency check passes.'
exit 2
