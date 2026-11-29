# Launch the FLIR Spinnaker SDK 4.4 installer kept in third_party\spinnaker-4.4
# (a clone of the private espi-live-sdk repository). Teledyne ships it as a
# SpinnakerSDK_FULL_<version>_x64 .exe, or as a .zip holding that .exe; either
# works. The installer asks for administrator rights.

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$sdkFolder = Join-Path $repoRoot 'third_party\spinnaker-4.4'

$found = Get-ChildItem -Path $sdkFolder -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like 'SpinnakerSDK_FULL_*_x64*' -and $_.Extension -in @('.exe', '.zip') } |
    Sort-Object Name | Select-Object -Last 1
if (-not $found) {
    Write-Host "[ERROR] No Spinnaker SDK 4.4 Windows installer (SpinnakerSDK_FULL_*_x64.exe or .zip) in $sdkFolder"
    exit 1
}

$installer = $found.FullName
if ($found.Extension -eq '.zip') {
    $dest = Join-Path $env:TEMP 'SpinnakerSDKInstaller'
    Write-Host "[INFO] Extracting $installer to $dest ..."
    if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
    New-Item -ItemType Directory -Path $dest | Out-Null
    Expand-Archive -Path $installer -DestinationPath $dest -Force
    $inner = Get-ChildItem -Path $dest -Recurse -File -Filter 'SpinnakerSDK_FULL_*_x64*.exe' | Select-Object -First 1
    if (-not $inner) {
        Write-Host "[ERROR] The zip holds no SpinnakerSDK_FULL_*_x64*.exe: $installer"
        exit 1
    }
    $installer = $inner.FullName
}

Write-Host "[INFO] Launching $installer ..."
try {
    $process = Start-Process -FilePath $installer -Verb RunAs -Wait -PassThru
} catch {
    Write-Host "[ERROR] The installer did not start (administrator rights refused?): $($_.Exception.Message)"
    exit 1
}
if ($process.ExitCode -ne 0) {
    Write-Host "[ERROR] Installer failed or was cancelled (exit code $($process.ExitCode))."
    exit 1
}
Write-Host '[SUCCESS] Spinnaker SDK installer finished.'
