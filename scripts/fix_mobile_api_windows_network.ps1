# Run this in Windows PowerShell as Administrator.
# Fixes LAN/hotspot access from phone -> Windows IP:8008 -> WSL geometry-aware API.

param(
    [int]$Port = 8008,
    [string]$RuleName = "NAP Geometry API 8008"
)

$ErrorActionPreference = "Stop"

function Assert-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($id)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Please run this PowerShell window as Administrator."
    }
}

Assert-Admin

Write-Host "== NAP Geometry API Windows Network Fix ==" -ForegroundColor Cyan
Write-Host "Port: $Port"

# Find the WSL VM IP from inside WSL if available; otherwise ask user to edit.
$wslIp = (wsl.exe -d kali-linux -- bash -lc "hostname -I | awk '{print `$1}'" 2>$null).Trim()
if (-not $wslIp) {
    $wslIp = (wsl.exe -- bash -lc "hostname -I | awk '{print `$1}'" 2>$null).Trim()
}
if (-not $wslIp) {
    throw "Could not detect WSL IP. Run 'hostname -I' in WSL and manually set `$wslIp in this script."
}
Write-Host "Detected WSL IP: $wslIp"

# Pick active Wi-Fi IPv4 for display.
$wifiIp = Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias "Wi-Fi" -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "169.254*" } |
    Select-Object -First 1 -ExpandProperty IPAddress
if ($wifiIp) {
    Write-Host "Detected Windows Wi-Fi IP: $wifiIp"
} else {
    Write-Warning "Could not detect Wi-Fi IPv4. Check with ipconfig."
}

# Set active profile(s) to Private so inbound local testing is not blocked by Public profile hardening.
Get-NetConnectionProfile | ForEach-Object {
    if ($_.NetworkCategory -ne "Private") {
        Write-Host "Setting network profile '$($_.Name)' / '$($_.InterfaceAlias)' to Private"
        Set-NetConnectionProfile -InterfaceIndex $_.InterfaceIndex -NetworkCategory Private
    }
}

# Ensure IP Helper is running for netsh portproxy.
Set-Service iphlpsvc -StartupType Automatic
Start-Service iphlpsvc

# Recreate portproxy.
Write-Host "Recreating portproxy 0.0.0.0:${Port} -> ${wslIp}:${Port}"
netsh interface portproxy delete v4tov4 listenaddress=0.0.0.0 listenport=$Port 2>$null | Out-Null
netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=$Port connectaddress=$wslIp connectport=$Port | Out-Null

# Remove stale firewall rule(s), then create a broad inbound allow for prototype testing.
Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule \
    -DisplayName $RuleName \
    -Direction Inbound \
    -Action Allow \
    -Protocol TCP \
    -LocalPort $Port \
    -Profile Any \
    -EdgeTraversalPolicy Allow | Out-Null

Write-Host ""
Write-Host "Portproxy rules:" -ForegroundColor Yellow
netsh interface portproxy show v4tov4

Write-Host ""
Write-Host "Listeners on port ${Port}:" -ForegroundColor Yellow
Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object LocalAddress,LocalPort,OwningProcess | Format-Table -AutoSize

Write-Host ""
Write-Host "Local Windows test:" -ForegroundColor Yellow
try {
    Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5 | Select-Object -ExpandProperty Content
} catch {
    Write-Warning "Windows localhost test failed. Make sure the WSL API is running. Error: $($_.Exception.Message)"
}

Write-Host ""
if ($wifiIp) {
    Write-Host "Now test from PHONE browser:" -ForegroundColor Green
    Write-Host "  http://$wifiIp`:$Port/health"
    Write-Host "Then use this API URL in the app:"
    Write-Host "  http://$wifiIp`:$Port"
} else {
    Write-Host "Now check Windows IP with ipconfig, then test from PHONE browser: http://<windows-ip>:$Port/health" -ForegroundColor Green
}

Write-Host ""
Write-Host "If phone still cannot open /health while connected to the phone hotspot, the hotspot host likely blocks access to clients. Test using another Wi-Fi/router or USB ADB reverse." -ForegroundColor Magenta
