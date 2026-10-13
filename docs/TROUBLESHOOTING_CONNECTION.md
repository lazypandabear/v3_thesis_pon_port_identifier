

```bash
$ports = @(8008,8010,8011,8765)
$wslIp = (wsl.exe hostname -I).Trim().Split()[0]

Write-Host "Detected WSL IP: $wslIp"

foreach ($p in $ports) {
    netsh interface portproxy delete v4tov4 listenport=$p listenaddress=0.0.0.0 | Out-Null
    netsh interface portproxy delete v4tov4 listenport=$p listenaddress=192.168.50.121 | Out-Null
    netsh interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=$p connectaddress=$wslIp connectport=$p
}

Restart-Service iphlpsvc

foreach ($p in $ports) {
    New-NetFirewallRule `
        -DisplayName "WSL Port $p" `
        -Direction Inbound `
        -Action Allow `
        -Protocol TCP `
        -LocalPort $p `
        -Profile Private `
        -RemoteAddress LocalSubnet `
        -ErrorAction SilentlyContinue
}

netsh interface portproxy show all
netstat -ano -p tcp | findstr ":8008 :8010 :8011 :8765"
```

VERIFYING CONNECTION
```bash
Test-NetConnection 192.168.50.121 -Port 8008
Test-NetConnection 192.168.50.121 -Port 8010
Test-NetConnection 192.168.50.121 -Port 8011
```
