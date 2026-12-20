# AzizVision demo sahnesini dizustunde acar: demo/ klasorunu yalniz bu bilgisayardan (127.0.0.1) sunar
# ve tarayicida acar. Kamera izni icin sayfa http://localhost uzerinden acilmali (dosya olarak degil).
# Kullanim:  powershell -ExecutionPolicy Bypass -File demo\sahne_ac.ps1      Kapatmak: bu pencerede Ctrl+C
$klasor = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py) { $py = (Get-Command py -ErrorAction SilentlyContinue).Source }
if (-not $py) { Write-Host "Python bulunamadi."; exit 1 }
Start-Process "http://localhost:8090/sahne.html"
& $py -m http.server 8090 --bind 127.0.0.1 --directory $klasor
