# Mixed-precision INT8 check on the target laptop (ADR-0010), after run_laptop_benchmark.ps1.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_laptop_mixed.ps1
#
# Builds the two "stemhead" INT8 models from the existing 300-image calibration set, then runs
# configs\bench_cpu_mixed.yaml (about 2.5 hours) and packs the result into
# results\laptop\send_me_mixed.zip. On AC power; finished steps are skipped when run again.
#
#   -SpeedOnly   timing only, no COCO evaluation (about 1 hour)
#
# Before measuring, the script waits until other programs leave the CPU idle (below 10 %).

param([switch]$SpeedOnly)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force results\laptop | Out-Null
Start-Transcript -Path results\laptop\run_mixed.log -Append | Out-Null

function Fail([string]$text) {
    Write-Host "DURDU: $text" -ForegroundColor Red
    Stop-Transcript | Out-Null
    exit 1
}
function Run([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$exe $($arguments -join ' ') (exit $LASTEXITCODE)" }
}

$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -eq 1) { Fail "Laptop prizde gorunmuyor." }
if (-not (Test-Path data\calib\calib_300_seed42\calib.json)) {
    Fail "Kalibrasyon seti yok; once scripts\run_laptop_benchmark.ps1 calistirilmali."
}
Run uv @("sync", "--extra", "cpu")

Write-Host "`n=== 1/4 Karma hassasiyetli INT8 modelleri ===" -ForegroundColor Cyan
foreach ($m in "yolo26n_end2end_640", "yolo26n_raw_640") {
    if (-not (Test-Path "models\local\${m}_int8_u8s8_pc_minmax_300_mp-stemhead.onnx")) {
        Run uv @("run", "python", "scripts\quantize.py", "--model", "models\$m.onnx",
                 "--calib", "data\calib\calib_300_seed42", "--per-channel", "--recipe", "stemhead")
    }
}

Write-Host "`n=== 2/4 Bilgisayar bos mu? ===" -ForegroundColor Cyan
$check = "from edgevision.bench.load import LoadMeter`nimport time`nwith LoadMeter() as m: time.sleep(15)`nprint(m.other_load)"
$idle = $false
foreach ($try in 1..8) {
    $load = [double](uv run python -c $check)
    Write-Host ("Diger programlarin islemci kullanimi: {0:P0}" -f $load)
    if ($load -le 0.10) { $idle = $true; break }
    Write-Host "Bilgisayar mesgul; acik programlari kapat. 1 dakika sonra tekrar bakiliyor..."
    Start-Sleep -Seconds 60
}
if (-not $idle) { Fail "Bilgisayar 10 dakika boyunca bos kalmadi; olcum gecersiz olur. Gorev Yoneticisi'nde islemciyi kullanan programa bak." }

$label = "Benchmark + COCO dogrulugu (yaklasik 2,5 saat)"
$extra = @()
if ($SpeedOnly) { $label = "Sadece hiz olcumu (yaklasik 1 saat)"; $extra = @("--no-accuracy") }
Write-Host "`n=== 3/4 $label ===" -ForegroundColor Cyan
Write-Host "Bu sirada bilgisayari kullanma; kapagi kapatma. 'BUSY' yazan satirlar gecersizdir."
Run uv (@("run", "edgevision", "bench", "--plan", "configs\bench_cpu_mixed.yaml") + $extra)

Write-Host "`n=== 4/4 Gonderilecek dosya ===" -ForegroundColor Cyan
$latest = Get-ChildItem results\bench -Directory -Filter "*_cpu-mixed" | Sort-Object Name | Select-Object -Last 1
$bundle = "results\laptop\send_me_mixed"
Remove-Item -Recurse -Force $bundle -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $bundle | Out-Null
Copy-Item -Recurse $latest.FullName $bundle
Copy-Item results\laptop\run_mixed.log $bundle -ErrorAction SilentlyContinue
Compress-Archive -Path "$bundle\*" -DestinationPath results\laptop\send_me_mixed.zip -Force
Write-Host "`nBITTI. Claude'a su dosyayi gonder: $((Resolve-Path results\laptop\send_me_mixed.zip).Path)" -ForegroundColor Green
Stop-Transcript | Out-Null
