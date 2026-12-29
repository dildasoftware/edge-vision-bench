# Official Sprint 5 run on the target Windows laptop (docs/benchmark-protocol.md), in one go.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_laptop_benchmark.ps1
#
# Run it from the repository root, on AC power, with other heavy programs closed. Every step
# checks its result and stops on the first problem; finished steps are skipped when the script
# is run again. A log goes to results\laptop\run.log and the files to send back are packed into
# results\laptop\send_me.zip.
#
# Options: -SkipThreads (no thread sweep, saves about 40 minutes), -QuickOnly (dry run only).

param(
    [switch]$SkipThreads,
    [switch]$QuickOnly
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force results\laptop | Out-Null
Start-Transcript -Path results\laptop\run.log -Append | Out-Null

function Step([string]$text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Fail([string]$text) {
    Write-Host "DURDU: $text" -ForegroundColor Red
    Stop-Transcript | Out-Null
    exit 1
}
function Run([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Fail "$exe $($arguments -join ' ') (exit $LASTEXITCODE)" }
}

Step "0/8 Kontroller"
foreach ($tool in "git", "uv") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Fail "$tool bulunamadi. uv icin: powershell -c `"irm https://astral.sh/uv/install.ps1 | iex`""
    }
}
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -eq 1) {   # 1 = discharging (on battery)
    Fail "Laptop prizde gorunmuyor. Sarj aletini takip tekrar calistir."
}
$free = (Get-PSDrive (Get-Location).Drive.Name).Free / 1GB
if ($free -lt 6) { Fail ("Diskte {0:N1} GB bos yer var; en az 6 GB gerekli." -f $free) }
Write-Host ("Prizde, diskte {0:N1} GB bos." -f $free)

Step "1/8 Ortam (uv sync)"
Run uv @("sync", "--extra", "cpu")

Step "2/8 FP32 modelleri (export + dogrulama)"
$tools = ".venvs\tools\Scripts\python.exe"
if (-not (Test-Path $tools)) {
    Run uv @("venv", ".venvs\tools", "--python", "3.12")
    Run uv @("pip", "install", "--python", $tools, "-r", "scripts\requirements-tools.txt")
}
foreach ($m in "yolo26n_end2end_640.onnx", "yolo26n_raw_640.onnx") {
    if (-not (Test-Path "models\$m")) { Run $tools @("scripts\export_onnx.py", "--imgsz", "640"); break }
}
# The export rewrites models\manifest.json; the committed copy is the reference. Put it back and
# let verify-model compare the new .onnx files' SHA-256 with it (line endings do not matter).
git checkout -- models\manifest.json
if ($LASTEXITCODE -ne 0) { Fail "models\manifest.json geri alinamadi." }
foreach ($m in "yolo26n_end2end_640.onnx", "yolo26n_raw_640.onnx") {
    uv run edgevision verify-model "models\$m"
    if ($LASTEXITCODE -ne 0) {
        Fail "models\$m hash'i manifest ile eslesmiyor: Windows'ta export ayni byte'lari uretmiyor. Claude'a bildir (manifest'i elle degistirme)."
    }
}

Step "3/8 COCO val2017 + annotations (yaklasik 1 GB)"
New-Item -ItemType Directory -Force data\coco, data\downloads | Out-Null
$downloads = @{
    "val2017.zip" = "http://images.cocodataset.org/zips/val2017.zip"
    "annotations_trainval2017.zip" = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
}
foreach ($name in $downloads.Keys) {
    $zip = "data\downloads\$name"
    if (-not (Test-Path $zip)) {
        Write-Host "Indiriliyor: $name"
        Invoke-WebRequest -Uri $downloads[$name] -OutFile "$zip.part"
        Move-Item "$zip.part" $zip
    }
}
if (-not (Test-Path data\coco\val2017)) { Expand-Archive data\downloads\val2017.zip -DestinationPath data\coco }
if (-not (Test-Path data\coco\annotations\instances_val2017.json)) {
    Expand-Archive data\downloads\annotations_trainval2017.zip -DestinationPath data\coco
}
$n = (Get-ChildItem data\coco\val2017 -Filter *.jpg).Count
if ($n -ne 5000) { Fail "data\coco\val2017 icinde $n resim var, 5000 olmali." }
Write-Host "val2017: 5000 resim tamam."

Step "4/8 Kalibrasyon setleri (train2017'den, seed 42)"
foreach ($size in 100, 300) {
    if (-not (Test-Path "data\calib\calib_${size}_seed42\calib.json")) {
        Run uv @("run", "python", "scripts\make_calib_set.py", "--n", "$size", "--seed", "42",
                 "--coco-train-json", "data\coco\annotations\instances_train2017.json")
    }
}

Step "5/8 INT8 modelleri (models\local)"
foreach ($m in "yolo26n_end2end_640", "yolo26n_raw_640") {
    if (-not (Test-Path "models\local\${m}_int8_u8s8_pc_minmax_300.onnx")) {
        Run uv @("run", "python", "scripts\quantize.py", "--model", "models\$m.onnx",
                 "--calib", "data\calib\calib_300_seed42", "--per-channel")
    }
}

Step "6/8 FP32 dogruluk kontrolu (yayinlanan degerin 1 puan icinde olmali)"
New-Item -ItemType Directory -Force results\eval | Out-Null
$published = @{ "e2e" = 40.1; "raw" = 40.9 }
$files = @{ "e2e" = "yolo26n_end2end_640.onnx"; "raw" = "yolo26n_raw_640.onnx" }
foreach ($head in "e2e", "raw") {
    $out = "results\eval\${head}_fp32.json"
    if (-not (Test-Path $out)) {
        Run uv @("run", "edgevision", "eval", "models\$($files[$head])", "--images", "data\coco\val2017",
                 "--annotations", "data\coco\annotations\instances_val2017.json", "--out", $out)
    }
    $map = (Get-Content $out -Raw | ConvertFrom-Json).stats.map50_95 * 100
    $gap = [math]::Abs($map - $published[$head])
    Write-Host ("{0}: mAP50-95 {1:N2} (yayinlanan {2}, fark {3:N2})" -f $head, $map, $published[$head], $gap)
    if ($gap -gt 1.0) { Fail "$head FP32 mAP yayinlanan degerden 1 puandan fazla uzak: hat hatasi olabilir. Claude'a bildir." }
}

Step "7/8 Benchmark (once kisa deneme, sonra resmi olcum)"
Run uv @("run", "edgevision", "bench", "--plan", "configs\bench_cpu.yaml", "--quick")
if ($QuickOnly) { Write-Host "Sadece deneme istendi; resmi olcum atlandi." }
else {
    Write-Host "Resmi olcum yaklasik 2 saat surer. Bu sirada bilgisayari kullanma; prizdeyken uyku"
    Write-Host "suresi kapali olmali (Ayarlar > Sistem > Guc). Betik bu ayari degistirmez."
    Run uv @("run", "edgevision", "bench", "--plan", "configs\bench_cpu.yaml")
    if (-not $SkipThreads) {
        Run uv @("run", "edgevision", "bench", "--plan", "configs\bench_cpu_threads.yaml")
    }
}

Step "8/8 Gonderilecek dosyalar"
$bundle = "results\laptop\send_me"
Remove-Item -Recurse -Force $bundle -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $bundle | Out-Null
Copy-Item results\eval\*.json $bundle
$roots = @("results\bench")
if ($QuickOnly) { $roots = @("runs\bench") }
foreach ($root in $roots) {
    Get-ChildItem $root -Directory -ErrorAction SilentlyContinue | ForEach-Object {
        $target = Join-Path $bundle $_.Name
        New-Item -ItemType Directory -Force $target | Out-Null
        foreach ($f in "manifest.json", "summary.json", "report.md") {
            if (Test-Path (Join-Path $_.FullName $f)) { Copy-Item (Join-Path $_.FullName $f) $target }
        }
        if (Test-Path (Join-Path $_.FullName "figures")) {
            Copy-Item -Recurse (Join-Path $_.FullName "figures") $target
        }
    }
}
Copy-Item results\laptop\run.log $bundle -ErrorAction SilentlyContinue
Compress-Archive -Path "$bundle\*" -DestinationPath results\laptop\send_me.zip -Force
Write-Host "`nBITTI. Claude'a su dosyayi gonder: $((Resolve-Path results\laptop\send_me.zip).Path)" -ForegroundColor Green
Stop-Transcript | Out-Null
