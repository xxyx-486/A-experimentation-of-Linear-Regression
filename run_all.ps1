# 一键复现全部实验（Windows PowerShell）
# 用法：powershell -ExecutionPolicy Bypass -File run_all.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# 本机 Python 的 site 解析问题：把实际的 site-packages 加入搜索路径
if (Test-Path "E:\Lib\site-packages") {
    $env:PYTHONPATH = "E:\Lib\site-packages"
}

$scripts = @(
    "task1_data_engineer\run.py",
    "task2_algorithm_engineer\run.py",
    "task3_evaluation_engineer\run.py",
    "task4_ai_proofreader\run.py",
    "task5_boston_full_program\boston_price_prediction.py"
)

foreach ($s in $scripts) {
    Write-Host "`n===== $s =====" -ForegroundColor Cyan
    & py (Join-Path $root $s)
    if ($LASTEXITCODE -ne 0) { throw "运行失败：$s" }
}

Write-Host "`n全部任务运行完成。" -ForegroundColor Green
