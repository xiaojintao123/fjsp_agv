$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

# 1) 等三组训练进程全部退出
while ($true) {
    $n = (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
          Where-Object { $_.CommandLine -like '*_train_caliber.py*' }).Count
    if ($n -eq 0) { break }
    Start-Sleep -Seconds 30
}

# 2) 逐 seed 跑论文口径 SP（式(26)），对 R1~R10
foreach ($s in 50, 51, 52) {
    $dir = "models_paper600_paperFix2G600s$s\best"
    $env:MAPPO_RUN_TAG = "paper600_paperFix2G600s$s"
    $out = "logs_sweep\eval_sp_s$s.log"
    $err = "logs_sweep\eval_sp_s$s.err"
    Start-Process -FilePath "python" `
        -ArgumentList "-u", "_eval_saved.py", "fast", $dir `
        -RedirectStandardOutput $out -RedirectStandardError $err `
        -NoNewWindow -Wait
}

"ALL_DONE $(Get-Date -Format 'HH:mm:ss')" | Out-File -Encoding utf8 logs_sweep\eval_sp_DONE.txt
