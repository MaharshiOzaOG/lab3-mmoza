# Runs one command in a visible window: shows the output live and saves it to a log file.
# usage (from the project folder):
#   Start-Process powershell -ArgumentList '-NoExit','-ExecutionPolicy','Bypass','-File','scripts\show_run.ps1','runs\x.log','.venv\Scripts\python.exe','scripts\y.py','--arg','value'
# No param() block on purpose: arguments like --out then pass through untouched.
$Log = $args[0]
$Exe = $args[1]
$Rest = $args[2..($args.Count - 1)]
Set-Location (Split-Path $PSScriptRoot)          # the project folder
$n = 2                                           # never overwrite an old log: x.log, then x_2.log, x_3.log ...
while (Test-Path $Log) { $Log = $args[0] -replace '(\.\w+)$', "_$n`$1"; $n++ }
$env:PYTHONUNBUFFERED = "1"                      # print lines as soon as they happen
$host.UI.RawUI.WindowTitle = "RUN: $Log"
Write-Output ("COMMAND: " + ($args[1..($args.Count - 1)] -join " ")) | Tee-Object $Log
& $Exe $Rest *>&1 | Tee-Object $Log -Append
Write-Output "RUN FINISHED" | Tee-Object $Log -Append
