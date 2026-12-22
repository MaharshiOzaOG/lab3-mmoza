# Opens a window with the v8 training and its tests.   To continue after a stop:  runs\reasoning_v8\START.ps1 -Resume
param([switch]$Resume)
Set-Location (Split-Path (Split-Path $PSScriptRoot))
$list = '-NoExit','-ExecutionPolicy','Bypass','-File','scripts\show_run.ps1','runs\reasoning_v8\sft.log','powershell','-ExecutionPolicy','Bypass','-File','runs\reasoning_v8\sft.ps1'
if ($Resume) { $list += '-Resume' }
Start-Process powershell -ArgumentList $list
