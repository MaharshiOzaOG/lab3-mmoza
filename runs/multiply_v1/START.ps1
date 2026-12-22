# Opens a window with the multiplication training and its tests.   To continue after a stop:  runs\multiply_v1\START.ps1 -Resume
param([switch]$Resume)
Set-Location (Split-Path (Split-Path $PSScriptRoot))
$list = '-NoExit','-ExecutionPolicy','Bypass','-File','scripts\show_run.ps1','runs\multiply_v1\sft.log','powershell','-ExecutionPolicy','Bypass','-File','runs\multiply_v1\sft.ps1'
if ($Resume) { $list += '-Resume' }
Start-Process powershell -ArgumentList $list
