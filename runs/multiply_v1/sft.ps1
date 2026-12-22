# Multiplication, from small to big. Each stage starts from the best model of the stage before it.
# A stage only follows when the one before it has at least 95% of the dev questions right WITH every step right (plan v3).
param([switch]$Resume)
$py = ".venv\Scripts\python.exe"
$start = "checkpoints\reasoning_sft_v6_same_time\best_model.pt"
$out = "checkpoints\multiply_sft_v1"
$stages = @(
  @{ name = "stage_1"; steps = 2000;  sizes = "1x1","2x1","1x2";                                     mix = 1,2,2 },
  @{ name = "stage_2"; steps = 5000;  sizes = "1x1","2x1","1x2","2x2","3x1","1x3";                   mix = 1,1,1,3,2,3 },
  @{ name = "stage_3"; steps = 8000;  sizes = "1x1","2x1","1x2","2x2","3x1","1x3","3x2","2x3";       mix = 1,1,1,2,1,2,4,4 },
  @{ name = "stage_4"; steps = 12000; sizes = "1x1","2x1","1x2","2x2","3x1","1x3","3x2","2x3","3x3"; mix = 1,1,1,2,1,2,3,3,8 }
)
if ((Test-Path "$out\stage_1") -and -not $Resume) { "This run was started before. Use START.ps1 -Resume to continue it."; exit 1 }

"MEMORY CHECK: 100 steps of 3x3"
& $py scripts\check_multiply_memory.py --ckpt $start
if ($LASTEXITCODE -ne 0) { "STOPPED: the memory check failed. Nothing was trained."; exit 1 }

$from = $start
foreach ($s in $stages) {
  $folder = "$out\$($s.name)"
  if (Test-Path "$folder\final_model.pt") { "$($s.name) is already done" }
  else {
    "TRAINING $($s.name): $($s.sizes -join ', ')"
    $more = @(); if ($Resume -and (Test-Path $folder)) { $more = @("--resume") }
    $data = $s.sizes | ForEach-Object { "output\multiply_v1\$_" }
    & $py scripts\train_multiply_sft.py --ckpt $from --out $folder --data @data --mix @($s.mix) --steps $s.steps --batch 32 --lr 3e-4 --dev_n 100 --eval_every 1000 @more
    if ($LASTEXITCODE -ne 0) { "STOPPED: $($s.name) ended with an error."; exit 1 }
  }
  $best = (Import-Csv "$folder\sft_log.csv" | ForEach-Object { [double]$_.dev_steps_right } | Measure-Object -Maximum).Maximum
  $from = "$folder\best_model.pt"
  $last = $folder
  if ($best -lt 0.95) { "$($s.name): only $([math]::Round(100 * $best, 1))% with every step right, 95% needed. The bigger sizes are NOT started."; break }
}
"TESTS of $from"
$n = 1; while (Test-Path "runs\multiply_v1\test_$n.json") { $n++ }
& $py scripts\test_multiply.py --ckpt $from --out "runs\multiply_v1\test_$n.json"
