param([string]$Project)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $Project
$env:PYTHONPATH=$Project
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$manifest='data/regression/burak_17_1/adapter/training_manifest.json'
$scope='burak_17_1_regression_e0_development'
$results='regression/results/burak_17_1'
$report='reports/stage_07_09_regression'
$py='./.venv/Scripts/python.exe'
& $py -m common.training.cli run $manifest --output $results --stage pilot --task regression --target minimum --fold fold_1 --execute --approve-real --approval-scope $scope
if($LASTEXITCODE){exit $LASTEXITCODE}
$pro=Get-Content -Raw "$results/training_progress.json" | ConvertFrom-Json
if($pro.COMPLETED -ne 18 -or $pro.SKIPPED){throw 'Temel pilotlar tamamlanmadı.'}
$m=Get-Content -Raw -Encoding utf8 $manifest | ConvertFrom-Json
$t=$m.tasks | Where-Object { $_.resolution -eq 'monthly' -and $_.target_type -eq 'minimum' }
$t | Add-Member -NotePropertyName resource_overrides -NotePropertyValue @{
    xgboost=@{device='cpu';n_jobs=4;reason='Aynı aylık E0 pilot örneklerinde CUDA ve CPU karşılaştırması'}
    catboost=@{device='cpu';n_jobs=4;reason='Aynı aylık E0 pilot örneklerinde CUDA ve CPU karşılaştırması'}
}
@{ tasks=@($t) } | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath "$report/cpu_comparison_manifest.json" -Encoding utf8
foreach($alg in 'xgboost','catboost'){
    & $py -m common.training.cli run "$report/cpu_comparison_manifest.json" --output $results --stage pilot --task regression --target minimum --fold fold_1 --algorithm $alg --execute --approve-real --approval-scope $scope
    if($LASTEXITCODE){exit $LASTEXITCODE}
    $pro=Get-Content -Raw "$results/training_progress.json" | ConvertFrom-Json
    if($pro.COMPLETED -ne 1 -or $pro.SKIPPED){throw "CPU cihaz pilotu tamamlanmadı $alg"}
}
& $py regression/scripts/burak_17_1/summarize_runs.py $manifest $results $report
if($LASTEXITCODE){exit $LASTEXITCODE}
& $py -m common.training.cli run $manifest --output $results --stage e0 --task regression --execute --approve-real --approval-scope $scope
$exitStatus=$LASTEXITCODE
& $py regression/scripts/burak_17_1/summarize_runs.py $manifest $results $report
if($exitStatus){exit $exitStatus}
exit $LASTEXITCODE

