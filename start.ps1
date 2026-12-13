$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Install Python 3.12 and rerun this script.' }
}
& $projectPython -c "import fastapi, uvicorn, rdkit, sklearn, pandas"
if ($LASTEXITCODE -ne 0) {
    $requirements = if (Test-Path requirements-lock.txt) { 'requirements-lock.txt' } else { 'requirements.txt' }
    & $projectPython -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
if (-not (Test-Path 'artifacts\models.joblib') -or -not (Test-Path 'artifacts\report.json') -or -not (Test-Path 'artifacts\splits.csv')) {
    & $projectPython -m backend.download
    if ($LASTEXITCODE -ne 0) { throw 'QM9 download failed.' }
    & $projectPython -m backend.train
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
& $projectPython -m backend.comparisons --ensure
if ($LASTEXITCODE -ne 0) { throw 'The expanded benchmark could not be prepared.' }
Write-Host 'ORBITAL is available at http://localhost:8020'
& $projectPython -m uvicorn backend.app:app --host 127.0.0.1 --port 8020
