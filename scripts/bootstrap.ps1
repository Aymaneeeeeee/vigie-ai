$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.13 -m venv .venv }
& .venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation Python impossible.' }
Push-Location frontend
try { npm.cmd ci; if ($LASTEXITCODE -ne 0) { throw 'Installation npm impossible.' }; npm.cmd run build; if ($LASTEXITCODE -ne 0) { throw 'Build impossible.' } } finally { Pop-Location }
& .venv\Scripts\python.exe -c "from backend.core import load_model; load_model(); print('Poids prets pour le mode hors ligne.')"
