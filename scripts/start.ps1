$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (!(Test-Path frontend\dist\index.html)) { throw 'Lancer scripts\bootstrap.ps1 avant le premier demarrage.' }
$vigieUrl = 'http://127.0.0.1:8000'
try {
    $vigieExisting = Invoke-RestMethod "$vigieUrl/api/health" -TimeoutSec 2
    if ($vigieExisting.application -eq 'VIGIE AI') {
        Start-Process $vigieUrl
        Write-Output "VIGIE AI est deja disponible : $vigieUrl"
        exit 0
    }
} catch { }
New-Item -ItemType Directory -Force runtime | Out-Null
$vigiePython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$vigieProcess = Start-Process -FilePath $vigiePython -ArgumentList '-m','uvicorn','backend.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $projectRoot 'runtime\server.out.log') -RedirectStandardError (Join-Path $projectRoot 'runtime\server.err.log') -PassThru
$vigieProcess.Id | Set-Content runtime\server.pid
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Seconds 1
    $vigieProcess.Refresh()
    if ($vigieProcess.HasExited) { throw 'Le serveur ne demarre pas. Voir runtime\server.err.log (port 8000 deja occupe ?).' }
    try {
        $vigieReady = Invoke-RestMethod "$vigieUrl/api/health" -TimeoutSec 2
        if ($vigieReady.application -eq 'VIGIE AI') {
            Start-Process $vigieUrl
            Write-Output "VIGIE AI disponible : $vigieUrl"
            Write-Output 'Arret : powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop.ps1'
            exit 0
        }
    } catch { }
}
throw 'Delai de demarrage depasse. Consulter runtime\server.err.log.'
