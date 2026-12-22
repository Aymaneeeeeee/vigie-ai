$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$vigiePidPath = Join-Path $projectRoot 'runtime\server.pid'
if (!(Test-Path -LiteralPath $vigiePidPath)) { Write-Output 'Aucun serveur lance par le script.'; exit 0 }
$vigieProcessId = [int](Get-Content -LiteralPath $vigiePidPath)
$vigieProcess = Get-CimInstance Win32_Process -Filter "ProcessId = $vigieProcessId"
$vigieExpectedPython = [IO.Path]::GetFullPath((Join-Path $projectRoot '.venv\Scripts\python.exe'))
if ($null -ne $vigieProcess) {
    if ($vigieProcess.ExecutablePath -ne $vigieExpectedPython -or $vigieProcess.CommandLine -notmatch 'uvicorn backend\.main:app') { throw 'Le PID ne correspond plus au serveur Vigie de ce dossier.' }
    # Windows virtual environments may launch a child interpreter.
    $vigieChildren = Get-CimInstance Win32_Process -Filter "ParentProcessId = $vigieProcessId"
    foreach ($vigieChild in $vigieChildren) {
        if ($vigieChild.CommandLine -match [regex]::Escape($vigieExpectedPython) -and $vigieChild.CommandLine -match 'uvicorn backend\.main:app') {
            Stop-Process -Id $vigieChild.ProcessId -ErrorAction SilentlyContinue
        }
    }
    Stop-Process -Id $vigieProcessId -ErrorAction SilentlyContinue
}
Remove-Item -LiteralPath $vigiePidPath
Write-Output 'Serveur VIGIE AI arrete.'
