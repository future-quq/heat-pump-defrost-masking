param([Parameter(Mandatory=$true)][string]$WorkDir, [string]$Python = 'python')
$ErrorActionPreference = 'Stop'
& $Python (Join-Path $PSScriptRoot 'reproduce.py') --work-dir $WorkDir --through 1
if ($LASTEXITCODE -ne 0) { throw "Reconstruction stopped with exit code $LASTEXITCODE" }
