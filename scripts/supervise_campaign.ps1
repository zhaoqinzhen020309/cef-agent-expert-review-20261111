param(
    [string]$Python = 'D:\EdgeDownload\Anaconda\python.exe',
    [string]$Campaign = 'D:\Work\0919\runs\campaign_v1',
    [switch]$PilotsOnly
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$campaignRoot = [System.IO.Path]::GetFullPath($Campaign)
Set-Location -LiteralPath $projectRoot
$exitCode = 1
try {
    $runArgs = @((Join-Path $PSScriptRoot 'run_campaign.py'), 'run', '--root', $campaignRoot,
                 '--env-file', (Join-Path $projectRoot '.env'))
    if ($PilotsOnly) { $runArgs += '--pilots-only' }
    & $Python @runArgs
    $exitCode = $LASTEXITCODE
    & $Python (Join-Path $PSScriptRoot 'report_campaign.py') $campaignRoot
    if ($LASTEXITCODE -ne 0) { $exitCode = $LASTEXITCODE }
}
catch {
    Write-Output $_.Exception.Message
    $exitCode = 1
}
finally {
    @{ exit_code = $exitCode; finished_at_utc = [DateTime]::UtcNow.ToString('o');
       note = 'Process exit is not experiment completion; inspect progress.json, results.json, and budget_stop.json.' } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $campaignRoot 'supervisor_exit.json') -Encoding UTF8
}
exit $exitCode
