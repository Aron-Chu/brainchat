<#
.SYNOPSIS
Registers a Windows Task Scheduler job that runs `uv run chatbrain watch run` from this repo every hour.

.DESCRIPTION
Each run follows the channels in `chatbrain watch list`. It fetches again each stream last
checked over 5 days ago, imports each newly ended stream, asks ModelGateway about its Moments,
and sends picks for channels whose picks are on (`chatbrain picks channel <channel> on`) when
CHATBRAIN_REPLAYFORGE_API is set. It prints counts only, and writes no log.
`uv run chatbrain watch list` shows what each run did (give it the same --data-dir as -DataDir).

The job runs hidden (conhost --headless), so it pops up no window, but its Last Run Result in
Task Scheduler is always 0x0. Read `watch list` instead.

The job sees only your stored environment, not this window's $env: values. That means:
CHATBRAIN_DATA, or -DataDir; CHATBRAIN_REPLAYFORGE_API for picks (setx); and the ModelGateway key
from `uv run chatbrain key set` (Windows Credential Manager).

Run it from the main checkout, not a worktree, so the job keeps a folder that stays. Running it
again replaces the job. -Remove deletes it.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\schedule-watch.ps1
powershell -ExecutionPolicy Bypass -File scripts\schedule-watch.ps1 -DataDir C:\brainchat-data -DailyCalls 2000
powershell -ExecutionPolicy Bypass -File scripts\schedule-watch.ps1 -Remove
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateRange(15, 1440)]
    [int]$EveryMinutes = 60,
    [string]$DataDir,
    [ValidateRange(1, 100000)]
    [int]$DailyCalls,
    [string]$TaskName = 'BrainChat watch',
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'

if ($Remove) {
    if ($PSCmdlet.ShouldProcess($TaskName, 'Unregister scheduled task')) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "Removed the scheduled task '$TaskName'."
    }
    return
}

$repo = Split-Path -Parent $PSScriptRoot
if ($repo -match '\\\.claude\\worktrees\\') {
    throw 'Run this from the main BrainChat checkout, not a worktree: the job would point at a folder that gets deleted.'
}
if (-not (Test-Path -LiteralPath (Join-Path $repo 'pyproject.toml'))) {
    throw 'This script must stay in the scripts folder of the BrainChat repo.'
}

# Never print the data folder's path.
$runArgs = @('run', 'chatbrain')
if ($DataDir) {
    if ($DataDir.Contains('"')) { throw '-DataDir must not contain a double quote.' }
    $runArgs += @('--data-dir', "`"$DataDir`"")
} else {
    $data = [Environment]::GetEnvironmentVariable('CHATBRAIN_DATA', 'User')
    if (-not $data) { $data = [Environment]::GetEnvironmentVariable('CHATBRAIN_DATA', 'Machine') }
    if (-not $data) {
        throw 'Give -DataDir, or set CHATBRAIN_DATA for your user (setx CHATBRAIN_DATA <data folder>), then run this again.'
    }
}
$runArgs += @('watch', 'run')
if ($DailyCalls) { $runArgs += @('--daily-calls', "$DailyCalls") }

$rf = [Environment]::GetEnvironmentVariable('CHATBRAIN_REPLAYFORGE_API', 'User')
if (-not $rf) { $rf = [Environment]::GetEnvironmentVariable('CHATBRAIN_REPLAYFORGE_API', 'Machine') }

$uv = (Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$conhost = Join-Path $env:SystemRoot 'System32\conhost.exe'
$argLine = "--headless `"$uv`" " + ($runArgs -join ' ')

$action = New-ScheduledTaskAction -Execute $conhost -Argument $argLine -WorkingDirectory $repo
# Every $EveryMinutes minutes from 2 minutes from now, with no end.
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes)
# A missed run (PC off or asleep) runs at the next chance; one run at a time; stop after 3 hours
# (watch run's --max-minutes, 120 by default, ends a run well before that; Windows' stop closes
# only conhost, and the run would go on unseen).
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable
# Runs as you, only while you are signed in, so no password is stored and Credential Manager works.
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited

if ($PSCmdlet.ShouldProcess($TaskName, "Register 'uv run chatbrain watch run' every $EveryMinutes minutes")) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Description 'BrainChat: follow the watched channels (chatbrain watch run).' -Force | Out-Null
    Write-Output "Registered '$TaskName': runs 'uv run chatbrain watch run' every $EveryMinutes minutes from $repo, hidden."
    if ($DataDir) {
        # Reads the folder back from the task, so the command works as printed without printing the path.
        $see = '$d = (Get-ScheduledTask -TaskName ''' + $TaskName + ''').Actions[0].Arguments -replace ''^.*--data-dir "([^"]*)".*$'', ''$1''; uv run --directory "' + $repo + '" chatbrain --data-dir $d watch list'
    } else {
        $see = 'uv run --directory "' + $repo + '" chatbrain watch list'
    }
    Write-Output "See what each run did: $see"
}
if (-not $rf) {
    Write-Output 'Note: CHATBRAIN_REPLAYFORGE_API is not set for your user, so runs send no picks. To send them, set it'
    Write-Output '  with setx to your ReplayForge address (https://, or http:// on 127.0.0.1), then run this script again.'
}
