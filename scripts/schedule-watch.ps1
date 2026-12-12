<#
.SYNOPSIS
Registers a Windows Task Scheduler job that runs `uv run chatbrain watch run` from this repo every hour.

.DESCRIPTION
Each run follows the channels in `chatbrain watch list`. It looks for unread streams that ended at least
one hour and less than 14 days ago (60 for a channel with history on), imports the newest ones
within its limits, asks ModelGateway about their Moments, and sends picks for channels
whose picks are on (`chatbrain picks channel <channel> on`) when CHATBRAIN_REPLAYFORGE_API is set.
It prints counts and status. `uv run chatbrain watch list` starts with how the last
run went, the last clean run and the last failure with its reason (give it the same --data-dir as
-DataDir).

The job runs hidden, so it pops up no window. It starts uvw.exe, the windowless uv that sits
beside uv.exe, which passes on watch run's exit code. Task Scheduler can show 0x0 for a clean run
or a lock skip. Failures return nonzero, including 0x2 for no watched channels. A lock skip and
an empty channel list add no run row. With an older uv that has no uvw.exe the task falls back to
conhost --headless, which can show 0x0 on failure. Check `watch list` in the same data directory.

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
$uvw = Join-Path (Split-Path -Parent $uv) 'uvw.exe'
if (Test-Path -LiteralPath $uvw) {
    # No window, and the run's exit code becomes the task's Last Run Result.
    $exe = $uvw
    $argLine = $runArgs -join ' '
    $result = 'Last Run Result is 0x0 for a clean run or lock skip, nonzero on failure (0x2 for no watched channels)'
} else {
    # The console host can lose the command's exit code.
    $exe = Join-Path $env:SystemRoot 'System32\conhost.exe'
    $argLine = "--headless `"$uv`" " + ($runArgs -join ' ')
    $result = 'this uv has no uvw.exe. Last Run Result can show 0x0 on failure. Check watch list'
}

$action = New-ScheduledTaskAction -Execute $exe -Argument $argLine -WorkingDirectory $repo
# Every $EveryMinutes minutes from 2 minutes from now, with no end.
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes)
# A missed run (PC off or asleep) runs at the next chance; one run at a time; stop after 3 hours
# (watch run's --max-minutes, 120 by default, leaves time for reads in progress and picks).
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable
# Runs as you, only while you are signed in, so no password is stored and Credential Manager works.
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited

if ($PSCmdlet.ShouldProcess($TaskName, "Register 'uv run chatbrain watch run' every $EveryMinutes minutes")) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Description 'BrainChat: follow the watched channels (chatbrain watch run).' -Force | Out-Null
    Write-Output "Registered '$TaskName': runs 'uv run chatbrain watch run' every $EveryMinutes minutes from $repo, hidden;"
    Write-Output "  $result."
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
