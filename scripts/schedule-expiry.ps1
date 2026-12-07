<#
.SYNOPSIS
Registers a daily Windows Task Scheduler job that runs `uv run chatbrain expire` from this repo (C27).

.DESCRIPTION
Expiry runs at the start of every BrainChat command, so text whose time is up waits for the next
command. This job runs `expire` once a day even when nothing else runs. It uses CHATBRAIN_DATA from
your user (or machine) environment, so set that with `setx CHATBRAIN_DATA <folder>` first. The job
writes no log: its window shows only what `chatbrain expire` prints (counts and status), and Task
Scheduler keeps the exit code as the task's Last Run Result (0x0 means expiry finished clean).

Run it from the main checkout, not a worktree, so the job keeps a folder that stays. Running it again
replaces the job. -Remove deletes it.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\schedule-expiry.ps1
powershell -ExecutionPolicy Bypass -File scripts\schedule-expiry.ps1 -At 05:30
powershell -ExecutionPolicy Bypass -File scripts\schedule-expiry.ps1 -Remove
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidatePattern('^([01]\d|2[0-3]):[0-5]\d$')]
    [string]$At = '04:00',
    [string]$TaskName = 'BrainChat expire',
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

# The job sees only the stored environment, not this window's $env: values. Never print the path.
$data = [Environment]::GetEnvironmentVariable('CHATBRAIN_DATA', 'User')
if (-not $data) { $data = [Environment]::GetEnvironmentVariable('CHATBRAIN_DATA', 'Machine') }
if (-not $data) {
    throw 'CHATBRAIN_DATA is not set for your user. Run: setx CHATBRAIN_DATA <data folder>, then run this again.'
}

$uv = (Get-Command uv -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source

$action = New-ScheduledTaskAction -Execute $uv -Argument 'run chatbrain expire' -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Daily -At $At
# A missed run (PC off or asleep) runs at the next chance; one run at a time; stop after an hour.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
# Runs as you, only while you are signed in, so no password is stored.
$principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive -RunLevel Limited

if ($PSCmdlet.ShouldProcess($TaskName, "Register daily 'uv run chatbrain expire' at $At")) {
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
        -Principal $principal -Description 'BrainChat: delete chat text whose time is up (C27).' -Force | Out-Null
    Write-Output "Registered '$TaskName': runs 'uv run chatbrain expire' daily at $At from $repo."
    Write-Output "Check its Last Run Result in Task Scheduler: 0x0 means expiry finished clean."
}
