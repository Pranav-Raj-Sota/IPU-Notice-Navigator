param(
    [string]$Python = (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    [string]$TaskName = "IPU Notice Navigator Daily Update",
    [string]$StartTime = "07:00"
)

$pythonPath = (Resolve-Path -LiteralPath $Python -ErrorAction Stop).Path
$projectPath = (Resolve-Path -LiteralPath $PSScriptRoot -ErrorAction Stop).Path
$action = New-ScheduledTaskAction -Execute $pythonPath -Argument "-m daily_update" -WorkingDirectory $projectPath
$trigger = New-ScheduledTaskTrigger -Daily -At $StartTime
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Description "Fetch and process official GGSIPU notices for IPU Notice Navigator." -Force | Out-Null
Write-Output "Created '$TaskName' to run daily at $StartTime as the current Windows user."
