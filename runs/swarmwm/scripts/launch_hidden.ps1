# Launch a detached job via WMI with a HIDDEN console window (ShowWindow = 0), so no terminal pops up and the user
# cannot kill the job by closing a window. usage: powershell -File launch_hidden.ps1 "<command line>"
param([Parameter(Mandatory = $true)][string]$Cmd)
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow = [uint16]0}
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = $Cmd; ProcessStartupInformation = $si}
"pid=$($r.ProcessId) rv=$($r.ReturnValue) :: $Cmd"
