# Opt the A1-0 worker processes out of Windows power throttling (EcoQoS), which moves windowless background
# processes to efficiency cores on hybrid CPUs. Loops every 30 s until no run_a10.py / launch_a10.py process is left.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PT {
  [StructLayout(LayoutKind.Sequential)]
  public struct STATE { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll", SetLastError=true)]
  public static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
  [DllImport("kernel32.dll", SetLastError=true)]
  public static extern bool SetProcessInformation(IntPtr h, int cls, ref STATE s, uint size);
  [DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);
  public static bool Off(int pid) {
    IntPtr h = OpenProcess(0x0200, false, pid);   // PROCESS_SET_INFORMATION
    if (h == IntPtr.Zero) return false;
    STATE s; s.Version = 1; s.ControlMask = 1; s.StateMask = 0;  // EXECUTION_SPEED, throttling off
    bool ok = SetProcessInformation(h, 4, ref s, (uint)Marshal.SizeOf(typeof(STATE)));  // ProcessPowerThrottling
    CloseHandle(h); return ok;
  }
}
"@
$log = "C:\Users\USER\Documents\SwarmBridge\runs\swarmwm\a1\logs\no_throttle.log"
$done = @{}
while ($true) {
  $ps = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'a1.(run_a10|launch_a10|launch_queue)[.]py' }
  if (-not $ps) { Add-Content $log "$(Get-Date -Format s) no workers left, exit"; break }
  foreach ($p in $ps) {
    if (-not $done.ContainsKey($p.ProcessId)) {
      $ok = [PT]::Off([int]$p.ProcessId)
      $done[$p.ProcessId] = $ok
      Add-Content $log "$(Get-Date -Format s) pid=$($p.ProcessId) throttling_off=$ok"
    }
  }
  Start-Sleep -Seconds 30
}
