# CISDM commit watcher (hidden, detached): commits + pushes result files when the finisher raises its flags.
$repo = "C:\Users\USER\Documents\SwarmBridge"
$git = "C:\Program Files\Git\cmd\git.exe"
$flags = [ordered]@{ "finisher_round1.flag" = "A5 round-1 matched-rate analysis and offline CV";
                     "finisher_a5.flag" = "A5 aggregation round 2 (closed loop + matched rate)";
                     "finisher_all.flag" = "PRef MC-variance stage and final auto-summary" }
$done = @{}
$log = "$repo\runs\swarmwm\a5\post\commit_watcher.log"
$deadline = (Get-Date).AddHours(36)
Set-Location $repo
while ($done.Count -lt $flags.Count -and (Get-Date) -lt $deadline) {
  foreach ($k in $flags.Keys) {
    if (-not $done.ContainsKey($k) -and (Test-Path "$repo\runs\swarmwm\a5\post\$k")) {
      & $git add -- runs/swarmwm/a5 runs/swarmwm/a1/pref5 reports/phases/2026-12-15_cisdm/auto-summary.md 2>&1 | Out-Null
      & $git commit -q -m "CISDM unattended results: $($flags[$k]) (auto-summary regenerated)" 2>&1 | Add-Content $log
      & $git push -q origin main 2>&1 | Add-Content $log
      "$(Get-Date -Format s) committed $k" | Add-Content $log
      $done[$k] = 1
    }
  }
  Start-Sleep -Seconds 300
}
"$(Get-Date -Format s) watcher exit ($($done.Count) commits)" | Add-Content $log
