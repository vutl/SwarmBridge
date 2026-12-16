# fourth commit watcher (round-2 out-of-fold) (hidden): commits the frozen generalisation runs (a5_gen.sh) stage by stage
$repo = "C:\Users\USER\Documents\SwarmBridge"; $git = "C:\Program Files\Git\cmd\git.exe"
$gen = "$repo\runs\swarmwm\a5\gen"; $log = "$gen\commit_watcher.log"; $deadline = (Get-Date).AddHours(60)
Set-Location $repo
$done = @{}
while ((Get-Date) -lt $deadline) {
  foreach ($t in @("oof_r2")) {
    if (-not $done[$t] -and (Test-Path "$gen\matched_$t.done")) {
      & $git add -- runs/swarmwm/a5/gen runs/swarmwm/a5/logs "runs/swarmwm/a5/gen_*.json" runs/swarmwm/a5/closed_tiesafe.json 2>&1 | Out-Null
      & $git commit -q -m "UAV3D coverage audit unattended results: frozen ROUND-2 models on the 35 out-of-fold scenes ($t) (a5_gen.sh + matched-rate analysis)" 2>&1 | Add-Content $log
      & $git push -q origin main 2>&1 | Add-Content $log
      "$(Get-Date -Format s) committed $t" | Add-Content $log
      $done[$t] = $true
    }
  }
  if (Test-Path "$gen\matched_oof_r2.done") { break }
  Start-Sleep -Seconds 300
}
