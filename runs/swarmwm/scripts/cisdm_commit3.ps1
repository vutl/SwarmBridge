# third commit watcher (hidden): commits the frozen generalisation runs (a5_gen.sh) stage by stage
$repo = "C:\Users\USER\Documents\SwarmBridge"; $git = "C:\Program Files\Git\cmd\git.exe"
$gen = "$repo\runs\swarmwm\a5\gen"; $log = "$gen\commit_watcher.log"; $deadline = (Get-Date).AddHours(60)
Set-Location $repo
$done = @{}
while ((Get-Date) -lt $deadline) {
  foreach ($t in @("tiesafe", "oof", "insample", "oof_oracle")) {
    if (-not $done[$t] -and (Test-Path "$gen\matched_$t.done")) {
      & $git add -- runs/swarmwm/a5/gen runs/swarmwm/a5/logs "runs/swarmwm/a5/gen_*.json" runs/swarmwm/a5/closed_tiesafe.json 2>&1 | Out-Null
      & $git commit -q -m "UAV3D coverage audit unattended results: frozen generalisation stage $t (a5_gen.sh + matched-rate analysis)" 2>&1 | Add-Content $log
      & $git push -q origin main 2>&1 | Add-Content $log
      "$(Get-Date -Format s) committed $t" | Add-Content $log
      $done[$t] = $true
    }
  }
  if (Test-Path "$gen\gen_all.flag") { if ($done.Count -ge 4) { break } }
  Start-Sleep -Seconds 300
}
