# second commit watcher (hidden): commits the PRef privileged decomposition when privdec.flag appears
$repo = "C:\Users\USER\Documents\SwarmBridge"; $git = "C:\Program Files\Git\cmd\git.exe"
$log = "$repo\runs\swarmwm\a5\post\commit_watcher.log"; $deadline = (Get-Date).AddHours(48)
Set-Location $repo
while ((Get-Date) -lt $deadline) {
  if (Test-Path "$repo\runs\swarmwm\a5\post\privdec.flag") {
    & $git add -- runs/swarmwm/a1/pref5 2>&1 | Out-Null
    & $git commit -q -m "CISDM unattended results: PRef privileged current-state decomposition {F, v, w} (privdec stage + analysis)" 2>&1 | Add-Content $log
    & $git push -q origin main 2>&1 | Add-Content $log
    "$(Get-Date -Format s) committed privdec" | Add-Content $log
    break
  }
  Start-Sleep -Seconds 300
}
