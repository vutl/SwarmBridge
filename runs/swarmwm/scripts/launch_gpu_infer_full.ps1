# Wait until the last UAV3D row is extracted and the full manifest exists, then run the full-pool detection job under
# the GPU lock. Windows python from C:\Users\USER\AppData\Local\Python (the repo .venv uv trampoline is broken, 21/12).
$R = "C:\Users\USER\Documents\SwarmBridge"
$PYW = "C:\Users\USER\AppData\Local\Python\bin\python.exe"
while (-not (Test-Path "$R\runs\swarmwm\uav3d_v1_manifest_full.json")) { Start-Sleep -Seconds 60 }
while ($true) {
  wsl.exe -d Ubuntu -u uservutl -- test -f /home/uservutl/data/uav3d/v1.0/sweeps/town03_row5.done
  if ($LASTEXITCODE -eq 0) { break }
  Start-Sleep -Seconds 60
}
& $PYW -I "$R\swarmbridge\experiments\uav_semcom\fd_gpulock_win.py" $R "/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/gpu_infer_full.sh" *> "$R\runs\swarmwm\logs\gpu_infer_full.lock.log"
