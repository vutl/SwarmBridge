# Wait until the UAV3D extraction has finished, then run the val detection job under the GPU lock.
$R = "C:\Users\USER\Documents\SwarmBridge"
$X = "$R\runs\swarmwm\logs\uav3d_extract.log"
while (-not (Select-String -Path $X -Pattern "EXTRACT_DONE" -Quiet)) { Start-Sleep -Seconds 120 }
& "$R\.venv\Scripts\python.exe" "$R\swarmbridge\experiments\uav_semcom\fd_gpulock_win.py" $R "/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/gpu_infer_val.sh" *> "$R\runs\swarmwm\logs\gpu_infer_val.lock.log"
