# Wait until the val detection job has exited, then run the train detection job under the GPU lock.
$R = "C:\Users\USER\Documents\SwarmBridge"
$X = "$R\runs\swarmwm\logs\gpu_infer_val.log"
while (-not (Select-String -Path $X -Pattern "exit [0-9]" -Quiet)) { Start-Sleep -Seconds 60 }
& "$R\.venv\Scripts\python.exe" "$R\swarmbridge\experiments\uav_semcom\fd_gpulock_win.py" $R "/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/gpu_infer_train.sh" *> "$R\runs\swarmwm\logs\gpu_infer_train.lock.log"
