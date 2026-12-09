# out-of-fold OBJ-T (5 scene-grouped folds of the train split), Windows CPU, detached via WMI
# input copied from WSL (/home/uservutl/work/swarmwm/w0/tracks_train_m0.npz) to C:\Users\USER\swarmwm_data (outside git):
# WMI-launched processes cannot read \\wsl.localhost paths
$R = "C:\Users\USER\Documents\SwarmBridge"
& "$R\.venv\Scripts\python.exe" -I "$R\swarmbridge\experiments\swarmwm\w0\objt_oof.py" "C:\Users\USER\swarmwm_data\tracks_train_m0.npz" "$R\runs\swarmwm\w0\oof_s0" --folds 5 --seed 0 --epochs 8 --threads 6 *> "$R\runs\swarmwm\logs\objt_oof_s0.log"
"exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$R\runs\swarmwm\logs\objt_oof_s0.log"
