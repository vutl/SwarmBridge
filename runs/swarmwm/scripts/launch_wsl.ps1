param([string]$Script)
& wsl.exe -d Ubuntu -u uservutl -- bash $Script
