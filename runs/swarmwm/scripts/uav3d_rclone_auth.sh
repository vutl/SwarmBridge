#!/bin/bash
# One-time rclone login (Drive scope drive.readonly) for the UAV3D download. rclone authorize starts its local OAuth
# listener on 127.0.0.1:53682 and waits; the Google login URL is opened on the user's own laptop and the final
# redirect URL (http://127.0.0.1:53682/?state=...&code=...) is replayed on this machine with curl. The printed
# token is then stored as remote "gd" in ~/.config/rclone/rclone.conf (outside the repo).
L=/home/uservutl/data/uav3d_zips/rclone_auth.log; mkdir -p /home/uservutl/data/uav3d_zips
/home/uservutl/bin/rclone authorize drive eyJzY29wZSI6ImRyaXZlLnJlYWRvbmx5In0 --auth-no-open-browser > "$L" 2>&1
echo "EXIT $?" >> "$L"
