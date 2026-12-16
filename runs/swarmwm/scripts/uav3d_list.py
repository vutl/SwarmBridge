"""List the UAV3D Google Drive folder tree without downloading (gdown skip_download). Usage: python uav3d_list.py URL"""
import sys
import gdown
items = gdown.download_folder(url=sys.argv[1], skip_download=True, quiet=True, remaining_ok=True)
for it in items or []:
    print(it.id, it.path)
print("n_items", len(items or []))
