# UAV3D full-dataset inventory (research, 2026-12-16; nothing downloaded, no terms accepted)

## Sources
- Project page: https://huiyegit.github.io/UAV3D_Benchmark/
- GitHub: https://github.com/huiyegit/UAV3D (local copy: pdf/GithubModels/huiyegit__UAV3D, files README.md, dataset.md, splits.py)
- Paper: https://arxiv.org/html/2410.11125v2 ; NeurIPS D&B 2024 https://proceedings.neurips.cc/paper_files/paper/2024/hash/643ea9b3843bd8f525ad8801437a2022-Abstract-Datasets_and_Benchmarks_Track.html

## Verified facts
- 4 CARLA towns: Town03, Town10 (urban), Town06, Town07 (suburban). 1,000 scenes = 250 per town; 20 frames/scene = 20,000 samples; 5 UAVs x 5 cameras = 25 images/sample = 500k images, 800x450; 3.3M 3D boxes (paper).
- Official split 700 train / 150 val / 150 test scenes (= 14,000/3,000/3,000 samples) (paper + page; splits.py in repo has `train`=700, `val`=150, `test`=150 lists, verified by counting).
- splits.py: val scenes = indices 0001,0003,0005, 0021,0023,0025, ... (i mod 20 in {1,3,5}); test = i mod 20 in {11,13,15}; train = rest. So the split is interleaved by index, and every contiguous block of 50 scenes holds ~7-8 val and ~7-8 test (consistent with our 200 scenes = 140/30/30).
- Full v1.0 is "about 400 GB" (paper, includes RGB + semantic segmentation); v1.0-mini ~7 GB, 20 scenes of Town10 (paper), = v1.0 scenes 0850-0869 (our own check).
- Download: Google Drive folder https://drive.google.com/drive/folders/1XVHjyiSrTCTAOFtILxrJp5E4tSAvWbMy (README/dataset.md; project page lists a different Drive folder 1dr0TSTDSmWV1FUn_kuXcrG_pMVoPpKuj and a Baidu Netdisk link https://pan.baidu.com/s/1qou0C-WXDfFpvih5OmFnVg?pwd=a6ha). Top level of the Drive folder shows two items: `v1.0` (modified 2024-10-01) and `v1.0-mini` (2024-09-20); no sizes shown in the page text.
- Packaging (dataset.md layout): `v1.0/{maps, samples, sweeps/townXX_rowN, v1.0-trainval, v1.0-test, uav3d_infos_{train,val,test}.pkl}`; sweeps dir contains town03_row1 ... town10_row5 (the `...` in dataset.md; explicit endpoints are town03_row1 and town10_row5). nuScenes format.
- Local evidence on a row (WSL ~/data/uav3d/v1.0/sweeps): each townXX_row1 dir holds 25 camera folders (CAMERA_{BACK,FRONT,LEFT,RIGHT,CENTER?}_id_{0..4}), 16 / 17 / 18 / 17 GB for town03/06/07/10 (RGB only, seg skipped; 67 GB total sweeps). 4 rows = 200 scenes -> 50 scenes per row.
- No Hugging Face mirror found (web search; project page lists only Google Drive + Baidu). Only a third-party HF Space copying the project page.

## Inferred layout (arithmetic, not documented per row)
5 rows/town x 4 towns = 20 rows x 50 scenes = 1,000 scenes; scene numbering seems to be town-ordered 03,06,07,10 (town10_row3 contains scenes 0850-0869 per mini check; consistent with town10 = 0750-0999, row N = 50 consecutive scenes). Not verified for other towns.

| Archive (sweeps dir) | Town | Row | Modality | Size | Scenes | Split (inferred) | Status |
|---|---|---|---|---|---|---|---|
| town03_row1 | 03 | 1 | RGB (seg separate/skipped) | 16 GB local | 50 | ~35/7-8/7-8 | HAVE |
| town03_row2..5 | 03 | 2-5 | RGB | ~16-18 GB each (extrap.) | 50 each | ~35/7-8/7-8 | missing |
| town06_row1 | 06 | 1 | RGB | 17 GB | 50 | | HAVE |
| town06_row2..5 | 06 | 2-5 | RGB | ~17 each | 50 each | | missing |
| town07_row1 | 07 | 1 | RGB | 18 GB | 50 | | HAVE |
| town07_row2..5 | 07 | 2-5 | RGB | ~18 each | 50 each | | missing |
| town10_row1 | 10 | 1 | RGB | 17 GB | 50 | | HAVE |
| town10_row2,4,5 | 10 | 2,4,5 | RGB | ~17 each | 50 each | | missing |
| town10_row3 | 10 | 3 | RGB | ~17 GB | 50 (850-869 = mini) | | missing (mini held separately, excluded) |

Whether segmentation images are separate archives or in the same per-camera folders is UNVERIFIED (we skipped segmentation during extraction of the existing zips; the Drive item names/sizes inside v1.0 were not listable by WebFetch).

## Storage estimate (RGB only)
Local mean ~17 GB/row. 16 remaining rows x 16-18 GB = ~270 GB (range 255-290 GB); full RGB 20 rows ~ 340 GB. Paper's 400 GB total probably includes segmentation (RGB-only < 400). Local free space per repo notes: WSL ext4 835 GB, C: 248 GB.

## Licence / terms
- No LICENSE file in the GitHub repo (checked local copy: none), no licence on the project page, no dataset licence in the paper. The "CC BY 4.0" label belongs to the arXiv paper, not the data.
- Only legal text: acknowledgement that Army Research Laboratory "reserves a royalty-free, nonexclusive and irrevocable right" for Federal purposes; request to cite the paper.
- No access form/click-through seen on the page; Drive folder is link-shared. The repo code builds on nuScenes devkit / BEVFusion/DETR3D/PETR (their own licences).
- Earlier note in our repo "requires accepting dataset terms" is not supported by anything found; but also no explicit grant of rights -> treat as research use, cite, ask authors if redistribution/publication of derived data matters.

## Download mechanics
Google Drive folder (gdown quota problems seen earlier per repo notes; our rows were fetched via browser) or Baidu Netdisk (access code a6ha; slow outside China). No HF. Scripted gdown of single row archives may hit quota; per-row granularity helps.

## UNVERIFIED
1. Exact file names / archive format (zip vs folders) and sizes of each row inside Drive v1.0 (Drive page text gave no listing below top level).
2. Row-to-scene-number mapping for towns other than town10_row3 (inferred 50 consecutive scenes/row, town order 03,06,07,10).
3. Whether segmentation is a separate archive or interleaved; whether RGB-only download is possible without fetching seg.
4. Per-row val/test counts (inferred ~7-8 each from mod-20 pattern).
5. The two different Drive folder IDs (page: 1dr0TSTD..., GitHub: 1XVHjyiS...) - whether they hold identical content; whether Baidu mirrors the same.
6. Whether any row-level files are corrupted/missing in the share; whether a licence is communicated elsewhere (e.g. within the Drive folder README).
7. The 5 camera names beyond BACK/RIGHT (center listed on page: front, left, right, center, back).
