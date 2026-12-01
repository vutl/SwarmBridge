"""Assemble the supplementary submission files of Paper A.

  paper/paperA/submission/Supplementary_Material.pdf  (compiled from supplementary.tex beforehand; copied here)
  paper/paperA/submission/Supplementary_Data.zip      (numerical results, protocols and integrity summaries only)

Excluded by construction: dataset images, reconstructions, per-image profiles, delivery logs, checkpoint binaries,
figures, internal working notes. Usage: python make_submission.py PATH_TO_COMPILED_PDF"""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
R = REPO / "runs" / "uav_semcom"
IX, FD = R / "paperA_ix", R / "paperA_fd"
OUT = HERE.parent / "submission"
ROOT = "Supplementary_Data"

FILES = [
    (HERE / "data_docs" / "README.md", "README.md"),
    (HERE / "data_docs" / "PROTOCOL.md", "PROTOCOL.md"),
    # independent evaluation
    (IX / "paper" / "ix_contrasts_all.csv", "independent_evaluation/contrasts_all.csv"),
    (IX / "paper" / "ix_levels_all.csv", "independent_evaluation/levels_all.csv"),
    (IX / "paper" / "ix_mode_utilisation.csv", "independent_evaluation/mode_utilisation.csv"),
    (IX / "paper" / "ix_train_action_hist.csv", "independent_evaluation/train_action_hist.csv"),
    (IX / "paper" / "ix_paper_numbers.json", "independent_evaluation/paper_numbers.json"),
    (IX / "paper" / "ix_fig4.json", "independent_evaluation/fig4_numbers.json"),
    (IX / "L2_lock.json", "independent_evaluation/L2_lock.json"),
    (IX / "tune.json", "independent_evaluation/fitting/h_star_tuning.json"),
    (IX / "selection.json", "independent_evaluation/fitting/checkpoint_selection.json"),
    (IX / "cpu" / "cpu_learned_stratified_estimators.json", "independent_evaluation/fitting/cpu_encoding_estimates.json"),
    (IX / "analysis" / "summary.log", "independent_evaluation/analysis/summary.txt"),
    # earlier VisDrone evaluation
    (FD / "paper" / "paper_numbers.json", "earlier_visdrone_evaluation/paper_numbers.json"),
    (FD / "phase2" / "summary_test.json", "earlier_visdrone_evaluation/summaries/reference.json"),
    (FD / "ablation" / "summary_ablation_test.json", "earlier_visdrone_evaluation/summaries/ablation.json"),
    (FD / "phase4" / "summary_grid_test.json", "earlier_visdrone_evaluation/summaries/network_settings.json"),
    (FD / "phase3" / "summary_rl_retrained.json", "earlier_visdrone_evaluation/summaries/learned_incumbents.json"),
    (FD / "phase3" / "summary_rl_zeroshot.json",
     "earlier_visdrone_evaluation/summaries/learned_incumbents_earlier_checkpoints.json"),
    (FD / "posthoc" / "decomp.json", "earlier_visdrone_evaluation/posthoc/return_decomposition.json"),
    (FD / "posthoc" / "r5.json", "earlier_visdrone_evaluation/posthoc/learned_vs_heuristic.json"),
    (IX / "modes_fd_v1.csv", "earlier_visdrone_evaluation/mode_utilisation.csv"),
    (IX / "modes_profile_fd_v1.csv", "earlier_visdrone_evaluation/mode_profiles.csv"),
    # supplementary figures / tables
    (HERE / "numbers" / "supp_numbers.json", "supplementary_figures/supp_numbers.json"),
    # dataset integrity
    (IX / "manifest_ix_v1.json", "dataset_integrity/manifest_independent.json"),
    (FD / "manifest_fd_v1.json", "dataset_integrity/manifest_visdrone_earlier.json"),
    (IX / "audit_full.log", "dataset_integrity/audit_independent_overlap.txt"),
    (IX / "audit_x1.log", "dataset_integrity/audit_x1_vs_visdrone.txt"),
    (FD / "neardup_fd_v1.log", "dataset_integrity/audit_visdrone_near_duplicates.txt"),
    (FD / "integrity_fd_v1.log", "dataset_integrity/integrity_visdrone_earlier.txt"),
]
for b in ("x1_ref", "x1_abl", "x2f_ref", "x2f_abl", "x2r_ref", "x2r_abl", "x2r_grid", "x2r_rl"):
    FILES.append((IX / "analysis" / f"{b}.json", f"independent_evaluation/analysis/{b}.json"))
for p in sorted((IX / "train").glob("*.train.json")):
    FILES.append((p, f"independent_evaluation/training_records/{p.name}"))
for p in sorted((FD / "phase3" / "train").glob("*.train.json")):
    FILES.append((p, f"earlier_visdrone_evaluation/training_records/{p.name}"))

FORBIDDEN = (".jpg", ".jpeg", ".png", ".pt", ".pth", ".zip", ".gz", ".npz")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    pdf = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, OUT / "Supplementary_Material.pdf")
    z = OUT / "Supplementary_Data.zip"
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arc in FILES:
            assert src.exists(), f"missing {src}"
            assert not arc.lower().endswith(FORBIDDEN), arc
            zf.write(src, f"{ROOT}/{arc}")
    with zipfile.ZipFile(z) as zf:
        bad = zf.testzip()
        assert bad is None, f"corrupt member {bad}"
        names = zf.namelist()
        assert len(names) == len(FILES) == len(set(names))
        for src, arc in FILES:                                    # byte-identical to the stored artifacts
            assert hashlib.sha256(zf.read(f"{ROOT}/{arc}")).hexdigest() == sha(src), arc
        total = sum(i.file_size for i in zf.infolist())
    print(f"Supplementary_Material.pdf  {(OUT / 'Supplementary_Material.pdf').stat().st_size} bytes  "
          f"sha256 {sha(OUT / 'Supplementary_Material.pdf')}")
    print(f"Supplementary_Data.zip      {z.stat().st_size} bytes ({total} uncompressed, {len(names)} files)  "
          f"sha256 {sha(z)}")
    for n in names:
        print("  ", n)


if __name__ == "__main__":
    main()
