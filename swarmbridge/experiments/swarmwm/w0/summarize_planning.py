"""Read completed pilot artifacts and report horizon effects without retraining."""
import argparse
import gzip
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--label", default="pilot")
    parser.add_argument("--dump", type=Path)
    a = parser.parse_args()
    source = a.root / (a.label + ".json")
    results = json.loads(source.read_text())
    diag = {}
    for path in sorted((a.root / (a.label + "_actions")).glob("*.json")):
        row = json.loads(path.read_text())
        diag[(row["scene"], row["arm"])] = row
    scenes = sorted({scene for scene, arm in diag})
    rows = []
    for arm, value in results["arms"].items():
        ds = [diag[(scene, arm)] for scene in scenes]
        row = dict(arm=arm, AP=value["AP"], G4=value["recall_at_p_by_group"]["G4"],
                   bits=sum(d["bits"] for d in ds), kbit_per_rx_s=value["kbit_per_rx_s"])
        if arm != "O-OBJT":
            kind = arm.rsplit("-H", 1)[0]
            refs = [diag[(scene, kind + "-H1")] for scene in scenes]
            base = results["arms"][kind + "-H1"]
            row["AP_minus_H1"] = value["AP"] - base["AP"]
            row["G4_minus_H1"] = row["G4"] - base["recall_at_p_by_group"]["G4"]
            row["different_action_fraction"] = float(np.mean([
                x != y for d, ref in zip(ds, refs) for x, y in zip(d["actions"], ref["actions"])]))
            row["planner_ms_p50_p95"] = list(np.percentile(
                [t * 1000 for d in ds for t in d["planner_seconds"]], [50, 95]))
            row["horizon_seconds_p50_p95"] = list(np.percentile(
                [t for d in ds for t in d["horizon_seconds"]], [50, 95]))
        rows.append(row)
    summary = dict(design="centralized train pilot, identical per-frame byte cap; exploratory",
                   scenes=scenes, precision_target=results["p_target"], rows=rows,
                   source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if a.dump:
        from coverage2 import pr_summary
        with gzip.open(a.dump, "rb") as handle:
            per_scene = pickle.load(handle)
        summary["per_scene"] = {}
        for index, scene in enumerate(scenes):
            summary["per_scene"][scene] = {}
            for arm, result in per_scene[index].items():
                score = pr_summary(result["recs"], result["n_gt"], results["p_target"])
                summary["per_scene"][scene][arm] = {
                    "AP": score["AP"], "G4": score["recall_at_p_by_group"]["G4"], "bits": result["bits"]}
    out = a.root / (a.label + "_summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Pilot lập kế hoạch nhiều bước", "", "Scene train: " + ", ".join(scenes), "",
             "Bộ lập lịch tập trung có toàn bộ trạng thái causal hiện tại. Mỗi frame có thể gửi tối đa 96 bit.",
             "Số bit thực gửi khác nhau khi có SKIP. Các số dưới đây so cùng cap và chỉ dùng chẩn đoán.", "",
             "| Arm | AP | G4 ở precision chung | Bit tổng | ΔAP so H1 | Tỷ lệ hành động khác H1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['arm']} | {row['AP']:.6f} | {row['G4']:.4f} | {row['bits']} | "
                     f"{row.get('AP_minus_H1', 0):+.6f} | {row.get('different_action_fraction', 0):.3f} |")
    lines += ["", "Giới hạn gồm bốn scene train đã dùng OBJ-T, một channel seed theo scene, beam width 2,",
              "shortlist 4 và risk proxy được định nghĩa trước pilot. Số liệu chưa chấm tracking identity.",
              "Phép so CV/OBJ-T dùng cùng nội dung message thực thi OBJ-T và receiver OBJ-T.",
              "Chi tiết latency và horizon theo giây được lưu trong JSON summary."]
    if a.dump:
        lines += ["", "## Từng scene", "",
                  "| Scene | Arm | AP | ΔAP so H1 | G4 ở precision chung |",
                  "|---|---|---:|---:|---:|"]
        for scene, entries in summary["per_scene"].items():
            for arm, score in entries.items():
                base = entries[arm.rsplit("-H", 1)[0] + "-H1"] if arm != "O-OBJT" else score
                lines.append(f"| {scene} | {arm} | {score['AP']:.6f} | "
                             f"{score['AP'] - base['AP']:+.6f} | {score['G4']:.4f} |")
    lines += ["", "## Diễn giải phạm vi pilot", "",
              "Horizon dài có thể thay đổi hành động trong receiver có state tồn tại qua nhiều frame.",
              "Hiệu quả task còn phụ thuộc risk proxy, độ rộng beam, shortlist và mô hình dự đoán.",
              "Nếu tham chiếu có thông tin tương lai kém greedy causal, kết quả chỉ phản ánh lời giải tìm được",
              "với proxy này. Cần chẩn đoán search/proxy trước khi dùng chênh lệch đó làm headroom.",
              "CV và OBJ-T ở đây chỉ thay forecast bên trong planner. Nội dung gói và receiver đều dùng OBJ-T.",
              "Validation tiếp theo cần baseline Q3 dưới cùng uplink, đối chứng trạng thái receiver và đường",
              "Pareto theo actual bytes. Bằng chứng từ pilot này chưa đủ để quyết định về learned imagination."]
    (a.root / (a.label + "_summary.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
