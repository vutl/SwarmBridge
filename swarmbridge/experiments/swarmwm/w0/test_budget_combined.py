"""Tests for budget_combined.py: accounting unit conversions and the AP-vs-total-budget function (no dumps needed)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_combined as BC  # noqa: E402

# one scene as logged by the control dumps: 100 receiver-frames, rx_time 43.5 s (= 5 x 8.7 s), 95 packets of 96 bit
COUNTS = dict(decisions=100, n_cands=14196, n_own=4420)
REC = dict(bits=9120, n_pkts=95, frames=100, rx_time=43.5)


def kbps(bits, rx=43.5):
    return bits / rx / 1000.0


def test_coord_models_reproduce_logged_scene0_numbers():
    # review figures: bid 0.29, all candidates 10.4, own-set upload 3.7 kbit/s (first measured on one scene)
    assert math.isclose(kbps(BC.coord_bits(COUNTS, ("M1",))), 0.2943, abs_tol=5e-4)
    assert math.isclose(kbps(BC.coord_bits(COUNTS, ("M2",))), 10.443, abs_tol=5e-3)
    assert math.isclose(kbps(BC.coord_bits(COUNTS, ("M3",))), 3.658, abs_tol=5e-3)
    assert BC.coord_bits(COUNTS, ("M1", "M3")) == BC.coord_bits(COUNTS, ("M1",)) + BC.coord_bits(COUNTS, ("M3",))
    assert BC.coord_bits(COUNTS, ()) == 0.0


def test_pose_broadcast_is_64_bit_per_receiver_frame_and_unicast_is_x5():
    f = REC["frames"]
    assert BC.pose_bits_scene(f, "charged", True) == 64 * f
    assert BC.pose_bits_scene(f, "unicast", True) == 5 * 64 * f
    assert BC.pose_bits_scene(f, "cc", True) == 0.0
    assert BC.pose_bits_scene(f, "charged", False) == 0.0        # S does not read poses
    assert BC.pose_bits_scene(f, "charged_all", False) == 64 * f
    # 0.128 kbit/s per UAV at 2 Hz: 64 bit x 2 frames/s
    assert math.isclose(64 * 2 / 1000, 0.128)


def test_ack_is_16_bit_per_delivered_packet_and_legacy_default():
    c = BC.components(REC, COUNTS, "S", "cc", "none")
    assert c["ack"] == 16 * 95 and c["msg"] == 9120 and c["pose"] == 0 and c["coord"] == 0
    r2 = dict(REC, ack_bits=1000)                                # lossy-regime arms log ack_bits
    assert BC.components(r2, COUNTS, "S", "cc", "none")["ack"] == 1000


def test_method_charging_matrix():
    ch = BC.components(REC, COUNTS, "SAB", "charged", "declared")
    assert ch["pose"] == 64 * 100 and ch["coord"] == BC.coord_bits(COUNTS, ("M1",))
    cen = BC.components(REC, COUNTS, "q3u", "charged", "declared")
    assert cen["pose"] == 0 and cen["coord"] == BC.coord_bits(COUNTS, ("M2", "M3"))
    assert BC.components(REC, COUNTS, "q3u", "charged", "colocated")["coord"] == BC.coord_bits(COUNTS, ("M2",))
    sc = BC.components(REC, COUNTS, "SC", "cc", "declared")
    assert sc["coord"] == BC.coord_bits(COUNTS, ("M1", "M3"))
    assert BC.METHODS["greedy"]["cls"] == BC.METHODS["q3u"]["cls"] == BC.METHODS["q3uc"]["cls"] == "centralised"
    assert BC.METHODS["S"]["cls"] == "sender-side" and BC.METHODS["SC"]["cls"].startswith("privileged")


def test_unit_conversion_tx_equals_existing_rate_axis_and_rx_changes_only_pose():
    c = BC.components(REC, COUNTS, "SG", "charged", "declared")
    tx = {k: kbps(v) for k, v in c.items()}
    assert math.isclose(tx["msg"], 9120 / 43.5 / 1000)               # = bits / rx_time of the earlier reports
    rx = BC.to_rx_unit(tx)
    assert rx["msg"] == tx["msg"] and rx["ack"] == tx["ack"] and rx["pose"] == 4 * tx["pose"] and rx["coord"] == 0.0


def test_budget_value_interpolates_caps_and_marks_infeasible():
    xs, ys = [0.5, 0.2, 1.0], [0.20, 0.10, 0.30]                     # unsorted on purpose
    v, cap = BC.budget_value(xs, ys, [0.1, 0.2, 0.35, 1.0, 5.0])
    assert np.isnan(v[0]) and not cap[0]                             # below the cheapest operating point
    assert math.isclose(v[1], 0.10) and math.isclose(v[2], 0.15)
    assert math.isclose(v[3], 0.30) and not cap[3]
    assert math.isclose(v[4], 0.30) and cap[4]                       # budget not binding: top point, flagged


def test_total_is_sum_of_components():
    for t in BC.TEL:
        for cr in BC.CRD:
            for m in BC.METHODS:
                c = BC.components(REC, COUNTS, m, t, cr)
                assert set(c) == {"msg", "ack", "pose", "coord"} and all(v >= 0 for v in c.values())
