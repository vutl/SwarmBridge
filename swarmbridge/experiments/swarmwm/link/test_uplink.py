"""Unit tests for the SwarmWM uplink (R7): causal delivery, fragmentation, ARQ, expiry, out-of-order arrival,
controller latency, CRN determinism, accounting, equality with Paper A's bler / cqi_for.
Run: python test_uplink.py   (plain asserts; pytest-compatible)."""
import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uplink as U  # noqa: E402

POS = np.array([[50.0 * k, 30.0, 60.0] for k in range(5)])


def mk(cfg=None, seed=0, n_frames=6):
    up = U.Uplink(dict(dict(K=5, M=2, frame_s=0.2), **(cfg or {})), seed=seed, n_frames=n_frames)
    up.set_positions(0, POS)
    return up


def msgs(k, n, bits, t=0.0, life=1.0, start=0):
    return [U.Message(mid=1000 * k + start + i, src=k, bits=bits, t_created=t, expiry=t + life) for i in range(n)]


def test_bler_matches_paper_a():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "uav_semcom"))
    try:
        import env_la as LA  # needs Paper A deps (gym); skip if unavailable
    except Exception as e:
        print("  (skipped: Paper A env not importable here:", type(e).__name__, ")")
        return
    for s in np.linspace(-10, 25, 36):
        assert LA.cqi_for(s) == U.cqi_for(s)
        for i in range(15):
            assert abs(LA.bler(s, i) - U.bler(s, i)) < 1e-12


def test_bler_shape():
    for i in range(15):
        assert abs(U.bler(U.CQI_THR_DB[i], i) - 0.1) < 1e-12
        assert U.bler(U.CQI_THR_DB[i] + 3, i) < U.bler(U.CQI_THR_DB[i], i) < U.bler(U.CQI_THR_DB[i] - 3, i)
    assert U.cqi_for(-20) == 0 and U.cqi_for(30) == 14


def test_causal_delivery_times_and_ledger():
    up = mk()
    q = [msgs(k, 3, 2000) for k in range(5)]
    up.submit(q, [0, 1, 0, 1, 0], t_decision=0.0)
    fin = up.run_frame(0)
    led = U.Ledger()
    led.add(fin)
    for m in fin:
        if m.status == "delivered":
            assert m.t_delivered > m.t_created
            # delivered at a block end
            assert abs(m.t_delivered / up.c["tb"] - round(m.t_delivered / up.c["tb"])) < 1e-9
    for t in (0.0, 0.05, 0.1, 0.2):
        assert all(m.t_delivered <= t + 1e-12 for m in led.available(t))
    assert len(led.available(-1.0)) == 0


def test_fragmentation_multi_block():
    up = mk(dict(K=5, M=5))
    big = U.Message(mid=1, src=0, bits=200000, t_created=0.0, expiry=5.0)
    up.submit([[big], [], [], [], []], [0, None, None, None, None], 0.0)
    for f in range(6):
        up.run_frame(f)
        if big.status == "delivered":
            break
    # 200 kbit at <= 5.55 b/s/Hz x 200 kHz x 10 ms = 11.1 kbit per block -> needs >= 18 blocks
    assert big.status == "delivered"
    assert big.t_delivered >= 18 * up.c["tb"] - 1e-9
    assert up.acct["blocks"][0] >= 18


def test_arq_atomic_codeword():
    # force NACKs: bias the reports by +15 dB so the MCS is far too high -> most blocks fail; failed blocks commit nothing
    up = mk(dict(cqi_bias=8.0, olla_step=0.0))
    far = POS.copy(); far[0] = (1200.0, 0.0, 60.0)    # mid-range SNR (~16 dB), so the biased MCS overshoots
    up.set_positions(0, far)
    m = U.Message(mid=1, src=0, bits=100000, t_created=0.0, expiry=5.0)
    up.submit([[m], [], [], [], []], [0, None, None, None, None], 0.0)
    up.run_frame(0)
    a = up.acct
    assert a["nacks"][0] > 0
    assert a["good_bits"][0] + a["header_bits"][0] <= a["tx_bits"][0]
    # good bits only from ACKed blocks: equals committed payload
    assert a["good_bits"][0] == m.sent


def test_expiry_drop_and_airtime_charged():
    up = mk(dict(B_total=2e4))            # tiny bandwidth: message cannot finish before expiry
    m = U.Message(mid=1, src=0, bits=50000, t_created=0.0, expiry=0.1)
    up.submit([[m], [], [], [], []], [0, None, None, None, None], 0.0)
    up.run_frame(0)
    assert m.status == "expired" and m.t_delivered is None
    assert up.acct["air_s"][0] > 0 and m in up.log
    assert abs(up.acct["air_s"][0] - 0.1) < 1e-9   # transmitted until expiry, then stopped (empty queue)


def test_out_of_order_arrival():
    # an older message from a slow UAV can arrive after a newer one from a fast UAV; the ledger keeps both, sorted by
    # delivery time, each with its creation time
    up = mk(dict(K=5, M=5))
    old = U.Message(mid=1, src=0, bits=400000, t_created=0.0, expiry=5.0)
    up.submit([[old], [], [], [], []], [0, None, None, None, None], 0.0)
    up.run_frame(0)
    new = U.Message(mid=2, src=1, bits=500, t_created=0.2, expiry=5.0)
    up.submit([[old], [new], [], [], []], [0, 1, None, None, None], 0.2)
    led = U.Ledger()
    for f in range(1, 6):
        led.add(up.run_frame(f))
    got = led.available(10.0)
    assert [m.mid for m in got][:2] == [2, 1] and got[0].t_created > got[1].t_created


def test_controller_latency_delays_activation():
    up0, up1 = mk(seed=3), mk(seed=3)
    for up, lat in ((up0, 0.0), (up1, 0.035)):
        up.submit([msgs(0, 1, 500), [], [], [], []], [0, None, None, None, None], 0.0, latency_s=lat)
        up.run_frame(0)
    d0 = [m for m in up0.log if m.status == "delivered"][0].t_delivered
    d1 = [m for m in up1.log if m.status == "delivered"][0].t_delivered
    assert d1 >= d0 + 0.04 - 1e-9            # 35 ms -> activation at block 4 (40 ms)


def test_crn_determinism_and_cancellation():
    def run(seed):
        up = mk(seed=seed)
        up.submit([msgs(k, 4, 3000) for k in range(5)], [0, 1, 0, 1, 0], 0.0)
        up.run_frame(0)
        return [(m.mid, m.status, m.t_delivered) for m in up.log], up.acct["nacks"].copy()
    a, b, c = run(7), run(7), run(8)
    assert a[0] == b[0] and (a[1] == b[1]).all()
    # cancellation: a resubmitted queue without a message cancels it
    up = mk()
    q = msgs(0, 3, 50000)
    up.submit([q, [], [], [], []], [0, None, None, None, None], 0.0)
    up.run_frame(0)
    up.submit([q[:1], [], [], [], []], [0, None, None, None, None], 0.2)
    up.run_frame(1)
    st = {m.mid: m.status for m in up.log}
    assert all(st.get(m.mid) in ("cancelled", "delivered") for m in q[1:])


def test_interference_lowers_goodput():
    def good(chans):
        up = mk(seed=11)
        up.submit([msgs(k, 40, 4000, life=5.0) for k in range(5)], chans, 0.0)
        for f in range(3):
            up.run_frame(f)
        return up.acct["good_bits"].sum(), up.acct["nacks"].sum()
    g_alone, _ = good([0, None, None, None, None])
    g_share, n_share = good([0, 0, 0, 0, 0])
    up = mk(seed=11)
    assert n_share > 0
    # five UAVs on one channel: per-UAV goodput falls below the single-UAV goodput
    assert g_share / 5 < g_alone


def test_accounting_identity():
    up = mk(seed=5)
    up.submit([msgs(k, 5, 2500) for k in range(5)], [0, 1, 0, 1, None], 0.0)
    for f in range(3):
        up.run_frame(f)
    a = up.acct
    delivered = [m for m in up.log if m.status == "delivered"]
    assert sum(m.bits for m in delivered) <= a["good_bits"].sum() + 1e-9
    assert (a["good_bits"] + a["header_bits"] <= a["tx_bits"] + 1e-9).all()
    assert a["air_s"][4] == 0                         # no channel -> no airtime
    assert all(m.hdr == up.c["header_bits"] for m in delivered)


def test_observe_is_causal():
    up = mk(seed=2)
    o = up.observe()
    assert all(x["report_age"] is None for x in o)    # no report before any transmission
    up.submit([msgs(0, 30, 3000, life=5.0), [], [], [], []], [0, None, None, None, None], 0.0)
    up.run_frame(0)
    o = up.observe()
    assert o[0]["report_age"] >= 1 + up.c["fb_delay_blocks"]
    assert set(o[0]) == {"report_db", "report_age", "olla", "nack10", "queued_bits"}


def test_irregular_frame_times():
    ft = [0.0, 0.75, 0.95, 1.55, 1.95]                # UAV3D-like irregular steps
    up = U.Uplink(dict(K=5, M=2), seed=4, n_frames=4, frame_times=ft)
    up.set_positions(0, POS)
    up.submit([msgs(0, 200, 4000, life=10.0), [], [], [], []], [0, None, None, None, None], 0.0)
    for f in range(4):
        up.set_positions(f, POS)
        up.run_frame(f)
        assert abs(up.block * up.c["tb"] - ft[f + 1]) < 1e-9
    assert abs(up.acct["air_s"][0] - 1.95) < 1e-9 or not up.queue[0]


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print(f"{n} tests passed")
