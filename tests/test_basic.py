from trafficcount import synth
from trafficcount.pipeline import run
from trafficcount.tracker import Tracker


def test_tracker_keeps_identity():
    t = Tracker()
    ids = set()
    for i in range(10):
        act = t.step([(100, 100 + 6 * i, 50, 100)])
        ids |= {a.id for a in act}
    assert len(ids) == 1


def test_counts_close_to_truth():
    r = run(synth.generate(300, 3), synth.H // 2)
    t, c = r["ground_truth"], r["counts"]
    assert abs(t["down"] - c["down"]) + abs(t["up"] - c["up"]) <= 2
