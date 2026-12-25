import json
from pathlib import Path
import numpy as np
import pytest
from src.sparse.core import KF, Profile, observe, associate, validate
from src.sparse.engine import Memory, Schedule
from src.sparse.eval import events


c = validate(json.loads(Path("config/sparse.json").read_text()))
b = np.array([10.0, 10.0, 30.0, 30.0])


def new():
    return KF(b, 0.0, 1)


@pytest.mark.parametrize(
    "steps", [[0.04] * 12, [0.033, 0.083, 0.02, 0.15], [0.01] * 30 + [2.0]]
)
def test_irregular_constant(steps):
    q = new()
    q.x[4] = 100
    for dt in steps:
        q.predict(q.t + dt)
    assert q.x[0] == pytest.approx(20 + 100 * q.t)


@pytest.mark.parametrize("velocity", [[25.0, 0], [0.0, -40.0], [50.0, -10.0]])
def test_acceleration_turn(velocity):
    q = new()
    q.x[4] = 30
    q.predict(0.1)
    assert q.correct(np.array(velocity), 100, 13.816, True)
    assert np.linalg.norm(q.x[4:6] - velocity) < 1


def test_invalid_flow_and_duplicate():
    q = new()
    q.predict(0.04)
    x = q.x.copy()
    assert not q.correct(np.array([1e5, 0]), 100, 13.816, True)
    assert np.array_equal(q.x, x)
    with pytest.raises(ValueError):
        q.correct(np.zeros(2), 100, 10, True)
    with pytest.raises(ValueError):
        q.predict(0.04)


@pytest.mark.parametrize("value", [-1, np.nan, np.inf])
def test_covariance(value):
    q = new()
    q.P[0, 0] = value
    with pytest.raises(ValueError):
        q.predict(0.03)


def test_occlusion_reacquire():
    q = new()
    q.x[4] = 10
    for i in range(1, 20):
        q.predict(i * 0.02)
    assert q.correct(np.array([24, 20, 20, 20]), 4, 18)
    assert q.x[0] == pytest.approx(24, abs=0.01)


def test_texture_loss():
    im = np.zeros((60, 60), np.uint8)
    r = observe({1: new()}, im, im, None, c, Profile(), 2)[1]
    assert not r["valid_observation"] and r["estimated_dx"] is None


def test_zero_iou_allowed():
    q = new()
    q.predict(0.2)
    assert associate([q], [b + [22, 0, 22, 0]], c) == [(0, 0)]
    assert not associate([q], [b + 500], c)
    assert not associate([q], [b + [22, 0, 22, 0]], dict(c, association="iou"))


@pytest.mark.parametrize(
    "case,expected", [("broken", 1), ("parallel", 2), ("tail", 2), ("park", 0)]
)
def test_memory(case, expected):
    mem = Memory(c, 0)
    for k in (1, 2):
        t = 0.1 * (k - 1)
        y = 50 if k == 2 and case == "parallel" else 0
        for j in range(2):
            box = b + np.array([j * 2, y, j * 2, y])
            mem.add(k, box, t + j * 0.05 if case != "tail" else j * 0.05)
        mem.cross(k, box, k, t + 0.05, 0 if case == "park" else 1, 2, y, "YOLO")
    assert len(mem.events) == expected


@pytest.mark.parametrize("fps", [25, 30, 12.5])
def test_schedules(fps):
    for adaptive in (False, True):
        s = Schedule(5, 0, adaptive, c)
        times = []
        for i in range(int(fps * 10)):
            t = i / fps
            if s.decide(t, {}, 0, 100)[0]:
                times.append(t)
            assert s.calls <= 1 + t * 5 + 1e-6
        assert max(np.diff(times)) <= 0.6 + 1 / fps
        if not adaptive:
            assert len(times) == 50


def test_pairing():
    pred = [dict(timestamp=1, direction=1, crossing_position=50)] * 2
    r = events(pred, [(1, 1, 50), (2, -1, 50)], 100)
    assert (r["TP"], r["FP"], r["FN"], r["Duplicate"]) == (1, 1, 1, 1)
    assert events([], [], 100)["F1"] is None
