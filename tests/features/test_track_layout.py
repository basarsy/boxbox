import json
import math

import numpy as np
import pandas as pd
import pytest

from boxbox.features.track_layout import (
    build_layout,
    layout_from_dict,
    layout_to_dict,
)

L = 1000.0
R = L / (2 * math.pi)


def _lap(speed_fn=None, throttle_fn=None, drs_fn=None, radius_fn=None, d0=0.0, d1=L, step=2.0):
    d = np.arange(d0, d1, step)
    r = np.array([radius_fn(x) if radius_fn else R for x in d])
    ang = 2 * math.pi * d / L
    return pd.DataFrame(
        {
            "driver": "AAA",
            "lap": 1,
            "t": d / 50.0,
            "dist_m": d,
            "x": r * np.cos(ang),
            "y": r * np.sin(ang),
            "speed": [speed_fn(x) if speed_fn else 250.0 for x in d],
            "throttle": [throttle_fn(x) if throttle_fn else 100.0 for x in d],
            "brake": False,
            "drs": [drs_fn(x) if drs_fn else 0 for x in d],
        }
    )


CORNERS = pd.DataFrame({"number": [1, 2], "letter": ["", "a"], "dist_m": [100.0, 500.0]})
EMPTY: list = []


def _build(ref, **kw):
    args = {
        "corners": CORNERS,
        "in_laps": EMPTY,
        "out_laps": EMPTY,
        "drs_laps": EMPTY,
        "xy_scale": 1.0,
    }
    args.update(kw)
    return build_layout(ref, **args)


def test_mini_sectors_cover_lap_without_gaps():
    lay = _build(_lap())
    assert len(lay.mini_sectors) == 25
    assert lay.mini_sectors[0].start_m == 0
    assert lay.mini_sectors[-1].end_m == lay.lap_length_m
    for a, b in zip(lay.mini_sectors, lay.mini_sectors[1:]):
        assert a.end_m == b.start_m
    assert [c.number for c in lay.corners] == [1, 2]


def test_sector_kinds():
    # sectors are 40 m: 0 straight, 1 slow, 2 traction (after slow), 3 medium, 4 fast
    def speed(d):
        return {1: 80.0, 2: 150.0, 3: 150.0, 4: 250.0}.get(int(d // 40), 250.0)

    def throttle(d):
        return 100.0 if int(d // 40) == 0 else 60.0

    lay = _build(_lap(speed, throttle))
    kinds = [s.kind for s in lay.mini_sectors]
    assert kinds[0] == "straight"
    assert kinds[1] == "slow"
    assert kinds[2] == "traction"
    assert kinds[3] == "medium"
    assert kinds[4] == "fast"


def test_pit_entry_and_exit_from_deviation():
    ins = [_lap(radius_fn=lambda d: R + 40 if d >= 950 else R)]
    outs = [_lap(radius_fn=lambda d: R + 40 if d < 120 else R)]
    lay = _build(_lap(), in_laps=ins, out_laps=outs)
    assert abs(lay.pit_entry_m - 950) <= 5
    assert abs(lay.pit_exit_m - 120) <= 5


def test_no_pit_laps_gives_nan_and_null_json():
    lay = _build(_lap())
    assert math.isnan(lay.pit_entry_m) and math.isnan(lay.pit_exit_m)
    d = layout_to_dict(lay)
    assert d["pit_entry_m"] is None and d["pit_exit_m"] is None
    json.dumps(d)
    back = layout_from_dict(d)
    assert math.isnan(back.pit_entry_m) and math.isnan(back.pit_exit_m)


def test_xy_scale_default_converts_decimetres():
    ref = _lap()
    ref[["x", "y"]] *= 10
    lay = build_layout(ref, CORNERS, EMPTY, EMPTY, EMPTY)
    assert abs(np.hypot(lay.centre_x, lay.centre_y).mean() - R) < 1e-6


def test_drs_zones_merged():
    on = _lap(drs_fn=lambda d: 12 if 100 <= d < 300 else 0)
    off = _lap()
    lay = _build(_lap(), drs_laps=[on, off])
    assert len(lay.drs_zones) == 1
    s, e = lay.drs_zones[0]
    assert abs(s - 100) <= 5 and abs(e - 300) <= 5


def test_no_drs_data_gives_empty_zones():
    nan = _lap(drs_fn=lambda d: float("nan"))
    assert _build(_lap(), drs_laps=[nan]).drs_zones == []
    assert _build(_lap()).drs_zones == []


def test_layout_json_round_trip():
    lay = _build(
        _lap(),
        in_laps=[_lap(radius_fn=lambda d: R + 40 if d >= 950 else R)],
        out_laps=[_lap(radius_fn=lambda d: R + 40 if d < 120 else R)],
        drs_laps=[_lap(drs_fn=lambda d: 12 if 100 <= d < 300 else 0)],
    )
    back = layout_from_dict(json.loads(json.dumps(layout_to_dict(lay))))
    assert back.lap_length_m == lay.lap_length_m
    assert back.corners == lay.corners
    assert back.mini_sectors == lay.mini_sectors
    assert back.drs_zones == lay.drs_zones
    assert back.pit_entry_m == lay.pit_entry_m
    np.testing.assert_allclose(back.centre_x, lay.centre_x)
    np.testing.assert_allclose(back.centre_dist, lay.centre_dist)


def test_pit_lane_close_to_track_up_to_the_line_is_detected():
    # a pit lane only 15 m from the racing line that runs on to the start/finish line
    ins = [_lap(radius_fn=lambda d: R + 15 if d >= 940 else R)]
    outs = [_lap(radius_fn=lambda d: R + 15 if d < 130 else R)]
    lay = _build(_lap(), in_laps=ins, out_laps=outs)
    assert abs(lay.pit_entry_m - 940) <= 5
    assert abs(lay.pit_exit_m - 130) <= 5


def test_deviation_measured_to_segments_not_vertices():
    from boxbox.features.track_layout import _deviation

    cx = np.array([0.0, 100.0, 200.0])
    cy = np.zeros(3)
    lap = pd.DataFrame({"x": [50.0, 150.0], "y": [0.0, 3.0], "dist_m": [50.0, 150.0]})
    _, dev = _deviation(lap, cx, cy, 1.0)
    assert dev == pytest.approx([0.0, 3.0])


def test_nan_in_reference_xy_does_not_poison_pit_detection():
    ref = _lap()
    ref.loc[10, ["x", "y"]] = np.nan
    ins = [_lap(radius_fn=lambda d: R + 40 if d >= 950 else R)]
    outs = [_lap(radius_fn=lambda d: R + 40 if d < 120 else R)]
    lay = _build(ref, in_laps=ins, out_laps=outs)
    assert abs(lay.pit_entry_m - 950) <= 5
    assert abs(lay.pit_exit_m - 120) <= 5


def test_nan_in_pit_lap_samples_is_ignored():
    ins = [_lap(radius_fn=lambda d: R + 40 if d >= 950 else R)]
    ins[0].loc[5, ["x", "y"]] = np.nan
    lay = _build(_lap(), in_laps=ins)
    assert abs(lay.pit_entry_m - 950) <= 5


def test_drs_zone_found_when_only_a_minority_of_laps_open_it():
    # DRS only opens for cars in traffic: ~20% of samples in the zone, none elsewhere
    laps = [_lap(drs_fn=lambda d, i=i: 12 if (100 <= d < 300 and i % 5 == 0) else 0) for i in range(10)]
    laps += [_lap(drs_fn=lambda d, i=i: 12 if (100 <= d < 300 and i % 5 == 0) else 0) for i in range(10)]
    lay = _build(_lap(), drs_laps=laps)
    assert len(lay.drs_zones) == 1
    s, e = lay.drs_zones[0]
    assert abs(s - 100) <= 5 and abs(e - 300) <= 5


def test_drs_zone_holes_closed_and_slivers_dropped():
    # a 10 m hole inside the zone and an isolated 10 m blip elsewhere
    def f(d):
        if 100 <= d < 300 and not 190 <= d < 200:
            return 12
        return 12 if 700 <= d < 710 else 0

    lay = _build(_lap(), drs_laps=[_lap(drs_fn=f)])
    assert len(lay.drs_zones) == 1
    s, e = lay.drs_zones[0]
    assert abs(s - 100) <= 5 and abs(e - 300) <= 5


def test_stray_drs_samples_give_no_zones():
    # a handful of open samples (fraction < 0.2 in the busiest bin) is noise, not a zone
    laps = [_lap(drs_fn=lambda d, i=i: 12 if (100 <= d < 300 and i == 0) else 0) for i in range(20)]
    assert _build(_lap(), drs_laps=laps).drs_zones == []


def test_pit_lane_within_10m_of_the_racing_line_is_detected():
    # Montreal/Shanghai: the pit lane runs ~6-7 m beside the racing line, under the 10 m default
    ins = [_lap(radius_fn=lambda d: R + 6 if d >= 940 else R)]
    outs = [_lap(radius_fn=lambda d: R + 6 if d < 130 else R)]
    lay = _build(_lap(), in_laps=ins, out_laps=outs)
    assert abs(lay.pit_entry_m - 940) <= 5
    assert abs(lay.pit_exit_m - 130) <= 5


def test_pit_exit_waits_for_a_pit_lane_that_hugs_the_racing_line():
    # Monaco: the out-lap starts 12 m out, then runs 4 m beside the line until the pit exit
    outs = [_lap(radius_fn=lambda d: R + 12 if d < 4 else (R + 4 if d < 200 else R))]
    lay = _build(_lap(), out_laps=outs)
    assert abs(lay.pit_exit_m - 200) <= 5


def test_in_laps_with_no_sample_on_the_racing_line_do_not_give_an_entry_of_zero():
    # 2024 R8 (lap 1 red flag): most in-laps have almost no telemetry on the racing line
    off_line = _lap(radius_fn=lambda d: R + 40)
    good = _lap(radius_fn=lambda d: R + 40 if d >= 950 else R)
    lay = _build(_lap(), in_laps=[off_line, off_line, good])
    assert abs(lay.pit_entry_m - 950) <= 5
