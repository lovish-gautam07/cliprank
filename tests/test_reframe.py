import numpy as np

from cliprank.reframe import Shot, crop_x, focus, plan, shot_bounds
from cliprank.render import filter_graph


def moving_square(x0: int, n: int = 8, w: int = 320, h: int = 180) -> np.ndarray:
    """Grey frames with a bright square sliding a little to the right, starting at column x0."""
    f = np.full((n, h, w), 40.0, np.float32)
    for i in range(n):
        f[i, 70:110, x0 + 2 * i: x0 + 2 * i + 30] = 220.0
    return f


def test_a_hard_cut_starts_a_new_shot():
    f = np.concatenate([np.full((5, 18, 32), 20.0), np.full((6, 18, 32), 200.0)]).astype(np.float32)
    assert shot_bounds(f) == [(0, 5), (5, 11)]
    assert shot_bounds(np.zeros((0, 18, 32), np.float32)) == []


def test_the_window_goes_to_where_things_move():
    assert focus(moving_square(20), 0.45) < 0.4      # action on the left
    assert focus(moving_square(260), 0.45) > 0.6     # action on the right
    assert focus(moving_square(20), 1.0) == 0.5      # window as wide as the frame


def test_crop_x_switches_position_at_each_cut():
    x = crop_x([Shot(0, 9.75, 0.69), Shot(9.75, 17.5, 0.17), Shot(17.5, 23, 0.23)])
    assert x == ("if(lt(t,9.75),max(0,min(iw-ow,0.69*iw-ow/2)),"
                 "if(lt(t,17.50),max(0,min(iw-ow,0.17*iw-ow/2)),max(0,min(iw-ow,0.23*iw-ow/2))))")
    assert crop_x([Shot(0, 5, 0.5)]) == "max(0,min(iw-ow,0.5*iw-ow/2))"


def test_plan_on_a_real_video(tiny_video):
    shots = plan(str(tiny_video), 0.5, 2.0)
    assert shots and all(0.0 <= s.centre <= 1.0 for s in shots)
    assert shots[0].start == 0.0 and shots[-1].end <= 2.0 + 1e-6


def test_smart_layout_crops_a_4_5_window_where_told():
    g = filter_graph("smart", "c.ass", 10.0, crop_x="max(0,min(iw-ow,0.2*iw-ow/2))")
    assert "crop=w='min(iw,ih*4/5)':h=ih:x='max(0,min(iw-ow,0.2*iw-ow/2))':y=0" in g
    assert "scale=1080:1350" in g and "overlay=(W-w)/2:300" in g
