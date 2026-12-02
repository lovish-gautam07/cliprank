import numpy as np

from cliprank.reframe import Key, crop_x, focus, plan, shot_bounds, track
from cliprank.render import filter_graph


def moving_square(x0: int, n: int = 8, w: int = 320, h: int = 180, speed: int = 2) -> np.ndarray:
    """Grey frames with a bright square sliding right by `speed` pixels a frame, from column x0."""
    f = np.full((n, h, w), 40.0, np.float32)
    for i in range(n):
        f[i, 70:110, x0 + speed * i: x0 + speed * i + 30] = 220.0
    return f


def test_a_hard_cut_starts_a_new_shot():
    f = np.concatenate([np.full((5, 18, 32), 20.0), np.full((6, 18, 32), 200.0)]).astype(np.float32)
    assert shot_bounds(f) == [(0, 5), (5, 11)]
    assert shot_bounds(np.zeros((0, 18, 32), np.float32)) == []


def test_the_window_goes_to_where_things_move():
    assert focus(moving_square(20), 0.45) < 0.4      # action on the left
    assert focus(moving_square(260), 0.45) > 0.6     # action on the right
    assert focus(moving_square(20), 1.0) == 0.5      # window as wide as the frame


def test_the_window_follows_a_subject_walking_across():
    keys = track(moving_square(10, n=40, speed=6), 0.316)   # 10 s at 4 fps, left to right
    assert keys[0].cut and not any(k.cut for k in keys[1:])
    centres = [k.centre for k in keys]
    assert centres[1] < 0.35 and centres[-1] > 0.6 and centres == sorted(centres)


def test_crop_x_holds_before_a_cut_and_pans_within_a_shot():
    keys = [Key(0, 0.3, cut=True), Key(1.0, 0.3), Key(2.0, 0.5), Key(5.0, 0.8, cut=True)]
    assert crop_x(keys) == ("max(0,min(iw-ow,(if(lt(t,1.0),0.3,if(lt(t,2.0),0.3+(0.200)*(t-1.0)/1.00,"
                            "if(lt(t,5.0),0.5,0.8))))*iw-ow/2))")
    assert crop_x([Key(0, 0.5, cut=True)]) == "max(0,min(iw-ow,(0.5)*iw-ow/2))"


def test_plan_on_a_real_video(tiny_video):
    keys = plan(str(tiny_video), 0.5, 2.0, 9 / 16)
    assert keys and keys[0].t == 0.0 and keys[0].cut
    assert all(0.0 <= k.centre <= 1.0 for k in keys)


def test_smart_layouts_crop_where_told():
    x = "max(0,min(iw-ow,(0.2)*iw-ow/2))"
    g = filter_graph("smart", "c.ass", 10.0, crop_x=x)
    assert f"crop=w='min(iw,ih*4/5)':h=ih:x='{x}':y=0" in g and "overlay=(W-w)/2:300" in g
    full = filter_graph("smartfull", "c.ass", 10.0, crop_x=x)
    assert f"crop=w='min(iw,ih*9/16)':h=ih:x='{x}':y=0" in full and "overlay" not in full
