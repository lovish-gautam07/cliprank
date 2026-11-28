from research.bench_whisper import videos_allowed


def test_speed_1_gives_65_videos():
    # floor(25 * 1.0 / 0.375) = 66, rounded down to a multiple of 5
    assert videos_allowed(1.0) == 65


def test_fast_machine_is_capped_at_80():
    assert videos_allowed(2.0) == 80
    assert videos_allowed(10.0) == 80


def test_slow_machine_stays_a_multiple_of_5():
    assert videos_allowed(0.5) == 30
    assert videos_allowed(0.5) % 5 == 0
