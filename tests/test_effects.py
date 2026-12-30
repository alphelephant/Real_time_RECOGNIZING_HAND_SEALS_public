# Tests the jutsu effects: every jutsu in the table gets its own look, and every look plays to the
# end on a camera-sized frame (with and without hands) without errors.
import numpy as np
import pytest

from effects import KEYWORDS, STYLES, JutsuEffect, style_for
from jutsu import load_table
from schema import HandPose


def test_every_jutsu_in_the_table_has_its_own_variant():
    looks = {}
    for name in load_table():
        assert any(k in name for k, _, _ in KEYWORDS), f"{name}: no keyword, would get a default look"
        element, variant = style_for(name)
        assert variant in STYLES[element].VARIANTS
        looks.setdefault((element, variant), []).append(name)
    assert all(len(v) == 1 for v in looks.values()), looks


def test_unknown_names_fall_back_by_element():
    assert style_for("水遁‧新術") == ("water", "wave")
    assert style_for("雷遁‧新術") == ("lightning", "chidori")
    assert style_for("影分身") == ("fire", "ball")


def test_every_variant_has_a_draw_method():
    for cls in STYLES.values():
        for v in cls.VARIANTS:
            assert callable(getattr(cls, f"_{v}", None)), f"{cls.__name__} has no _{v}"


@pytest.mark.parametrize("key, element, variant", KEYWORDS)
@pytest.mark.parametrize("anchor", [(300.0, 220.0), None])
def test_effect_plays_to_the_end(key, element, variant, anchor):
    rng = np.random.default_rng(0)
    bg = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    fx = JutsuEffect(seed=0)
    fx.start(f"X遁‧{key}", 0.0, anchor)
    assert fx.active and (fx.element, fx.variant) == (element, variant)
    t = 0.0
    while t < JutsuEffect.DURATION + 0.2:
        view = bg.copy()
        moving = None if anchor is None else (anchor[0] + 40 * np.sin(t), anchor[1])
        fx.draw(view, t, moving, None if anchor is None else 400)
        assert view.shape == bg.shape and view.dtype == np.uint8
        t += 1 / 12                                     # about WiLoR's frame rate
    assert not fx.active


def test_hands_center_is_mirrored_pixels():
    from app import hands_center

    lm = np.zeros((21, 3))
    lm[:, 0], lm[:, 1] = 0.25, 0.5
    assert hands_center(HandPose(0, left=lm), (640, 480)) == pytest.approx((480.0, 240.0))
    assert hands_center(HandPose(0), (640, 480)) is None


def test_compact_overlays_draw_on_the_view():
    from app import STRIP_H, draw_strip, draw_top3
    from schema import SealEvent

    view = np.zeros((480, 640, 3), np.uint8)
    classes = ["rat", "ox", "no_seal", "transition"]
    draw_top3(view, classes, np.array([0.1, 0.6, 0.2, 0.1]), "29.9 FPS  hand 17  cnn 1.6  lag 22ms")
    draw_top3(view, classes, None, "29.9 FPS")
    trail = [SealEvent(s, 0, 0, 1.0) for s in ["snake", "ram", "monkey", "boar", "horse", "tiger"] * 2]
    strip = np.zeros((STRIP_H, 640, 3), np.uint8)
    draw_strip(strip, trail, 3, False)
    assert strip.any() and view[:100, 400:].any()


@pytest.mark.parametrize("scores, passed", [([95, 88, None, 90], True), ([40, 55, 70, 30], False),
                                            ([None, None, None, None], True)])
def test_jutsu_result_title_and_scores(scores, passed):
    import coach
    from app import JutsuResult
    from schema import SealEvent

    events = [SealEvent(s, 0, 0, 1.0) for s in ["snake", "dragon", "hare", "tiger"]]
    score = coach.jutsu_score(scores, 4000)
    assert score.passed == passed
    res = JutsuResult()
    res.start("火遁‧龍火", events, score, now=0.0)
    assert res.shown(1.0) is (None if all(s is None for s in scores) else score)
    assert res.shown(JutsuResult.SHOW_S + 0.1) is None
    bg = np.full((480, 640, 3), 128, np.uint8)
    view = bg.copy()
    res.draw(view, 1.0)
    changed = (view != bg).any(axis=2)
    if passed:
        assert not changed.any()                                 # the scores are in 已結印, not on the view
    else:
        assert changed[int(480 * JutsuResult.TITLE_Y), 260:380].any()    # 結印失敗 in the middle ...
        view = bg.copy()
        res.draw(view, JutsuResult.TITLE_S + 0.1)                # ... for TITLE_S
        assert (view == bg).all()


NINE = ["tiger", "ox", "monkey", "hare", "rat", "boar", "bird", "ox", "horse"]      # 水遁．大瀑布


def _red(img):
    return (img[..., 2] > 200) & (img[..., 1] < 120)


def _green(img):
    return (img[..., 1] > 170) & (img[..., 2] < 120) & (img[..., 0] < 120)


def test_panel_shows_each_seal_score_under_it():
    import coach
    from app import PANEL_W, SEQ_H, draw_panel, time_text
    from config import CLASSES
    from schema import SealEvent

    h, trail = 480, [SealEvent(s, 0, 0, 1.0) for s in NINE]

    def panel(result):
        canvas = np.full((h, 640 + PANEL_W, 3), 30, np.uint8)
        draw_panel(canvas, 640, CLASSES, None, "", trail, 0, True, result=result)
        return canvas[h - SEQ_H:, 640:]

    result = coach.jutsu_score([95] * 8 + [30], 10800)            # 1.2 s a seal: speed 90
    assert result.passed and time_text(result) == "速度 10.8s"
    seq = panel(result)                                          # passed (gold seals), the last one red
    rows = np.flatnonzero(_red(seq).any(axis=1))
    assert len(rows) and rows.max() < SEQ_H - 44                 # 9 seals fit in 2 lines, above the hold bar
    assert _green(seq[:30, :170]).any()                          # 成功 with the score next to the label
    assert (seq[:30, 190:] > 150).all(axis=2).any()              # the time at the right end
    assert not _red(panel(None)).any() and not _green(panel(None)[:30]).any()    # no result: as before


def test_strip_shows_each_seal_score_after_it():
    import coach
    from app import STRIP_H, draw_strip
    from schema import SealEvent

    trail = [SealEvent(s, 0, 0, 1.0) for s in NINE]
    result = coach.jutsu_score([30] + [95] * 8, 10800)
    strip = np.zeros((STRIP_H, 480, 3), np.uint8)                # narrowest compact view
    draw_strip(strip, trail, 0, True, result=result)
    assert _red(strip).any()                                     # all 9 fit: the first seal was not dropped
    assert _green(strip[:, 480 - 120:]).any()                    # 成功 88分 速度 10.8s at the right end


def test_failed_jutsu_is_red_in_the_strip():
    from app import STRIP_H, draw_strip
    from schema import SealEvent

    trail = [SealEvent(s, 0, 0, 1.0) for s in ["snake", "dragon", "hare", "tiger"]]

    def red(failed):
        strip = np.zeros((STRIP_H, 640, 3), np.uint8)
        draw_strip(strip, trail, 0, True, failed)
        return ((strip[..., 2] > 200) & (strip[..., 1] < 120)).any()

    assert red(True) and not red(False)                          # gold when it passed


def test_time_left_runs_from_letting_go_of_the_last_seal():
    from app import time_left
    from schema import SealEvent

    trail = [SealEvent("snake", 0, 150, 1.0)]
    assert time_left(500, [], 500, 3000) is None                          # no sequence: no timer
    assert time_left(500, trail, 500, 3000) == (1.0, 3.0)                 # still held: full
    assert time_left(2000, trail, 500, 3000) == (0.5, 1.5)                # let go at 500 ms
    assert time_left(2000, trail, None, 3000) == pytest.approx((1150 / 3000, 1.15))   # from confirmation
    assert time_left(9000, trail, 500, 3000) == (0.0, 0.0)


def test_countdown_bar_drains_along_the_strip():
    from app import STRIP_H, draw_strip
    from schema import SealEvent

    trail = [SealEvent("snake", 0, 150, 1.0)]
    for share, color in [(1.0, 1), (0.4, 2), (0.1, 2)]:                  # green, yellow, red
        strip = np.zeros((STRIP_H, 640, 3), np.uint8)
        draw_strip(strip, trail, 1, False, countdown=(share, 3 * share))
        lit = np.flatnonzero(strip[1].any(axis=1))                         # the bar's row
        assert lit.max() == pytest.approx(640 * share, abs=2)
        assert strip[1, 0, color] > 150


@pytest.mark.parametrize("win", [(1920, 1080), (1600, 600), (800, 1000), (640, 702), (4000, 500)])
def test_fill_crop_fills_the_window(win):
    from app import MAX_CUT, STRIP_H, fill_crop

    x0, y0, x1, y1 = fill_crop(640, 480, STRIP_H, win)
    w, h = x1 - x0, y1 - y0
    assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
    assert w >= 640 * (1 - MAX_CUT) - 1 and h >= 480 * (1 - MAX_CUT) - 1   # never more cut away
    assert x0 == 640 - x1 or abs(x0 - (640 - x1)) <= 1    # centred
    if w > 640 * (1 - MAX_CUT) + 1 and h > 480 * (1 - MAX_CUT) + 1:   # not at the limit: the window's shape
        assert abs(w / (h + STRIP_H) - win[0] / win[1]) < 0.01


@pytest.mark.parametrize("win, out", [((1920, 1080), (480, 853)), ((640, 960), (960, 640)),
                                      ((640, 480), (480, 640)), (None, (480, 640))])
def test_letterbox_keeps_proportions(win, out):
    from app import letterbox

    canvas = np.full((480, 640, 3), 200, np.uint8)
    boxed = letterbox(canvas, win)
    assert boxed.shape[:2] == out
    if win:
        assert abs(boxed.shape[1] / boxed.shape[0] - win[0] / win[1]) < 0.01
    assert (boxed == 200).sum() == canvas.size           # the picture itself is untouched


@pytest.mark.parametrize("fps", [8, 12, 30])
def test_swamp_survives_a_water_line_below_the_picture(fps):
    """The swamp's waves can put the water line a few pixels under the picture while it rises or
    drains; the bubbles' range then ran backwards and crashed the app (ValueError, high - low < 0)."""
    key, element, variant = next(k for k in KEYWORDS if k[2] == "swamp")
    bg = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for seed in range(40):
        fx = JutsuEffect(seed=seed)
        fx.start(f"X遁‧{key}", 0.0, None)
        t = 0.0
        while t < JutsuEffect.DURATION + 0.2:
            fx.draw(bg.copy(), t, None, None)
            t += 1 / fps


def test_effect_survives_a_view_size_change():
    # V or resizing the window changes the cropped view while an effect plays
    fx = JutsuEffect(seed=0)
    fx.start("火遁‧豪火滅矢", 0.0, (300.0, 220.0))
    fx.draw(np.zeros((480, 640, 3), np.uint8), 0.5, (300.0, 220.0))
    view = np.zeros((360, 640, 3), np.uint8)
    fx.draw(view, 0.6, (300.0, 160.0))
    assert (fx.style.w, fx.style.h) == (640, 360) and view.any()


def test_anchor_goes_into_the_crop():
    from app import fill_crop, in_crop

    crop = fill_crop(640, 480, 36, (1512, 945))           # compact, full screen 16:10: top and bottom cut
    assert crop[1] > 0
    assert in_crop((320.0, 240.0), crop) == pytest.approx((320.0, 240.0 - crop[1]))
    assert in_crop((320.0, 479.0), crop)[1] == crop[3] - crop[1] - 1    # hands cut away: kept at the edge
    assert in_crop(None, crop) is None
