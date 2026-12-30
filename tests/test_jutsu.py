# Tests JutsuMatcher: correct order, wrong order, and timeout reset.
import pytest

from jutsu import JutsuMatcher, load_table
from schema import SealEvent

TABLE = {"火遁‧龍火": ["snake", "dragon", "hare", "tiger"], "test": ["rat", "ox", "rat", "tiger"]}


def _push_all(m: JutsuMatcher, seals: list[str], gap_ms: int = 500):
    results = []
    for i, s in enumerate(seals):
        r = m.push(SealEvent(s, i * gap_ms - 200, i * gap_ms, 0.9))
        if r is not None:
            results.append(r)
    return results


def test_correct_order_fires_once_and_resets():
    m = JutsuMatcher(TABLE)
    res = _push_all(m, ["snake", "dragon", "hare", "tiger"])
    assert [r.jutsu for r in res] == ["火遁‧龍火"]
    assert [e.seal for e in res[0].events] == ["snake", "dragon", "hare", "tiger"]
    assert res[0].duration_ms == 3 * 500 + 200
    assert m.sequence == []


def test_progress_is_kept_in_sequence():
    m = JutsuMatcher(TABLE)
    _push_all(m, ["snake", "dragon"])
    assert [e.seal for e in m.sequence] == ["snake", "dragon"]


def test_wrong_seal_drops_the_sequence():
    m = JutsuMatcher(TABLE)
    assert _push_all(m, ["snake", "dragon", "dog", "hare", "tiger"]) == []
    assert m.sequence == []


def test_wrong_seal_that_starts_a_jutsu_starts_over():
    m = JutsuMatcher(TABLE)
    res = _push_all(m, ["snake", "dragon", "snake", "dragon", "hare", "tiger"])
    assert [r.jutsu for r in res] == ["火遁‧龍火"]


def test_falls_back_to_longest_ending_that_starts_a_jutsu():
    m = JutsuMatcher(TABLE)
    # rat ox rat | ox : "rat ox rat ox" is no prefix, but "rat ox" is.
    _push_all(m, ["rat", "ox", "rat", "ox"])
    assert [e.seal for e in m.sequence] == ["rat", "ox"]
    assert [r.jutsu for r in _push_all(m, ["rat", "tiger"])] == ["test"]


def test_seals_outside_every_jutsu_are_ignored():
    m = JutsuMatcher(TABLE)
    assert _push_all(m, ["dog", "boar", "snake", "dragon", "hare", "tiger"])[0].jutsu == "火遁‧龍火"


def test_timeout_clears_the_sequence():
    m = JutsuMatcher(TABLE, timeout_ms=1000)
    assert _push_all(m, ["snake", "dragon", "hare", "tiger"], gap_ms=1500) == []
    m.push(SealEvent("snake", 0, 0, 0.9))
    assert not m.expire(1000)
    assert m.expire(1001) and m.sequence == []


def test_table_file_loads_and_rejects_unknown_seals(tmp_path, monkeypatch):
    assert load_table()["火遁‧龍火"] == ["snake", "dragon", "hare", "tiger"]
    import config
    (tmp_path / "bad.yaml").write_text("x: [snake, cat]\n", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    with pytest.raises(ValueError):
        load_table("bad.yaml")


def test_same_seal_twice_is_one_long_hold():
    m = JutsuMatcher(TABLE)
    res = _push_all(m, ["snake", "dragon", "dragon", "hare", "tiger"])
    assert [r.jutsu for r in res] == ["火遁‧龍火"]
    assert [e.seal for e in res[0].events] == ["snake", "dragon", "hare", "tiger"]


def test_timeout_counts_from_letting_go_of_the_seal():
    m = JutsuMatcher(TABLE, timeout_ms=1000)
    m.push(SealEvent("snake", 0, 0, 0.9))
    m.keep_alive(4000)                          # snake still held until 4 s
    assert not m.expire(4900)
    m.push(SealEvent("dragon", 4500, 4700, 0.9))
    assert [e.seal for e in m.sequence] == ["snake", "dragon"]
    assert m.expire(5701) and m.sequence == []
