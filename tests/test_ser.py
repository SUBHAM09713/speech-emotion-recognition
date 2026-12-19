import numpy as np
import pandas as pd
import pytest

from src.data import actor_folds, parse_name, random_folds
from src.features import fix_length


def test_parse_name():
    d = parse_name("03-01-05-02-01-01-12.wav")
    assert d["emotion"] == "angry" and d["intensity"] == "strong" and d["actor"] == 12 and d["sex"] == "female"
    assert parse_name("03-01-01-01-02-02-07.wav")["sex"] == "male"
    with pytest.raises(ValueError):
        parse_name("bad.wav")


def fake_index():
    rows = [{"actor": a, "sex": "female" if a % 2 == 0 else "male", "label": e}
            for a in range(1, 25) for e in range(8) for _ in range(3)]
    return pd.DataFrame(rows)


def test_actor_folds_hold_out_whole_actors_balanced_by_sex():
    df = fake_index()
    folds = actor_folds(df, 6)
    seen = set()
    for tr, te in folds:
        a_tr, a_te = set(df.actor.iloc[tr]), set(df.actor.iloc[te])
        assert not a_tr & a_te and len(a_te) == 4
        assert (df.iloc[te].groupby("actor").sex.first() == "female").sum() == 2
        seen |= a_te
    assert seen == set(range(1, 25))


def test_random_folds_share_actors():
    df = fake_index()
    tr, te = random_folds(df, 6)[0]
    assert set(df.actor.iloc[tr]) & set(df.actor.iloc[te])


def test_fix_length_crops_centre_and_pads():
    y = np.arange(10.0)
    assert list(fix_length(y, 4)) == [3, 4, 5, 6]
    p = fix_length(np.ones(3), 6)
    assert len(p) == 6 and p.sum() == 3 and p[0] == 0
