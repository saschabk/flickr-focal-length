"""The image-type labels: prompts free of lens effects, the hand labels and their split, and the teacher."""
import re

import numpy as np
import pandas as pd
import pytest

from flickrfocal import paths
from flickrfocal.data import gold_weights
from flickrfocal.labeling import PROMPTS

# Words that describe what a lens does. If a prompt used them, CLIP would label photos by focal length,
# and the focal-length-by-type results would partly measure the prompts.
LENS_WORDS = ["close-up", "closeup", "headshot", "blur", "bokeh", "wide", "vast", "small figure", "macro",
              "telephoto", "zoom", "tight", "distant", "panorama", "panoramic", "fisheye"]


def test_prompts_cover_every_type():
    assert set(PROMPTS) == set(paths.TYPE_CLASSES)
    assert all(len(p) >= 5 for p in PROMPTS.values())


def test_prompts_never_describe_lens_effects():
    bad = [(t, p, w) for t, ps in PROMPTS.items() for p in ps for w in LENS_WORDS
           if re.search(rf"\b{re.escape(w)}", p, re.I)]
    assert bad == []


def test_gold_labels():
    g = pd.read_csv(paths.GOLD_LABELS)
    assert set(g["label"]) <= set(paths.TYPE_CLASSES) | {"skip"}
    assert not g["flickr_id"].duplicated().any()
    assert g["label"].isin(paths.TYPE_CLASSES).sum() == 1409


def test_gold_split_keeps_photographers_apart():
    g = pd.read_csv(paths.GOLD_LABELS)
    s = pd.read_csv(paths.GOLD_SPLIT)
    assert set(s["gold_role"]) == {"teacher_train", "eval"}
    usable = set(g.loc[g["label"].isin(paths.TYPE_CLASSES), "flickr_id"])
    assert set(s["flickr_id"]) == usable
    # held-out labels come from photographers the teacher never saw
    train, held_out = (set(s.loc[s["gold_role"] == r, "owner"]) for r in ("teacher_train", "eval"))
    assert not train & held_out


def test_gold_weights_restore_population_shares():
    table = pd.DataFrame({"split": ["test"] * 100 + ["train"] * 50,
                          "pseudo_label": ["portrait"] * 60 + ["landscape"] * 30 + ["mix"] * 10 + ["mix"] * 50})
    gold = pd.DataFrame({"pseudo_label": ["portrait"] * 10 + ["landscape"] * 10 + ["mix"] * 10})
    w = gold_weights(gold, table)
    assert w.sum() == pytest.approx(1)
    shares = pd.Series(w).groupby(gold["pseudo_label"]).sum()
    assert shares.to_dict() == pytest.approx({"portrait": 0.6, "landscape": 0.3, "mix": 0.1})


def test_teacher_unit_blocks_and_fit():
    pytest.importorskip("sklearn")
    from flickrfocal.teacher import Teacher, unit_blocks

    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 768 * 3)) * np.repeat([1, 5, 0.1], 768)  # three blocks of very different size
    U = unit_blocks(X)
    assert np.allclose([np.linalg.norm(U[:, k:k + 768], axis=1) for k in (0, 768, 1536)], 1, atol=1e-5)

    means = rng.normal(size=(4, 768)) * 3                   # four separable classes
    y = np.repeat(np.arange(4), 20)
    Xc = means[y] + rng.normal(size=(80, 768))
    t = Teacher().fit(Xc, y)
    assert np.allclose(t.predict_proba(Xc).sum(1), 1)
    assert (t.predict(Xc) == y).mean() > 0.95
