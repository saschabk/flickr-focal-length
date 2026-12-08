"""Step 18 - compare the final focal model (392 px) with its own first step (224 px), group by group.

Every group the benchmark reports is compared (six true ranges, four types, three camera types, five
subject-and-lens groups), so no group is picked because its number looked interesting. Intervals come from
resampling people (10,000 draws, paired: both models are scored on the same resampled photos). With 36
comparisons a few 95% intervals exclude zero by luck alone, so a stricter interval is written too
(95% for the whole family: Bonferroni, 0.05 / 36).

The same comparison is repeated on the validation photos (other people), which answers a different question:
does a pattern seen on the test photos show up again? Validation photos chose the training round, by overall
error, so they are independent of the test photos but were not untouched.

It also tests the "type only" guess (name the most common range of the photo's predicted type) against always
naming the most common range, on all clean test photos and on the interchangeable-lens ones.

Finally it tests whether the type labellers are less accurate on wide-angle photos than on long-lens ones
(held-out hand labels, population-weighted): that would mean their labels partly encode the lens.

Reads  reports/test_predictions/focal_dino224.csv, focal_dino.csv, type_on_focal_test.csv; reports/val_predictions/
Writes reports/focal_step_comparison.json
"""
import json

import numpy as np
import pandas as pd

from flickrfocal import data, paths
from flickrfocal.focal import BUCKET_NAMES, bucket_index

OLD, NEW, DRAWS = "focal_dino224", "focal_dino", 10_000


def groups_of(d):
    f, b, ty, cam = d.f35.to_numpy(), bucket_index(d.f35.to_numpy()), d.type_label.astype(str).to_numpy(), d.camera_type.astype(str).to_numpy()
    g = [("all", "All photos", np.ones(len(d), bool))]
    g += [("range", k, b == i) for i, k in enumerate(BUCKET_NAMES)]
    g += [("type", k, ty == k) for k in paths.TYPE_CLASSES]
    g += [("camera", k, cam == k) for k in ("ilc", "compact", "phone")]
    g += [("subject and lens", "portrait, under 35 mm", (ty == "portrait") & (f < 35)),
          ("subject and lens", "portrait, 70-134 mm", (ty == "portrait") & (b == 3)),
          ("subject and lens", "landscape, 135 mm+", (ty == "landscape") & (f >= 135)),
          ("subject and lens", "landscape, under 35 mm", (ty == "landscape") & (f < 35)),
          ("subject and lens", "not landscape, 135 mm+", (ty != "landscape") & (f >= 135))]
    return g


def compare(d, pred, seed=0):
    f, b = d.f35.to_numpy(), bucket_index(d.f35.to_numpy())
    E = {n: np.abs(np.log2(p / f)) for n, p in pred.items()}
    OK = {n: (bucket_index(p) == b).astype(float) for n, p in pred.items()}
    gs = groups_of(d)
    codes = pd.factorize(d.person)[0]
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    members = [order[starts[i]:starts[i + 1]] for i in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    D = np.full((DRAWS, len(gs), 2), np.nan)
    pc = lambda e: 100 * (2 ** np.median(e) - 1)  # noqa: E731
    for r in range(DRAWS):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        for k, (_, _, m) in enumerate(gs):
            j = i[m[i]]
            if len(j):
                D[r, k] = pc(E[NEW][j]) - pc(E[OLD][j]), 100 * (OK[NEW][j].mean() - OK[OLD][j].mean())
    K = 2 * (len(gs) - 1)
    a = 0.05 / K
    rows = []
    for k, (fam, lab, m) in enumerate(gs):
        row = dict(family=fam, group=lab, n=int(m.sum()), people=int(len(np.unique(codes[m]))))
        for c, nm, fn in ((0, "err", lambda n: pc(E[n][m])), (1, "range", lambda n: 100 * OK[n][m].mean())):
            row[f"{nm}_old"], row[f"{nm}_new"] = float(fn(OLD)), float(fn(NEW))
            row[f"{nm}_diff"] = row[f"{nm}_new"] - row[f"{nm}_old"]
            row[f"{nm}_ci95"] = [float(x) for x in np.nanpercentile(D[:, k, c], [2.5, 97.5])]
            row[f"{nm}_ci_strict"] = [float(x) for x in np.nanpercentile(D[:, k, c], [100 * a / 2, 100 * (1 - a / 2)])]
        rows.append(row)
    share = {"true": [float((b == i).mean()) for i in range(6)]}
    goes = {}
    for n, p in pred.items():
        q = bucket_index(p)
        share[n] = [float((q == i).mean()) for i in range(6)]
        goes[n] = {BUCKET_NAMES[t]: [float((q[b == t] == i).mean()) for i in range(6)] for t in range(6)}
    return dict(n=len(d), people=int(codes.max() + 1), n_comparisons=K, groups=rows, guessed_share=share, guessed_range_by_true_range=goes)


def subject_gaps(d, f35_pred, seed=0):
    """Final model only: right range of a subject photographed with a given lens, against other subjects with the same lens.
    A model that guessed from the subject would do worse on wide portraits or long landscapes than on other photos at that focal length."""
    f, ty = d.f35.to_numpy(), d.type_label.astype(str).to_numpy()
    ok = (bucket_index(f35_pred) == bucket_index(f)).astype(float)
    tests = {"portraits under 35 mm vs other photos under 35 mm": (f < 35, ty == "portrait"),
             "portraits 70-134 mm vs other photos 70-134 mm": ((f >= 70) & (f < 135), ty == "portrait"),
             "landscapes 135 mm+ vs other photos 135 mm+": (f >= 135, ty == "landscape"),
             "landscapes under 35 mm vs other photos under 35 mm": (f < 35, ty == "landscape")}
    codes = pd.factorize(d.person)[0]
    order = np.argsort(codes, kind="stable")
    st = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    mem = [order[st[i]:st[i + 1]] for i in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)
    B = {k: [] for k in tests}
    for _ in range(DRAWS):
        i = np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])
        for k, (lens, sub) in tests.items():
            a, b = i[lens[i] & sub[i]], i[lens[i] & ~sub[i]]
            B[k].append(ok[a].mean() - ok[b].mean() if len(a) and len(b) else np.nan)
    out = {}
    for k, (lens, sub) in tests.items():
        a, b = lens & sub, lens & ~sub
        out[k] = dict(n=int(a.sum()), n_other=int(b.sum()), subject=float(ok[a].mean()), other=float(ok[b].mean()), diff=float(ok[a].mean() - ok[b].mean()),
                      ci95=[float(x) for x in np.nanpercentile(B[k], [2.5, 97.5])])
        print("  subject gap,", k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in out[k].items()})
    return out


def type_only(t, linked, seed=0):
    """Does knowing the predicted type beat always naming the most common range? (paired, people resampled)"""
    tt, te = t[t.split.eq("train")], t[t.split.eq("test") & ~t.person.isin(linked)].reset_index(drop=True)
    te = te.merge(pd.read_csv(paths.REPORTS / "test_predictions" / "type_on_focal_test.csv"), on="flickr_id", how="left")
    fin = te[["flickr_id"]].merge(pd.read_csv(paths.REPORTS / "test_predictions" / f"{NEW}.csv")[["flickr_id", "f35_pred"]],
                                  on="flickr_id", how="left").f35_pred.to_numpy()
    assert te.type_pred.notna().all() and np.isfinite(fin).all()
    out = {}
    for name, a, m in (("all", tt, np.ones(len(te), bool)), ("ilc", tt[tt.camera_type.eq("ilc")], te.camera_type.eq("ilc").to_numpy())):
        b = bucket_index(a.f35.to_numpy())
        maj = int(np.bincount(b, minlength=6).argmax())
        by = {c: int(np.bincount(b[(a.type_label == c).to_numpy()], minlength=6).argmax()) for c in paths.TYPE_CLASSES}
        d = te[m].reset_index(drop=True)
        y = bucket_index(d.f35.to_numpy())
        hit = np.stack([y == maj, y == d.type_pred.map(by).to_numpy(), bucket_index(fin[m]) == y], 1).astype(float)
        codes = pd.factorize(d.person)[0]
        order = np.argsort(codes, kind="stable")
        st = np.searchsorted(codes[order], np.arange(codes.max() + 2))
        mem = [order[st[i]:st[i + 1]] for i in range(codes.max() + 1)]
        rng = np.random.default_rng(seed)
        B = np.array([hit[np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])].mean(0) for _ in range(DRAWS)])
        ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
        out[name] = dict(n=len(d), people=len(mem), majority_range=BUCKET_NAMES[maj], range_by_type={c: BUCKET_NAMES[k] for c, k in by.items()},
                         majority=float(hit[:, 0].mean()), majority_ci=ci(B[:, 0]), type_only=float(hit[:, 1].mean()), type_only_ci=ci(B[:, 1]),
                         final=float(hit[:, 2].mean()), final_ci=ci(B[:, 2]), type_minus_majority=float((hit[:, 1] - hit[:, 0]).mean()),
                         type_minus_majority_ci=ci(B[:, 1] - B[:, 0]))
        print("type only,", name, {k: v for k, v in out[name].items()})
    return out


def type_by_lens(table, seed=0):
    """Accuracy of CLIP, the teacher and the type model on held-out hand labels: under 35 mm against 135 mm or longer."""
    pred = pd.read_csv(paths.REPORTS / "type_test_predictions.csv")[["flickr_id", "y_true", "y_pred"]]
    d = pred.merge(table, on="flickr_id", how="left").reset_index(drop=True)
    d["w"] = data.gold_weights(d, table)
    hit = {"clip": d.pseudo_label.astype(str) == d.y_true, "teacher": d.teacher_label.astype(str) == d.y_true, "model": d.y_pred == d.y_true}
    H = np.stack([hit[k].to_numpy(float) for k in hit], 1)
    f, w = d.f35.to_numpy(), d.w.to_numpy()
    wide, tele = f < 35, f >= 135
    codes = pd.factorize(d.person)[0]
    mem = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    rng = np.random.default_rng(seed)

    def scores(i):
        a = [np.average(H[i[wide[i]]], axis=0, weights=w[i[wide[i]]]), np.average(H[i[tele[i]]], axis=0, weights=w[i[tele[i]]])]
        return np.concatenate([a[0], a[1], a[1] - a[0]])
    full = scores(np.arange(len(d)))
    B = np.array([scores(np.concatenate([mem[k] for k in rng.integers(0, len(mem), len(mem))])) for _ in range(DRAWS)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    out = {"n_wide": int(wide.sum()), "n_tele": int(tele.sum()), "n": len(d)}
    for j, k in enumerate(hit):
        out[k] = dict(wide=float(full[j]), wide_ci=[float(lo[j]), float(hi[j])], tele=float(full[3 + j]), tele_ci=[float(lo[3 + j]), float(hi[3 + j])],
                      tele_minus_wide=float(full[6 + j]), tele_minus_wide_ci=[float(lo[6 + j]), float(hi[6 + j])])
        print("type by lens", k, out[k])
    return out


def main():
    table = data.load_table()
    t = table[table.f35.notna() & table.uncropped]
    linked = set(pd.read_csv(paths.LINKED_ACCOUNTS)["person"]) if paths.LINKED_ACCOUNTS.exists() else set()
    out = {"old": OLD, "new": NEW, "draws": DRAWS}
    for split, folder in (("test", "test_predictions"), ("val", "val_predictions")):
        d = t[t.split.eq(split)]
        if split == "test":
            d = d[~d.person.isin(linked)]
        d = d.reset_index(drop=True)
        pred = {}
        for n in (OLD, NEW):
            p = pd.read_csv(paths.REPORTS / folder / f"{n}.csv")[["flickr_id", "f35_pred"]]
            pred[n] = d[["flickr_id"]].merge(p, on="flickr_id", how="left").f35_pred.to_numpy()
            assert np.isfinite(pred[n]).all(), f"{n}: missing {split} predictions"
        out[split] = compare(d, pred)
        out[split]["subject_gaps"] = subject_gaps(d, pred[NEW])
        print(split, f"{len(d):,} photos")
        for g in out[split]["groups"]:
            s = lambda k: "**" if g[k + "_ci_strict"][0] > 0 or g[k + "_ci_strict"][1] < 0 else "* " if g[k + "_ci95"][0] > 0 or g[k + "_ci95"][1] < 0 else "  "  # noqa: E731
            print(f"  {g['group']:24s} n={g['n']:6d} error {g['err_old']:5.1f}->{g['err_new']:5.1f} ({g['err_diff']:+.2f} [{g['err_ci95'][0]:+.2f},{g['err_ci95'][1]:+.2f}]){s('err')}"
                  f" range {g['range_old']:.1f}->{g['range_new']:.1f} ({g['range_diff']:+.1f} [{g['range_ci95'][0]:+.1f},{g['range_ci95'][1]:+.1f}]){s('range')}")
        print("  guessed share:", {k: [round(100 * x, 1) for x in v] for k, v in out[split]["guessed_share"].items()})
    out["type_only"] = type_only(t, linked)
    out["type_by_lens"] = type_by_lens(table)
    (paths.REPORTS / "focal_step_comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
