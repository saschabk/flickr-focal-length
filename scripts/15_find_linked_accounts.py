"""Step 15 - find photographers who upload from more than one Flickr account.

The splits are by account, so one person with two accounts could end up in both training
and test. This looks for near-identical photos (cosine similarity > 0.97 in BOTH the CLIP
and the DINOv2 embedding) that sit in different accounts AND carry identical EXIF (camera
model, focal length, exposure, aperture and ISO). Accounts joined by such a pair become one
"person". It can only find people who posted the same photo twice; others stay undetected.

Needs the cached embeddings (steps 9 / 11). Output: data/reference/linked_accounts.csv
(owner, person). Then re-run step 1.

Run:  python scripts/15_find_linked_accounts.py
"""
import numpy as np
import pandas as pd
import torch

from flickrfocal import data, paths
from flickrfocal.embeddings import embed_clip, embed_dino

TH = 0.97
EXIF = ["make", "model", "focal_mm", "exposure", "aperture", "iso"]


def main() -> None:
    t = data.load_table()
    t = t.merge(pd.read_parquet(paths.METADATA, columns=["flickr_id", "exposure", "aperture", "iso"]), on="flickr_id")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    unit = lambda a: torch.nn.functional.normalize(torch.tensor(a.astype(np.float32)), dim=1).to(dev)  # noqa: E731
    X, C = unit(embed_dino(t)["letterbox"]), unit(embed_clip(t)["letterbox"])
    owner, I, J = t["owner"].to_numpy(), [], []
    for k in range(0, len(t), 1024):
        ij = (X[k:k + 1024] @ X.T > TH).nonzero()
        i, j = ij[:, 0] + k, ij[:, 1]
        m = j > i
        i, j = i[m], j[m]
        m = (C[i] * C[j]).sum(1) > TH
        I.append(i[m].cpu().numpy())
        J.append(j[m].cpu().numpy())
    i, j = np.concatenate(I), np.concatenate(J)
    cross = owner[i] != owner[j]
    i, j = i[cross], j[cross]
    ex = t[EXIF].astype(str).to_numpy()
    same = (ex[i] == ex[j]).all(1)
    print(f"near-identical pairs in different accounts: {len(i)}; with identical EXIF: {int(same.sum())}")
    i, j = i[same], j[same]

    parent: dict = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(owner[i], owner[j]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    out = pd.DataFrame({"owner": sorted(parent)})
    out["person"] = out["owner"].map(find)
    out.to_csv(paths.LINKED_ACCOUNTS, index=False)
    print(f"{len(out)} accounts -> {out['person'].nunique()} people; wrote {paths.LINKED_ACCOUNTS}")


if __name__ == "__main__":
    main()
