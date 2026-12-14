"""공식 공개 임베딩의 체크섬과 ID를 확인하고, 점수 계산 전에 질의 구성을 검증한다."""

from pathlib import Path
import hashlib
import re
from collections import Counter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEED = 20261213
SOURCES = {
    "scope40": "d4dcd885af8c1e7cf979f85ba6696f28",
    "scope95": "0cc5ea260988cb1fd01c250f9b62df54",
    "cath40": "616510a3b21d45500b26dd5ae9a040d6",
}


def load(name):
    file = DATA / (name + ".pt")
    assert hashlib.md5(file.read_bytes()).hexdigest() == SOURCES[name]
    with torch.serialization.safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            type(np.dtype("int64")),
            type(np.dtype("int32")),
            type(np.dtype("float64")),
        ]
    ):
        d = torch.load(file, map_location="cpu", weights_only=True)
    ids = np.array(d["ids"])
    labels = np.array([s.split()[0] if s.split() else "" for s in d["notes"]])
    X = d["embeddings"].numpy().astype("float32")
    assert len(set(ids)) == len(ids) and X.shape == (len(ids), 128)
    assert np.isfinite(X).all() and np.min(np.linalg.norm(X, axis=1)) > 0
    return ids, labels, X, np.array(d["nres"], int)


def split(file):
    return dict(
        row.split()
        for row in (ROOT / "splits" / f"{file}.txt").read_text().splitlines()
    )


def assemble():
    scope40, scope95, cath = [load(key) for key in SOURCES]
    search = split("search_all")
    test = split("test_unseen_sid")
    assert dict(zip(scope40[0], scope40[1])) == search
    assert len(test) == 400 and all(search[i] == f for i, f in test.items())
    seen = {
        s[1:5].lower()
        for s in set(scope40[0])
        | set(scope95[0])
        | set(split("train_sid"))
        | set(split("val_unseen_sid"))
    }
    ids, fam, _, _ = cath
    counts = Counter(fam)
    eligible = [
        i
        for i, s in enumerate(ids)
        if s[:4].lower() not in seen
        and re.fullmatch(r"\d+\.\d+\.\d+\.\d+", fam[i])
        and counts[fam[i]] >= 2
    ]
    assert len(eligible) >= 400

    def select(db):
        index = {v: k for k, v in enumerate(scope40[0])}
        return np.array([index[i] for i in db])

    chosen = np.random.default_rng(SEED).choice(eligible, 400, replace=False)
    print(
        "CATH eligible",
        len(eligible),
        "valid labels",
        sum(bool(re.fullmatch(r"\d+\.\d+\.\d+\.\d+", f)) for f in fam),
        "groups",
        len(set(fam[chosen])),
    )
    print("SCOPe overlap with scope95", len(set(test) & set(scope95[0])))
    return scope40, scope95, cath, select(test), chosen


if __name__ == "__main__":
    for db in list(assemble())[:3]:
        print(db[0][:3], len(db[0]), db[1][:3], db[2].shape)
