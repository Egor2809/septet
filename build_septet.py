"""Собирает сабмит Septet из готовых прогнозов моделей и считает метрики на val.

    python build_septet.py --data <папка с layout/ и models/> \
        --sample <путь>/sample_submission.parquet --out septet.parquet
"""
import argparse
import hashlib
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

SLOT_WEIGHTS = {
    "N67": 0.27,
    "Gen2_S19": 0.30,
    "S20v2": 0.08,
    "S21_blend": 0.11,
    "S23v2": 0.09,
    "ValFT3": 0.12,
    "V4ep1": 0.03,
}
BASE_TEMPERATURE = 0.50
LENGTH_BETA = 0.30
REPLACED = {"S21_blend": "Gen3_CLEAN_s21", "V4ep1": "M2CFv3_ValFT_3seed"}
HALF_REPLACED = {"S23v2": "Gen3_CLEAN_s23_k48", "S20v2": "Gen3_CLEAN_s20", "ValFT3": "M1v3_ValFT_2seed"}
HALF = 0.50
TEMPERATURE = {"S21_blend": 0.45, "S23v2": 0.45, "S20v2": 0.55, "V4ep1": 0.50, "ValFT3": 0.45}
LENGTH_BINS = np.array([10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300])


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Feeds:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.feed = d["feed_id"]
            self.item = d["item_id"]
            self.user = d["user"]
            self.ts = d["timestamp"]
            self.target = d["target"] if "target" in d.files else None
            self.unseen = d["unseen"] if "unseen" in d.files else None
        self.left = np.r_[0, np.flatnonzero(self.feed[1:] != self.feed[:-1]) + 1]
        self.length = np.diff(np.r_[self.left, len(self.feed)])
        order = np.lexsort((self.feed[self.left], self.ts, self.user))
        self.latest = np.zeros(len(order), bool)
        self.latest[order[np.r_[self.user[order][1:] != self.user[order][:-1], True]]] = True

    def spread(self, per_feed):
        return np.repeat(per_feed, self.length)

    def zscore(self, x):
        v = np.asarray(x, np.float64)
        d = v - self.spread(np.add.reduceat(v, self.left) / self.length)
        sd = (np.add.reduceat(d * d, self.left) / self.length) ** 0.5
        return (d / self.spread(sd.clip(1e-6))).astype(np.float32)

    def softmax(self, z, temperature):
        t = self.spread(temperature * (np.clip(self.length, 5, 300) / 60.0) ** LENGTH_BETA)
        y = np.asarray(z, np.float64) / t
        p = np.exp(y - self.spread(np.maximum.reduceat(y, self.left)))
        return p / self.spread(np.add.reduceat(p, self.left))


def load_scores(path, feeds):
    with np.load(path, allow_pickle=False) as d:
        if not (np.array_equal(d["feed_id"], feeds.feed) and np.array_equal(d["item_id"], feeds.item)):
            raise ValueError(f"{path}: keys differ from layout")
        return np.asarray(d["scores"], np.float32)


def check_inputs(data):
    for name in (*REPLACED.values(), *HALF_REPLACED.values()):
        manifest = json.loads((data / "models" / name / "forecast_manifest.json").read_text("utf-8-sig"))
        for split in ("val", "test"):
            spec = manifest["predictions"][split]
            if sha256(data / "models" / name / spec["file"]) != spec["sha256"]:
                raise ValueError(f"{name}/{spec['file']}: sha256 differs from manifest")
    manifest = json.loads((data / "models/orth7_sealed/orth7_manifest.json").read_text("utf-8-sig"))
    for split in ("val", "test"):
        spec = manifest["predictions"][split]
        if sha256(data / "models/orth7_sealed" / spec["file"]) != spec["sha256"]:
            raise ValueError(f"orth7 {split}: sha256 differs from manifest")


def blend(data, split, feeds):
    with np.load(data / f"models/orth7_sealed/orth7_{split}.npz", allow_pickle=False) as d:
        orth7 = {slot: d[slot] for slot in SLOT_WEIGHTS}
    out = np.zeros(len(feeds.feed), np.float64)
    for slot, weight in SLOT_WEIGHTS.items():
        temperature = TEMPERATURE.get(slot, BASE_TEMPERATURE)
        if slot in HALF_REPLACED:
            new_weight = weight * HALF
            out += (weight - new_weight) * feeds.softmax(orth7[slot], BASE_TEMPERATURE)
            weight = new_weight
        model = REPLACED.get(slot) or HALF_REPLACED.get(slot)
        z = feeds.zscore(load_scores(data / f"models/{model}/{split}_scores.npz", feeds)) if model else orth7[slot]
        out += weight * feeds.softmax(z, temperature)
    if not np.allclose(np.add.reduceat(out, feeds.left), 1.0, atol=2e-8, rtol=0.0):
        raise ValueError(f"{split}: blend lost probability mass")
    return out


def ndcg_per_feed(scores, feeds):
    group = np.repeat(np.arange(len(feeds.left)), feeds.length)
    order = np.lexsort((feeds.target, -scores, group))
    pos = np.arange(len(scores)) - np.repeat(feeds.left, feeds.length)
    discount = 1.0 / np.log2(pos + 2.0)
    dcg = np.add.reduceat(feeds.target[order] * discount, feeds.left)
    positives = np.add.reduceat(feeds.target.astype(np.int64), feeds.left)
    ideal = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 302)))][positives]
    return np.divide(dcg, ideal, out=np.full(len(dcg), np.nan), where=positives > 0)


def val_metrics(scores, val, test):
    nd = ndcg_per_feed(scores, val)
    valid = np.isfinite(nd)
    disjoint = val.latest & (val.user > 0) & ~np.isin(val.user, test.user) & valid
    val_bin = np.searchsorted(LENGTH_BINS, val.length[disjoint])
    test_bin = np.searchsorted(LENGTH_BINS, test.length[test.latest])
    val_count = np.bincount(val_bin, minlength=len(LENGTH_BINS))
    test_count = np.bincount(test_bin, minlength=len(LENGTH_BINS))
    weight = np.divide(test_count, val_count, out=np.zeros(len(LENGTH_BINS)), where=val_count > 0)[val_bin]
    return {
        "all_feeds": float(nd[valid].mean()),
        "A": float(nd[val.latest & valid].mean()),
        "A_disjoint": float(nd[disjoint].mean()),
        "M_len": float(weight @ nd[disjoint] / weight.sum()),
    }


@nb.njit
def break_ties(values, left, length):
    for a, n in zip(left, length):
        for j in range(a + 1, a + n):
            if values[j] >= values[j - 1]:
                values[j] = np.nextafter(values[j - 1], np.float32(-np.inf))


def export(scores, feeds, sample_path, out_path):
    sample = pl.read_parquet(sample_path, columns=["feed_id", "item_id"])
    sample_feed, sample_item = sample["feed_id"].to_numpy(), sample["item_id"].to_numpy()
    order = np.lexsort((sample_item, sample_feed))
    if not (np.array_equal(sample_feed[order], feeds.feed) and np.array_equal(sample_item[order], feeds.item)):
        raise ValueError("sample_submission keys differ from test layout")
    ranking = np.lexsort((-scores, feeds.feed))
    ranked = scores[ranking].astype(np.float32)
    break_ties(ranked, feeds.left, feeds.length)
    canonical = np.empty(len(scores), np.float32)
    canonical[ranking] = ranked
    final = np.empty(len(scores), np.float32)
    final[order] = canonical
    sample.with_columns(pl.Series("score", final)).write_parquet(out_path, compression="zstd")
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    check_inputs(a.data)
    val = Feeds(a.data / "layout/layout_val.npz")
    test = Feeds(a.data / "layout/layout_test.npz")
    metrics = val_metrics(blend(a.data, "val", val), val, test)
    final = export(blend(a.data, "test", test), test, a.sample, a.out)
    content = hashlib.sha256(np.ascontiguousarray(final).view(np.uint8)).hexdigest()
    print(json.dumps({"val": metrics, "out": str(a.out), "file_sha256": sha256(a.out),
                      "score_sha256": content}, indent=1))


if __name__ == "__main__":
    main()
