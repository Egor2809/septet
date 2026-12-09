"""Переводит отчеты обучения из provenance/ в читаемый текст training_log/*.txt.

Каждая строка берется из отчета или манифеста как есть, ничего не досчитывается.

    python render_training_log.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROVENANCE = ROOT / "provenance"
OUT = ROOT / "training_log"

STAGE2 = {
    "s21_titan_allsight.txt": "Gen3_CLEAN_s21/s21_allsight_report.json",
    "s23_topk48_pairwise.txt": "Gen3_CLEAN_s23_k48/s23_ranker_report.json",
    "s20_looped_mhc_moe.txt": "Gen3_CLEAN_s20/s20_ranker_report.json",
}
VALFT = {
    "m1v3_valft.txt": "M1v3_ValFT_2seed/forecast_manifest.json",
    "m2cfv3_valft.txt": "M2CFv3_ValFT_3seed/forecast_manifest.json",
}
FOLD_FIELDS = ("excluded", "fit_folds", "fit_feeds", "watch_feeds", "held_feeds", "optimizer_steps", "seconds")
SEED_FIELDS = ("epochs_run", "best_epoch", "best_watch_ndcg", "optimizer_steps")


def load(rel):
    path = PROVENANCE / rel
    return json.loads(path.read_text("utf-8-sig")), hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return "[" + ", ".join(fmt(v) for v in value) + "]"
    return str(value)


def pairs(record, keys=None):
    keys = keys or record.keys()
    return " ".join(f"{k}={fmt(record[k])}" for k in keys if k in record and not isinstance(record[k], dict))


def header(rel, digest, what):
    return [
        f"# {what}",
        f"# собрано render_training_log.py из provenance/{rel}",
        f"# sha256 отчета {digest}",
        "# это не вывод консоли при обучении: только поля отчета в текстовом виде",
        "",
    ]


def stage2_lines(rel):
    r, digest = load(rel)
    out = header(rel, digest, f"{r['script']} (stage-2), device={r['device']}")
    for fold in r["folds"]:
        name = fold.get("scope", fold.get("fold"))
        out.append(f"fold {name}: {pairs(fold, FOLD_FIELDS)}")
        for seed in fold["seeds"]:
            out.append(f"  seed {seed['seed']}: {pairs(seed, SEED_FIELDS)}")
            for rec in seed["trace"]:
                out.append(f"    {pairs(rec)}")
        out.append(f"  held_loop_ndcg={fmt(fold['held_loop_ndcg'])}")
        if "held_expert_usage" in fold:
            out.append(f"  held_expert_usage={fmt(fold['held_expert_usage'])}")
        out.append("")
    out.append(f"ex01_scope: {pairs(r['ex01_scope'])}")
    out.append(f"full_refit: {pairs(r['full_refit'])}")
    out.append(f"summary: {json.dumps(r['summary'], ensure_ascii=False, separators=(', ', ': '))}")
    out.append(f"seconds={fmt(r['seconds'])}")
    return out


def valft_lines(rel):
    m, digest = load(rel)
    out = header(rel, digest, f"{m['arm']} (stage-1, дообучение на val)")
    out.append(pairs(m, ("stage", "strict_user_oof", "outer_folds", "training_updates_on_val",
                         "val_labels_used_in_pipeline", "val_aggregation", "test_aggregation", "fold_sha256")))
    out.append("")
    for src in m["sources"]:
        seed = src["directory"].replace("\\", "/").rsplit("/", 1)[-1]
        out.append(f"{seed}: {pairs(src, ('training_updates_on_val', 'val_label_rows', 'test_mode', 'manifest_sha256'))}")
    return out


def main():
    OUT.mkdir(exist_ok=True)
    for name, rel in STAGE2.items():
        (OUT / name).write_text("\n".join(stage2_lines(rel)) + "\n", encoding="utf-8")
    for name, rel in VALFT.items():
        (OUT / name).write_text("\n".join(valft_lines(rel)) + "\n", encoding="utf-8")
    for p in sorted(OUT.glob("*.txt")):
        print(p.name, sum(1 for _ in p.open(encoding="utf-8")))


if __name__ == "__main__":
    main()
