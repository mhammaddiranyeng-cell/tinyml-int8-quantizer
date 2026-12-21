"""Command line interface: ``python -m tinyq demo|train|report|export``."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import CLASSES, N_FEATURES, make_dataset
from .export_c import export_c
from .mlp import MLP
from .quantize import quantize_model
from .report import confusion_matrix, evaluate, render_markdown


def _data(seed: int):
    X_train, y_train = make_dataset(300, seed=seed)
    X_test, y_test = make_dataset(100, seed=seed + 1000)
    return X_train, y_train, X_test, y_test


def train_model(seed: int = 0, epochs: int = 60) -> tuple[MLP, tuple]:
    data = _data(seed)
    model = MLP([N_FEATURES, 32, 16, len(CLASSES)], seed=seed)
    model.fit(data[0], data[1], epochs=epochs, seed=seed)
    return model, data


def build_report(model: MLP, data) -> tuple[str, dict]:
    X_train, _, X_test, y_test = data
    X_cal = X_train[:200]
    results, qmodels = evaluate(model, X_cal, X_test, y_test)
    best = max(results[1:], key=lambda r: (r.accuracy, r.agreement, -r.logit_mae)).name
    cm = confusion_matrix(y_test, qmodels[best].predict(X_test), len(CLASSES))
    return render_markdown(results, model, cm, CLASSES, best), qmodels[best]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinyq", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="train, quantise, report and export C in one go")
    demo.add_argument("--out", default="out")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--epochs", type=int, default=60)
    tr = sub.add_parser("train", help="train the float32 reference model")
    tr.add_argument("--model", default="model.npz")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=60)
    rp = sub.add_parser("report", help="compare float32 and int8 variants")
    rp.add_argument("--model", default="model.npz")
    rp.add_argument("--seed", type=int, default=0)
    ex = sub.add_parser("export", help="export an int8 model as C source")
    ex.add_argument("--model", default="model.npz")
    ex.add_argument("--out", default="c_model")
    ex.add_argument("--per-tensor", action="store_true")
    ex.add_argument("--calibration", choices=["minmax", "percentile"], default="minmax")
    ex.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.cmd == "demo":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        model, data = train_model(args.seed, args.epochs)
        model.save(out / "model.npz")
        markdown, best = build_report(model, data)
        (out / "report.md").write_text(markdown)
        export_c(best, out / "c", CLASSES)
        print(markdown)
        print(f"wrote {out / 'report.md'}, {out / 'model.npz'} and {out / 'c'}/tinyq_model.[ch]")
    elif args.cmd == "train":
        model, data = train_model(args.seed, args.epochs)
        model.save(args.model)
        print(f"float32 test accuracy {model.accuracy(data[2], data[3]):.2%}; saved {args.model}")
    elif args.cmd == "report":
        markdown, _ = build_report(MLP.load(args.model), _data(args.seed))
        print(markdown)
    elif args.cmd == "export":
        model = MLP.load(args.model)
        X_cal = _data(args.seed)[0][:200]
        q = quantize_model(model, X_cal, per_channel=not args.per_tensor, calibration=args.calibration)
        header, source = export_c(q, args.out, CLASSES)
        print(f"wrote {header} and {source} ({q.nbytes} bytes flash, {q.arena_bytes} bytes RAM)")
    return 0
