import shutil
import subprocess

import numpy as np
import pytest

from tinyq import CLASSES, export_c, quantize_model
from tinyq.cli import main

HARNESS = r"""
#include <stdio.h>
#include "tinyq_model.h"
int main(void) {
    char mode;
    while (scanf(" %c", &mode) == 1) {
        int i;
        if (mode == 'q') {
            int8_t in[TINYQ_N_INPUTS], out[TINYQ_N_OUTPUTS];
            for (i = 0; i < TINYQ_N_INPUTS; ++i) { int v; if (scanf("%d", &v) != 1) return 1; in[i] = (int8_t)v; }
            tinyq_infer_int8(in, out);
            for (i = 0; i < TINYQ_N_OUTPUTS; ++i) printf("%d ", out[i]);
        } else {
            float f[TINYQ_N_INPUTS];
            for (i = 0; i < TINYQ_N_INPUTS; ++i) if (scanf("%f", &f[i]) != 1) return 1;
            printf("%d", tinyq_predict(f));
        }
        printf("\n");
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def qmodel(trained):
    model, (X_train, *_) = trained
    return quantize_model(model, X_train[:200])


def test_export_writes_header_and_source(qmodel, tmp_path):
    header, source = export_c(qmodel, tmp_path, CLASSES)
    h, c = header.read_text(), source.read_text()
    assert "#define TINYQ_N_INPUTS  16" in h and "tinyq_predict" in h
    assert "static const int8_t tq_w0[512]" in c
    assert '"bearing_fault"' in c


def test_export_rejects_wrong_class_count(qmodel, tmp_path):
    with pytest.raises(ValueError):
        export_c(qmodel, tmp_path, ("a", "b"))


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler available")
def test_c_inference_is_bit_exact(qmodel, trained, tmp_path):
    _, (_, _, X_test, _) = trained
    export_c(qmodel, tmp_path, CLASSES)
    (tmp_path / "harness.c").write_text(HARNESS)
    exe = tmp_path / "harness"
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-Wall", "-Werror", "-o", str(exe),
         str(tmp_path / "harness.c"), str(tmp_path / "tinyq_model.c"), "-lm"],
        check=True,
    )
    q_in = qmodel.quantize_input(X_test)
    lines = ["q " + " ".join(map(str, row)) for row in q_in]
    lines += ["f " + " ".join(f"{v:.9g}" for v in row) for row in X_test]
    out = subprocess.run([str(exe)], input="\n".join(lines), capture_output=True, text=True, check=True)
    rows = out.stdout.strip().splitlines()
    c_logits = np.array([[int(v) for v in r.split()] for r in rows[: len(X_test)]])
    c_pred = np.array([int(r) for r in rows[len(X_test):]])
    np.testing.assert_array_equal(c_logits, qmodel.infer_int8(q_in))
    assert np.mean(c_pred == qmodel.predict(X_test)) >= 0.99


def test_cli_demo_end_to_end(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--epochs", "15"]) == 0
    report = (tmp_path / "report.md").read_text()
    assert "float32 reference" in report and "int8 per-channel" in report
    assert (tmp_path / "c" / "tinyq_model.c").exists()
    assert (tmp_path / "model.npz").exists()


def test_cli_train_then_export(tmp_path):
    model_path = tmp_path / "m.npz"
    assert main(["train", "--model", str(model_path), "--epochs", "10"]) == 0
    assert main(["export", "--model", str(model_path), "--out", str(tmp_path / "c"), "--per-tensor"]) == 0
    assert "per-tensor" in (tmp_path / "c" / "tinyq_model.c").read_text()
