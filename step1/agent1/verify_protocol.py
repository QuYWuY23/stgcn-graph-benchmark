"""Small deterministic audits of original preprocessing/evaluation orchestration.

No TensorFlow model or training is executed. Tester functions are extracted by
AST unchanged; a fake session isolates their handling of history and forecasts.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / "sources" / "upstream"
sys.path.insert(0, str(SOURCE))
from data_loader.data_utils import data_gen, gen_batch
from utils.math_utils import evaluation, MAPE


def main():
    lock = json.loads((HERE / "source-lock.json").read_text(encoding="utf-8"))
    for record in lock["source_files"] + [lock["paper"]]:
        assert hashlib.sha256((ROOT / record["path"]).read_bytes()).hexdigest() == record["sha256"]
    result = {"kind": "synthetic protocol audit; not model execution or data audit",
              "commit": lock["commit"], "numpy_version": np.__version__}

    # Real upstream loader: windows stay within days, stats weight overlapping windows.
    raw = np.arange(36, dtype=float).reshape(18, 2)
    raw[0] = [100, 200]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        filename = Path(tmp) / "toy.csv"
        np.savetxt(filename, raw, delimiter=",")
        dataset = data_gen(str(filename), (1, 1, 1), 2, n_frame=3, day_slot=6)
    original_train = dataset.z_inverse("train")
    assert original_train.shape == (4, 3, 2, 1)
    np.testing.assert_allclose(original_train[0, :, :, 0], raw[:3], atol=1e-12)
    np.testing.assert_allclose(original_train[-1, :, :, 0], raw[3:6], atol=1e-12)
    assert dataset.mean == np.mean(original_train)
    assert not np.isclose(dataset.mean, np.mean(raw[:6]))
    np.testing.assert_allclose(dataset.z_inverse("val")[0, :, :, 0], raw[6:9], atol=1e-12)
    assert [len(x) for x in gen_batch(np.arange(7), 3, dynamic_batch=True)] == [3, 3, 1]
    result["windowing_and_normalization"] = {
        "passed": True, "toy_train_shape": list(original_train.shape),
        "window_weighted_mean": dataset.mean, "raw_train_mean": float(np.mean(raw[:6])),
        "default_window_counts_derived": {"train": 34 * 268, "val": 5 * 268, "test": 5 * 268},
        "default_batches_per_epoch_derived": 183, "default_last_batch_size_derived": 12}

    y = np.array([[[2.0]], [[4.0]]])
    p = np.array([[[3.0]], [[2.0]]])
    metrics = evaluation(y, p, {"mean": 0.0, "std": 1.0})
    np.testing.assert_allclose(metrics, [(1 / 2.00001 + 2 / 4.00001) / 2, 1.5, np.sqrt(2.5)])
    zero_mape = float(MAPE(np.zeros((1,)), np.ones((1,))))
    np.testing.assert_allclose(zero_mape, 100000.)
    result["metrics"] = {"passed": True, "order": ["MAPE_fraction", "MAE", "RMSE"],
                         "toy_values": metrics.tolist(), "zero_truth_not_masked_mape_fraction": zero_mape}

    # Extract original function bodies, without importing TensorFlow or constructing a model.
    tree = ast.parse((SOURCE / "models" / "tester.py").read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"multi_pred", "model_inference"}]
    namespace = {"np": np, "gen_batch": gen_batch, "evaluation": evaluation}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "upstream/models/tester.py", "exec"), namespace)

    class IncrementSession:
        def run(self, op, feed_dict):
            return feed_dict["data_input:0"][:, 11, :, :] + 1

    seq = np.tile(np.arange(21, dtype=float)[None, :, None, None], (2, 1, 2, 1))
    changed = seq.copy()
    changed[:, 12:] = 100000.
    steps = np.array([2, 5, 8])
    forecast, count = namespace["multi_pred"](IncrementSession(), None, seq, 1, 12, 9, steps)
    changed_forecast, _ = namespace["multi_pred"](IncrementSession(), None, changed, 1, 12, 9, steps)
    np.testing.assert_array_equal(forecast, changed_forecast)
    np.testing.assert_array_equal(forecast[:, 0, 0, 0], [14, 17, 20])
    assert count == 2
    result["autoregressive_orchestration"] = {"passed": True,
        "horizon_values_for_increment_session": [14, 17, 20],
        "future_truth_mutation_ignored": True,
        "scope": "multi_pred orchestration only; fake session is not the STGCN model"}

    class ToyDataset:
        def get_data(self, split):
            return np.full((1, 21, 2, 1), 10.0 if split == "val" else 20.0)
        def get_stats(self):
            return {"mean": 0.0, "std": 1.0}

    def fixed_predictions(session, op, sequence, batch_size, n_his, n_pred, step_idx):
        val = float(sequence[0, 0, 0, 0]) == 10.0
        prediction = session["val"] if val else session["test"]
        return np.array(prediction, dtype=float).reshape(1, 1, 2, 1), 1

    namespace["multi_pred"] = fixed_predictions
    old = np.array([40., 100000., 100000.])
    best, test1 = namespace["model_inference"](
        {"val": [10., 6.], "test": [19., 19.]}, None, ToyDataset(), 1, 12, 9,
        np.array([2]), old.copy(), old.copy())
    best1 = best.copy()
    best, test2 = namespace["model_inference"](
        {"val": [7.9, 7.9], "test": [15., 15.]}, None, ToyDataset(), 1, 12, 9,
        np.array([2]), best, test1)
    assert best[0] == best1[0] and best[1] == best1[1] and best[2] < best1[2]
    assert test1[1] == 1 and test2[1] == 5
    result["validation_tracker"] = {"passed": True, "after_epoch1_validation_minima": best1.tolist(),
        "after_epoch2_validation_minima": best.tolist(), "epoch1_test_mae": float(test1[1]),
        "epoch2_test_mae": float(test2[1]),
        "finding": "component-wise validation minima coexist with the full test vector from the latest epoch improving any component"}

    # Numerical illustration of the axes used by original layer_norm; no TF execution.
    features = np.array([[[[1., 3.], [5., 7.]]]])
    def normalized(a):
        return (a - a.mean(axis=(2, 3), keepdims=True)) / np.sqrt(a.var(axis=(2, 3), keepdims=True) + 1e-6)
    other_node_changed = features.copy()
    other_node_changed[:, :, 1, :] += 10
    before = normalized(features)[0, 0, 0].tolist()
    after = normalized(other_node_changed)[0, 0, 0].tolist()
    assert not np.allclose(before, after)
    result["layer_norm_dependency_illustration"] = {"node0_before": before, "node0_after_node1_change": after,
        "scope": "NumPy illustration of axes [2,3] in layers.py:43; not a TF equivalence test"}
    (HERE / "audit-results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
