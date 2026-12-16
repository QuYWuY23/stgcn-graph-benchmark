"""Restore the completed baseline and independently replay its full test set."""

import hashlib
import json
import os
from pathlib import Path
import re
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "step2/agent2/baseline-seed2026"
sys.path.insert(0, str(RUN / "source"))

from utils.math_graph import cheb_poly_approx, scaled_laplacian, weight_matrix


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    result = read_json(RUN / "result.json")
    manifest = read_json(RUN / "manifest.json")
    reference = read_json(ROOT / "step1/agent1/first-run-config.json")
    records = read_json(RUN / "source-manifest.json")["files"] + manifest["data_manifest"]["files"]
    for record in records:
        assert sha256((ROOT / record["path"]).read_bytes()) == record["sha256"], record["path"]
    assert sha256((RUN / "execution-driver.py").read_bytes()) == manifest["driver_sha256"]
    assert manifest["upstream_step1_fingerprint"] == sha256((ROOT / "step1/gate.json").read_bytes())
    assert manifest["execution_config"] == reference["cli"]
    assert manifest["blocks"] == reference["architecture"]["blocks_argument"]
    assert manifest["seed"] == 2026
    epochs = (RUN / "epochs.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["epoch"] for line in epochs] == list(range(1, 51))
    saves = (RUN / "saves.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in saves] == [1830, 3660, 5490, 7320, 9150]
    log_bytes = (RUN.parent / (RUN.name + ".log")).read_bytes()
    stdout = log_bytes.decode("utf-16" if log_bytes.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    assert [int(epoch) for epoch in re.findall(r"Epoch\s+(\d+) Training Time", stdout)] == list(range(50))
    assert "Training model finished!" in stdout and "Testing model finished!" in stdout

    data_dir = ROOT / "data/PeMSD7-M"
    raw = pd.read_csv(data_dir / "PeMSD7_V_228.csv", header=None).to_numpy()
    assert raw.shape == (44 * 288, 228) and np.isfinite(raw).all() and raw.min() > 0
    multiplicity = np.tile(np.convolve(np.ones(268), np.ones(21)), 34)
    train = raw[:34 * 288]
    mean = np.average(train.mean(axis=1), weights=multiplicity)
    std = np.sqrt(np.average(((train - mean) ** 2).mean(axis=1), weights=multiplicity))
    np.testing.assert_allclose([mean, std], [manifest["normalization"][key] for key in ("mean", "std")],
                               rtol=0, atol=1e-10)
    starts = np.repeat(np.arange(39, 44) * 288, 268) + np.tile(np.arange(268), 5)
    history = (raw[starts[:, None] + np.arange(12), :, None] - mean) / std
    truth = raw[starts[:, None] + [14, 17, 20], :, None].transpose(1, 0, 2, 3)
    adjacency = weight_matrix(str(data_dir / "PeMSD7_W_228.csv"))
    supports = cheb_poly_approx(scaled_laplacian(adjacency), 3, 228).astype(np.float32)
    checkpoint = str(ROOT / result["checkpoint"])
    assert checkpoint == tf.train.latest_checkpoint(str(RUN / "output/models"))
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.train.import_meta_graph(checkpoint + ".meta")

    session_config = tf.ConfigProto(intra_op_parallelism_threads=2, inter_op_parallelism_threads=2)
    with tf.Session(graph=graph, config=session_config) as session, np.load(RUN / "equivalence-input.npz") as probe:
        saver.restore(session, checkpoint)
        variables = {v.name: sha256(session.run(v).tobytes())
                     for v in graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)}
        assert len(variables) == 76 and variables == read_json(RUN / "variable-hashes.json")
        assert int(session.run(graph.get_tensor_by_name("Variable:0"))) == result["global_step"] == 9150
        parameters = int(sum(np.prod(v.shape.as_list()) for v in graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)))
        assert parameters == result["parameters"] == 333604
        kernel = session.run(graph.get_collection("graph_kernel")[0])
        with np.load(RUN / "original-graph.npz") as saved_graph:
            np.testing.assert_array_equal(adjacency, saved_graph["adjacency"])
            np.testing.assert_array_equal(kernel, saved_graph["supports"])
        np.testing.assert_allclose(kernel, supports, rtol=0, atol=1e-6)
        prediction_tensor = graph.get_collection("y_pred")[0]
        loss_tensor = graph.get_tensor_by_name(result["restore"]["loss_tensor"])
        prediction, loss = session.run([prediction_tensor, loss_tensor],
                                       {"data_input:0": probe["input"], "keep_prob:0": 1.0})
        np.testing.assert_allclose(prediction, probe["prediction"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(loss, probe["loss"], rtol=0, atol=1e-6)
        batches = []
        for offset in range(0, len(history), 50):
            window = np.pad(history[offset:offset + 50], [(0, 0), (0, 1), (0, 0), (0, 0)])
            forecasts = []
            for _ in range(9):
                prediction = session.run(prediction_tensor, {"data_input:0": window, "keep_prob:0": 1.0})
                window[:, :11] = window[:, 1:12]
                window[:, 11] = prediction
                forecasts.append(prediction)
            batches.append(np.stack(forecasts)[[2, 5, 8]])

    predictions = np.concatenate(batches, axis=1)
    with np.load(RUN / "test-predictions.npz") as exported:
        expected = exported["prediction_normalized"]
        np.testing.assert_allclose(predictions, expected, rtol=1e-5, atol=1e-4)
        prediction_delta = float(np.max(np.abs(predictions - expected)))
    error = predictions.astype(np.float64) * std + mean - truth
    axes = (1, 2, 3)
    metrics = np.column_stack([np.abs(error).mean(axis=axes), np.sqrt((error ** 2).mean(axis=axes)),
                               (100 * np.abs(error) / (truth + 1e-5)).mean(axis=axes)])
    reported = np.array([[row[key] for key in ("MAE", "RMSE", "MAPE_percent")]
                         for row in result["metrics"]["test"]])
    np.testing.assert_allclose(metrics, reported, rtol=1e-6, atol=2e-5)
    print(json.dumps({
        "status": "passed", "verified_source_and_data_files": len(records), "test_windows": len(history),
        "horizons_minutes": [15, 30, 45], "metric_order": ["MAE", "RMSE", "MAPE_percent"],
        "metrics": metrics.tolist(), "metric_max_abs_difference": float(np.max(np.abs(metrics - reported))),
        "prediction_normalized_max_abs_difference": prediction_delta,
        "kernel_max_abs_difference": float(np.max(np.abs(kernel - supports))),
        "checkpoint_global_variable_hashes": len(variables), "parameters": parameters,
        "epochs": len(epochs), "optimizer_steps": result["global_step"],
    }, indent=2))


if __name__ == "__main__":
    main()
