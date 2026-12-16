"""Run the STGCN comparison serially, with a fresh TF1 process per run."""
import argparse
import csv
import hashlib
import json
import math
import msvcrt
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE_TOOLS = ROOT / "step2/agent2"
sys.path.insert(0, str(BASELINE_TOOLS))
from run_baseline import hardware, memory, now, write_json


SELECTION = "mean_mae_across_horizons_then_earliest_epoch"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate(mode):
    powershell_env = os.environ.copy()
    # Windows PowerShell must resolve its own modules when launched from pwsh.
    powershell_env.pop("PSMODULEPATH", None)
    check = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "workflow/check-progress.ps1")],
        cwd=str(ROOT), env=powershell_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    report = check.stdout.decode("utf-8", errors="replace")
    passed = "step2: PASSED" in report.splitlines() and check.returncode in (0, 1)
    if mode != "smoke":
        passed = passed and check.returncode == 0 and "Current phase: comparison" in report.splitlines()
    if not passed:
        raise RuntimeError(f"Project workflow does not allow {mode}.\n{report}")
    return report


def run_inputs(config):
    config_file = HERE / "queue.json"
    reference_file = ROOT / config["reference_config"]
    graph_manifest_file = ROOT / config["graph_manifest"]
    series = ROOT / config["series_csv"]
    if sha256(series) != config["series_sha256"]:
        raise ValueError(f"Series SHA256 differs from accepted data: {series}")

    items = read_json(graph_manifest_file)["graphs"]
    graphs = {}
    for name in config["graphs"]:
        item, = [entry for entry in items if entry["name"] == name]
        adjacency = item["arrays"]["adjacency"]
        path = ROOT / adjacency["path"]
        if sha256(path) != adjacency["file_sha256"]:
            raise ValueError(f"Adjacency SHA256 differs from the graph manifest: {path}")
        graphs[name] = {
            "name": name,
            "adjacency": adjacency["path"],
            "adjacency_sha256": adjacency["file_sha256"],
            "adjacency_array_sha256": adjacency["array_sha256"],
            "generation_seed": item["generation_seed"],
            "node_order_sha256": item["node_order_sha256"],
        }
    if len({item["node_order_sha256"] for item in graphs.values()}) != 1:
        raise ValueError("Graphs must share the original sensor order")

    if config["validation_selection"] != SELECTION:
        raise ValueError("The configured checkpoint rule needs a matching implementation")
    reference = read_json(reference_file)
    return graphs, {
        "upstream_commit": reference["upstream_commit"],
        "cli": reference["cli"],
        "architecture": reference["architecture"],
        "data": reference["data"],
        "evaluation": reference["evaluation"],
        "series_csv": config["series_csv"],
        "series_sha256": config["series_sha256"],
        "reference_config_sha256": sha256(reference_file),
        "requirements_lock_sha256": sha256(reference_file.with_name("requirements-lock.txt")),
        "queue_config_sha256": sha256(config_file),
        "graph_manifest_sha256": sha256(graph_manifest_file),
        "validation_selection": config["validation_selection"],
    }


def schedule(config, options):
    if options.mode == "smoke":
        return [(config["smoke"]["graph"], config["smoke"]["training_seed"])]
    seeds = config["training_seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("The comparison requires three distinct training seeds")
    if options.seed is None:
        seeds = seeds[:1] if options.mode == "first" else seeds[1:]
    elif options.seed not in seeds:
        raise ValueError("The requested seed is outside the configured series")
    else:
        seeds = [options.seed]
    names = [options.graph] if options.graph else config["graphs"]
    return [(name, seed) for seed in seeds for name in names]


def source_files(source):
    files = sorted(path for path in source.rglob("*.py")
                   if not any(part.startswith(".") or part == "__pycache__"
                              for part in path.relative_to(source).parts))
    return {path.relative_to(source): sha256(path) for path in files}


def snapshot_source(source, target, files):
    for relative, expected in files.items():
        output = target / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(source / relative), str(output))
        if sha256(output) != expected:
            raise RuntimeError(f"Model source changed while copying {relative}")


def launch(options):
    config = read_json(HERE / "queue.json")
    if options.graph and options.graph not in config["graphs"]:
        raise ValueError("Unknown graph")
    if options.mode == "smoke" and (options.graph or options.seed is not None):
        raise ValueError("The smoke graph and seed are set in queue.json")
    graph_inputs, shared = run_inputs(config)
    runs = schedule(config, options)
    label = options.label or "default"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Label can contain letters, digits, underscores and hyphens")
    suite = HERE / "runs" / ("smoke" if options.mode == "smoke" else "comparison") / label

    if options.plan:
        for name, seed in runs:
            graph = graph_inputs[name]
            print(f"{name} / training_seed={seed} / graph_seed={graph['generation_seed']} / "
                  f"{(suite / f'{name}-seed{seed}').relative_to(ROOT)}")
        return

    gate(options.mode)
    if options.source is None:
        raise ValueError("Pass --source with the adapted source directory supplied by agent 3")
    source = options.source.resolve()
    required = ("graph_inputs.py", "models/base_model.py", "models/trainer.py", "models/tester.py",
                "data_loader/data_utils.py", "utils/math_utils.py")
    if any(not (source / path).is_file() for path in required):
        raise ValueError(f"Expected a complete adapted STGCN source tree at {source}")
    if source == suite or source in suite.parents:
        raise ValueError("The model source must be separate from the run output")

    files = source_files(source)
    common = dict(shared, source_sha256={path.as_posix(): digest for path, digest in files.items()},
                  driver_sha256=sha256(Path(__file__)))
    for recorded in suite.glob("*/run.json"):
        previous = read_json(recorded)
        if any(previous[key] != value for key, value in common.items()):
            raise RuntimeError(f"Source or configuration differs from {recorded}; use a separate label")
    for name, seed in runs:
        run = suite / f"{name}-seed{seed}"
        if (run / "result.json").is_file() and read_json(run / "result.json")["status"] == "completed":
            print(f"Already completed {run.relative_to(ROOT)}", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=False)
        definition = dict(common, mode=options.mode, graph=graph_inputs[name], training_seed=seed,
                          model_source=str(source), command=subprocess.list2cmdline([sys.executable] + sys.argv))
        if options.mode == "smoke":
            definition["smoke"] = config["smoke"]
        snapshot_source(source, run / "source", files)
        shutil.copyfile(__file__, str(run / "execution-driver.py"))
        write_json(run / "run.json", definition)
        print(f"Starting {run.relative_to(ROOT)}", flush=True)
        with (run / "stdout.log").open("wb") as stdout, (run / "stderr.log").open("wb") as stderr:
            task = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "-u", str(Path(__file__)), "--worker", str(run)],
                cwd=str(ROOT), stdout=stdout, stderr=stderr,
            )
        if task.returncode != 0 or not (run / "result.json").is_file():
            raise RuntimeError(f"Run stopped (exit {task.returncode}); see {run / 'stderr.log'}")
        print(f"Finished {run.relative_to(ROOT)}", flush=True)


def metric_rows(np, multi_pred, evaluation, session, model, windows, stats, cli, steps):
    preds, count = multi_pred(
        session, model["predictions"], windows, cli.batch_size, cli.n_his, cli.n_pred, steps,
    )
    if count != len(windows):
        raise RuntimeError("Evaluation did not cover every requested window")
    truth = windows[:, cli.n_his + steps, :, :]
    values = evaluation(truth, preds, stats).reshape(-1, 3)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Evaluation returned a non-finite metric")
    return [
        {"horizon_minutes": int(step + 1) * 5, "windows": int(count),
         "mape_fraction": float(mape), "mape_percent": float(100 * mape),
         "mae": float(mae), "rmse": float(rmse)}
        for step, (mape, mae, rmse) in zip(steps, values)
    ], preds, truth


def prepare_training_graph(tf, build_training_graph, cli, blocks, adjacency, seed, window_count, smoke):
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(seed)
        training = build_training_graph(adjacency, blocks, cli, window_count)
        trainable = tf.trainable_variables()
        checked_gradients = []
        if smoke:
            for gradient, variable in zip(training.gradients, trainable):
                if gradient is None:
                    raise RuntimeError(f"No gradient for {variable.name}")
                value = gradient.values if isinstance(gradient, tf.IndexedSlices) else gradient
                checked_gradients.append(tf.check_numerics(value, variable.name))
        return graph, {
            "inputs": training.inputs, "keep": training.keep_prob, "loss": training.loss,
            "predictions": training.prediction, "global_step": training.global_steps,
            "train_op": training.train_op, "gradients": checked_gradients, "trainable": trainable,
            "variables": tf.global_variables(), "initialize": tf.global_variables_initializer(),
            "saver": tf.train.Saver(max_to_keep=math.ceil(cli.epoch / cli.save)),
        }


def checkpoint_hashes(checkpoint):
    prefix = Path(checkpoint)
    return {path.name: sha256(path) for path in sorted(prefix.parent.glob(prefix.name + ".*"))}


def train(run, definition):
    started = time.perf_counter()
    started_at = now()
    smoke = definition["mode"] == "smoke"
    (run / "workflow-check.log").write_text(gate(definition["mode"]), encoding="utf-8")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
    os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    sys.path.insert(0, str(run / "source"))
    import numpy as np
    import tensorflow as tf
    from data_loader.data_utils import data_gen, gen_batch
    from graph_inputs import load_pems_graph
    from models.tester import multi_pred
    from models.trainer import build_training_graph
    from utils.math_utils import evaluation

    cli = argparse.Namespace(**definition["cli"])
    series_file = ROOT / definition["series_csv"]
    graph_input = load_pems_graph(ROOT, definition["graph"]["name"], series_file)
    if graph_input.adjacency_sha256 != definition["graph"]["adjacency_array_sha256"]:
        raise ValueError("Adjacency changed after queue preparation")
    if graph_input.node_order_sha256 != definition["graph"]["node_order_sha256"]:
        raise ValueError("Sensor order changed after queue preparation")
    seed = definition["training_seed"]
    np.random.seed(seed)
    source_data = definition["data"]
    data = data_gen(str(series_file), tuple(source_data["days_train_val_test"]), cli.n_route,
                    source_data["window_length"], source_data["day_slot"])
    counts = [data.get_len(split) for split in ("train", "val", "test")]
    if counts != source_data["window_counts_derived"]:
        raise ValueError(f"Unexpected window counts: {counts}")
    stats = data.get_stats()
    train_windows = data.get_data("train")
    validation_windows = data.get_data("val")
    steps = np.asarray(definition["evaluation"]["horizons_steps"]) - 1
    epochs = cli.epoch
    batches = math.ceil(len(train_windows) / cli.batch_size)
    batches_to_train = batches
    if smoke:
        epochs = 1
        batches_to_train = definition["smoke"]["training_batches"]
        validation_windows = validation_windows[:definition["smoke"]["validation_windows"]]

    build_args = (tf, build_training_graph, cli, definition["architecture"]["blocks_argument"],
                  graph_input.adjacency, seed, len(train_windows), smoke)
    graph, model = prepare_training_graph(*build_args)
    session_config = tf.ConfigProto(device_count={"GPU": 0}, intra_op_parallelism_threads=2,
                                    inter_op_parallelism_threads=2)
    checkpoint_dir = run / "checkpoint"
    checkpoint_dir.mkdir()
    parameters = sum(int(np.prod(variable.shape.as_list())) for variable in model["trainable"])
    train_indices = np.arange(len(train_windows))
    measured_hardware = hardware()
    probe = {model["inputs"]: train_windows[:cli.batch_size, :cli.n_his + 1], model["keep"]: 1.0}
    best_score = float("inf")
    training_seconds = validation_seconds = checkpoint_seconds = 0.0
    expected_values = expected_pred = expected_loss = None
    candidates = []
    trainer_start = time.perf_counter()
    with tf.Session(graph=graph, config=session_config) as session:
        session.run(model["initialize"])
        initial_weights = session.run(model["trainable"])
        initial_hashes = {var.name: hashlib.sha256(value.tobytes()).hexdigest()
                          for var, value in zip(model["trainable"], initial_weights)}
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            order_hash = hashlib.sha256()
            batch_gen = gen_batch(train_indices, cli.batch_size, dynamic_batch=True, shuffle=True)
            for batch_index, indices in enumerate(batch_gen, start=1):
                order_hash.update(indices.astype("<i8", copy=False).tobytes())
                batch = train_windows[indices]
                feed = {model["inputs"]: batch[:, :cli.n_his + 1], model["keep"]: 1.0}
                loss, _, *_ = session.run(
                    [model["loss"], model["train_op"]] + model["gradients"], feed_dict=feed,
                )
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {batch_index}")
                if batch_index == batches_to_train:
                    break
            train_wall = time.perf_counter() - start
            training_seconds += train_wall
            global_step = int(session.run(model["global_step"]))
            if global_step != epoch * batches_to_train:
                raise RuntimeError(f"Unexpected optimizer step: {global_step}")

            record = {"epoch": epoch, "global_step": global_step, "last_batch_loss": float(loss),
                      "training_seconds": train_wall, "train_indices_sha256": order_hash.hexdigest()}
            if smoke or epoch % cli.save == 0:
                start = time.perf_counter()
                validation, _, _ = metric_rows(
                    np, multi_pred, evaluation, session, model, validation_windows, stats, cli, steps,
                )
                validation_wall = time.perf_counter() - start
                validation_seconds += validation_wall
                score = sum(row["mae"] for row in validation) / len(validation)
                start = time.perf_counter()
                candidate = model["saver"].save(session, str(checkpoint_dir / "STGCN"),
                                                  global_step=global_step)
                hashes = checkpoint_hashes(candidate)
                save_wall = time.perf_counter() - start
                checkpoint_seconds += save_wall
                candidates.append({
                    "epoch": epoch, "global_step": global_step, "validation_mean_mae": score,
                    "validation": validation, "checkpoint": Path(candidate).relative_to(run).as_posix(),
                    "sha256": hashes,
                })
                record.update(validation_mean_mae=score, validation_seconds=validation_wall,
                              checkpoint_seconds=save_wall)
                if score < best_score:
                    best_score, best_epoch, best_step = score, epoch, global_step
                    best_validation, checkpoint = validation, candidate
            with (run / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            validation_text = f", validation mean MAE {record['validation_mean_mae']:.8f}" \
                if "validation_mean_mae" in record else ""
            print(f"Epoch {epoch}/{epochs}, step {global_step}{validation_text}", flush=True)

        if smoke:
            trained_weights = session.run(model["trainable"])
            if all(np.array_equal(before, after) for before, after in zip(initial_weights, trained_weights)):
                raise RuntimeError("The optimizer did not change any trainable weights")
            expected_values = session.run(model["variables"])
            if not all(np.all(np.isfinite(value)) for value in expected_values):
                raise FloatingPointError("Non-finite values in the saved TF variables")
            expected_pred, expected_loss = session.run([model["predictions"], model["loss"]], feed_dict=probe)
            if not np.all(np.isfinite(expected_pred)) or not math.isfinite(expected_loss):
                raise FloatingPointError("Non-finite checkpoint probe")

    trainer_seconds = time.perf_counter() - trainer_start
    if len(candidates) != (1 if smoke else epochs // cli.save):
        raise RuntimeError("Checkpoint candidates did not cover every scheduled validation epoch")
    write_json(run / "candidates.json", candidates)
    restored_graph, restored = prepare_training_graph(*build_args)
    restored_probe = {restored["inputs"]: train_windows[:cli.batch_size, :cli.n_his + 1], restored["keep"]: 1.0}
    start = time.perf_counter()
    with tf.Session(graph=restored_graph, config=session_config) as session:
        restored["saver"].restore(session, checkpoint)
        restored_step = int(session.run(restored["global_step"]))
        restore_seconds = time.perf_counter() - start
        if restored_step != best_step:
            raise RuntimeError(f"Restored step {restored_step} differs from selected step {best_step}")

        start = time.perf_counter()
        if smoke:
            expected_names = [var.name for var in model["variables"]]
            actual_names = [var.name for var in restored["variables"]]
            if expected_names != actual_names:
                raise RuntimeError("Checkpoint variable names changed in the fresh graph")
            for name, expected, actual in zip(expected_names, expected_values, session.run(restored["variables"])):
                np.testing.assert_array_equal(actual, expected, err_msg=name)
            pred, loss = session.run([restored["predictions"], restored["loss"]], feed_dict=restored_probe)
            np.testing.assert_allclose(pred, expected_pred, rtol=1e-5, atol=1e-6, equal_nan=False)
            np.testing.assert_allclose(loss, expected_loss, rtol=1e-5, atol=1e-6, equal_nan=False)
            restore_check = {
                "global_variables_exact": len(expected_names),
                "prediction_max_abs_diff": float(np.max(np.abs(pred - expected_pred))),
                "loss_before": float(expected_loss), "loss_after": float(loss),
                "finite_gradients": len(model["gradients"]), "weights_changed": True,
                "prediction_and_loss_atol": 1e-6, "prediction_and_loss_rtol": 1e-5,
            }
            split, windows = "val", validation_windows
        else:
            restore_check = None
            split, windows = "test", data.get_data("test")
        final_metrics, predictions, truth = metric_rows(
            np, multi_pred, evaluation, session, restored, windows, stats, cli, steps,
        )
        final_seconds = time.perf_counter() - start

    np.savez_compressed(str(run / f"{split}-predictions.npz"), truth=truth, predictions=predictions,
                        mean=stats["mean"], std=stats["std"], horizons_steps=steps + 1)
    rows = [dict(row, split="val", epoch=best_epoch) for row in best_validation]
    if not smoke:
        rows += [dict(row, split="test", epoch=best_epoch) for row in final_metrics]
    with (run / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(run / "result.json", {
        "status": "completed", "mode": definition["mode"], "started_at_utc": started_at,
        "finished_at_utc": now(), "graph": definition["graph"], "training_seed": seed,
        "epochs": epochs, "optimizer_steps": global_step, "selected_epoch": best_epoch,
        "selected_step": best_step, "selected_score": best_score, "normalization": stats,
        "checkpoint": Path(checkpoint).relative_to(run).as_posix(),
        "checkpoint_sha256": checkpoint_hashes(checkpoint),
        "initial_trainable_sha256": initial_hashes,
        "restore_check": restore_check, "final_split": split, "restored_metrics": final_metrics,
        "metrics": rows, "trainable_parameters": int(parameters), "hardware": measured_hardware,
        "memory": memory(), "platform": platform.platform(), "python": sys.version,
        "tensorflow": tf.__version__, "numpy": np.__version__, "gpu_memory": "not applicable, CPU only",
        "seconds": {"training_batches": training_seconds, "validation": validation_seconds,
                    "training_validation_checkpoint": trainer_seconds,
                    "checkpoint": checkpoint_seconds, "restore": restore_seconds,
                    "final_evaluation_and_probe": final_seconds, "worker": time.perf_counter() - started},
    })


def worker(run):
    # The worker holds the lock even if the supervising process is interrupted.
    with (HERE / "runs/.training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another comparison or smoke worker is already training") from error
        definition = read_json(run / "run.json")
        train(run, definition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Adapted STGCN source tree")
    parser.add_argument("--mode", choices=("smoke", "first", "remaining"), default="first")
    parser.add_argument("--plan", action="store_true", help="Verify data and adjacency hashes, then list runs")
    parser.add_argument("--graph", help="Run only this graph from the configured series")
    parser.add_argument("--seed", type=int, help="Run only this training seed from the configured series")
    parser.add_argument("--label", help="Use a separate output label for a retry")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.worker is not None:
        worker(options.worker)
    else:
        launch(options)


if __name__ == "__main__":
    main()
