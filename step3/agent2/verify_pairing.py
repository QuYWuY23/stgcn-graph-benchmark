"""Check matching initial weights and shuffled window indices for paired seeds."""
import argparse
import hashlib
import sys

from run_queue import HERE, ROOT, gate, prepare_training_graph, read_json, run_inputs, write_json


def main():
    gate("smoke")
    config = read_json(HERE / "queue.json")
    graphs, shared = run_inputs(config)
    cli = argparse.Namespace(**shared["cli"])
    blocks = shared["architecture"]["blocks_argument"]
    count = shared["data"]["window_counts_derived"][0]
    smoke = HERE / "runs/smoke/default/original-seed2026"
    smoke_result = read_json(smoke / "result.json")
    smoke_epoch = read_json(smoke / "epochs.jsonl")
    sys.path.insert(0, str(smoke / "source"))

    import numpy as np
    import tensorflow as tf
    from data_loader.data_utils import gen_batch
    from graph_inputs import load_pems_graph
    from models.trainer import build_training_graph

    session_config = tf.ConfigProto(device_count={"GPU": 0}, intra_op_parallelism_threads=2,
                                    inter_op_parallelism_threads=2)
    checks = {}
    for seed in config["training_seeds"]:
        runs = {}
        for name in graphs:
            np.random.seed(seed)
            graph_input = load_pems_graph(ROOT, name, ROOT / shared["series_csv"])
            graph, model = prepare_training_graph(
                tf, build_training_graph, cli, blocks, graph_input.adjacency, seed, count, False,
            )
            with tf.Session(graph=graph, config=session_config) as session:
                session.run(model["initialize"])
                variables = {var.name: hashlib.sha256(value.tobytes()).hexdigest()
                             for var, value in zip(model["trainable"], session.run(model["trainable"]))}
            batches = list(gen_batch(np.arange(count), cli.batch_size, dynamic_batch=True, shuffle=True))
            order = np.concatenate(batches).astype("<i8", copy=False)
            np.testing.assert_array_equal(np.sort(order), np.arange(count))
            runs[name] = variables, order
        weights, order = runs["original"]
        for name, (other_weights, other_order) in runs.items():
            if other_weights != weights:
                raise RuntimeError(f"Initial weights differ for {name}, seed {seed}")
            np.testing.assert_array_equal(other_order, order, err_msg=f"{name}, seed {seed}")
        if seed == smoke_result["training_seed"]:
            if smoke_result["initial_trainable_sha256"] != weights:
                raise RuntimeError("Initial weights differ from the executed smoke run")
            prefix = order[:smoke_result["optimizer_steps"] * cli.batch_size]
            if hashlib.sha256(prefix.tobytes()).hexdigest() != smoke_epoch["train_indices_sha256"]:
                raise RuntimeError("First shuffled indices differ from the executed smoke run")
        checks[seed] = {"graphs": list(runs), "initial_trainable_variables_matched": len(weights),
                        "first_epoch_windows_matched": len(order),
                        "first_epoch_indices_sha256": hashlib.sha256(order.tobytes()).hexdigest()}
    write_json(HERE / "pairing-verification.json", {
        "scope": "initialization and first epoch index order; no training or evaluation",
        "source_sha256": read_json(smoke / "run.json")["source_sha256"],
        "matches_executed_smoke_prefix": True, "checks": checks,
    })
    print("Initial weights and first-epoch order matched for all nine pairs of graph and training seed.")


if __name__ == "__main__":
    main()
