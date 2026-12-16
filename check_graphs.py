"""Check the three frozen graph operators without TensorFlow or a dataset."""
from pathlib import Path

import numpy as np

from paper64.external.utils.graph_tools import prepare_supports


def main():
    directory = Path(__file__).resolve().parent / "step2/agent3/artifacts"
    for name in ("original", "no_edges", "random_matched"):
        adjacency = np.load(directory / (name + "_adjacency.npy"))
        expected = np.load(directory / (name + "_supports_float32.npy"))
        _, _, actual, _ = prepare_supports(adjacency, k=3)
        np.testing.assert_equal(adjacency.shape, (228, 228))
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        if name == "no_edges":
            for block in np.hsplit(actual, 3):
                np.testing.assert_array_equal(block, np.diag(np.diag(block)))
        print(name, actual.shape, "OK")


if __name__ == "__main__":
    main()
