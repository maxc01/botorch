# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""End-to-end AddTree BO example on the Jenatton-small synthetic function.

Direct port of ``examples/addtree_jenatton_small.py`` from the upstream
``addtree`` repo, using BoTorch / GPyTorch instead of ``george``. The
synthetic objective and tree structure are identical to the original.

Run from the BoTorch repo root with::

    python -m botorch_community.models.addtree.examples.jenatton_small

The optimum of Jenatton-small is ``0.1``; a reasonable BO budget of
50-100 iterations should reliably reach within 0.05 of it.

Contributor: maxc01
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any

import numpy as np
import torch
from botorch import fit_gpytorch_mll
from botorch_community.acquisition.addtree import optimize_addtree_acqf
from botorch_community.models.addtree.model import AddTreeGP
from botorch_community.models.addtree.parameter import (
    clear_state,
    Parameter,
    ParameterNode,
)
from gpytorch.mlls import ExactMarginalLogLikelihood


# ---------------------------------------------------------------------------
# Tree construction (faithful port of space_utils/addtree_cs_jenatton_small.py)
# ---------------------------------------------------------------------------

NAME2METHOD = {
    "x2": "left",
    "x3": "right",
    "x4": "left",
    "x5": "right",
    "x6": "left",
    "x7": "right",
}


def build_tree():
    """Return the root of the Jenatton-small tree."""
    clear_state()
    root = ParameterNode(Parameter("root", 0))
    x2 = ParameterNode(Parameter("x2", 1))
    x3 = ParameterNode(Parameter("x3", 1))
    x4 = ParameterNode(Parameter("x4", 1))
    x5 = ParameterNode(Parameter("x5", 1))
    x6 = ParameterNode(Parameter("x6", 1))
    x7 = ParameterNode(Parameter("x7", 1))

    root.add_child(x2)
    root.add_child(x3)
    x2.add_child(x4)
    x2.add_child(x5)
    x3.add_child(x6)
    x3.add_child(x7)

    root.finish_add_child()
    return root


def path2funcparam(path) -> dict[str, dict[str, Any]]:
    """Convert a ``path[1:]`` (i.e. without root) to a nested dict."""
    layer_names = ["L1", "L2"]
    params: dict[str, dict[str, Any]] = {}
    for layer_name, node in zip(layer_names, path):
        params[layer_name] = {}
        params[layer_name]["cat_value"] = NAME2METHOD[node.name]
        if node.parameter.data.shape == (1,):
            params[layer_name]["cont_value"] = node.parameter.data.item()
        else:
            params[layer_name]["amount"] = node.parameter.data.tolist()
    return params


# ---------------------------------------------------------------------------
# Objective function (faithful port; library-minimised, optimum value 0.1)
# ---------------------------------------------------------------------------


def obj_func(params: dict[str, dict[str, Any]]) -> dict[str, float]:
    SHIFT = 0.5

    if (
        params["L1"]["cat_value"] == "left"
        and params["L2"]["cat_value"] == "left"
    ):
        value = (
            params["L1"]["cont_value"]
            + (params["L2"]["cont_value"] - SHIFT) ** 2
            + 0.1
        )
    elif (
        params["L1"]["cat_value"] == "left"
        and params["L2"]["cat_value"] == "right"
    ):
        value = (
            params["L1"]["cont_value"]
            + (params["L2"]["cont_value"] - SHIFT) ** 2
            + 0.2
        )
    elif (
        params["L1"]["cat_value"] == "right"
        and params["L2"]["cat_value"] == "left"
    ):
        value = (
            params["L1"]["cont_value"]
            + (params["L2"]["cont_value"] - SHIFT) ** 2
            + 0.3
        )
    elif (
        params["L1"]["cat_value"] == "right"
        and params["L2"]["cat_value"] == "right"
    ):
        value = (
            params["L1"]["cont_value"]
            + (params["L2"]["cont_value"] - SHIFT) ** 2
            + 0.4
        )
    else:
        raise ValueError("parameter names are not correct")

    return {"value": value, "value_sigma": 1e-9}


# ---------------------------------------------------------------------------
# BO loop
# ---------------------------------------------------------------------------


def main(
    n_init: int = 5,
    n_iter: int = 100,
    beta: float = 1.0,
    seed: int = 0,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Run AddTree BO on Jenatton-small. Returns summary statistics."""
    logger = logging.getLogger("addtree.examples.jenatton_small")
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)

    root = build_tree()
    obs_dim = root.obs_dim

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    X_list: list[np.ndarray] = []
    Y_list: list[float] = []  # store *negated* (so we maximise)
    history: list[dict[str, Any]] = []

    # ------- Random init -------
    for i in range(n_init):
        path = root.random_path(rand_data=True)
        params = path2funcparam(path[1:])
        info = obj_func(params)
        X_list.append(path.path2vec(obs_dim))
        Y_list.append(-info["value"])  # negate for maximisation
        record = {
            "iteration": i + 1,
            "phase": "init",
            "params": params,
            "value": info["value"],
        }
        history.append(record)
        logger.info(
            "iter %3d (init):  y=%.4f (best=%.4f)",
            i + 1,
            info["value"],
            -max(Y_list),
        )
        if output_dir is not None:
            with open(os.path.join(output_dir, f"iter_{i+1}.json"), "w") as f:
                json.dump(record, f)

    # ------- BO loop -------
    for i in range(n_init, n_iter):
        train_X = torch.tensor(np.stack(X_list), dtype=torch.float64)
        train_Y = torch.tensor(Y_list, dtype=torch.float64).unsqueeze(-1)

        model = AddTreeGP(root, train_X, train_Y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        x_new, path_id, path = optimize_addtree_acqf(
            model,
            root,
            beta=beta,
            num_restarts=2,
            raw_samples=100,
        )

        # Decode: write the on-path continuous data back into the nodes,
        # then translate to the user-facing nested dict.
        x_np = x_new.detach().cpu().numpy()
        for node in path.path:
            if node.parameter.dim > 0:
                node.parameter.data = x_np[node.param_axes]

        params = path2funcparam(path[1:])
        info = obj_func(params)
        X_list.append(x_np)
        Y_list.append(-info["value"])

        record = {
            "iteration": i + 1,
            "phase": "bo",
            "path_id": path_id,
            "params": params,
            "value": info["value"],
        }
        history.append(record)
        logger.info(
            "iter %3d (bo, path %s):  y=%.4f (best=%.4f)",
            i + 1,
            path_id,
            info["value"],
            -max(Y_list),
        )
        if output_dir is not None:
            with open(os.path.join(output_dir, f"iter_{i+1}.json"), "w") as f:
                json.dump(record, f)

    best_y = -max(Y_list)
    summary = {
        "best_value": best_y,
        "best_iteration": int(np.argmin([h["value"] for h in history])) + 1,
        "n_init": n_init,
        "n_iter": n_iter,
        "history": history,
    }
    logger.info("FINAL best_value = %.4f (optimum = 0.1)", best_y)
    return summary


def _cli() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_init", type=int, default=5)
    p.add_argument("--n_iter", type=int, default=100)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", type=str, default=None)
    args = p.parse_args()
    main(**vars(args))


if __name__ == "__main__":
    _cli()
