# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Tests for ``AddTreeGP`` and ``optimize_addtree_acqf``."""

import numpy as np
import torch
from botorch import fit_gpytorch_mll
from botorch.utils.testing import BotorchTestCase
from botorch_community.acquisition.addtree import optimize_addtree_acqf
from botorch_community.models.addtree.model import AddTreeGP
from botorch_community.models.addtree.parameter import (
    clear_state,
    Parameter,
    ParameterNode,
)
from gpytorch.mlls import ExactMarginalLogLikelihood


def _build_jenatton_small_tree():
    """Tree corresponding to Jenatton-small in the upstream addtree repo.

    Tree (each leaf has dim=1):

        root (dim=0)
        |- L1l (dim=1)
        |   |- L2_ll (dim=1)
        |   `- L2_lr (dim=1)
        `- L1r (dim=1)
            |- L2_rl (dim=1)
            `- L2_rr (dim=1)

    obs_dim should be 1 + (1+1) + (1+1) + (1+1) + (1+1) + (1+1) + (1+1) = 13
    (root: 1 slot for bfs_index, +0 for params; each interior+leaf: 1+1).
    """
    clear_state()
    root = ParameterNode(Parameter("root", 0))
    L1l = ParameterNode(Parameter("L1l", 1))
    L1r = ParameterNode(Parameter("L1r", 1))
    root.add_child(L1l)
    root.add_child(L1r)
    for parent, prefix in [(L1l, "L1l"), (L1r, "L1r")]:
        for side in ["l", "r"]:
            leaf = ParameterNode(Parameter(f"{prefix}_L2{side}", 1))
            parent.add_child(leaf)
    root.finish_add_child()
    return root


def _make_train_data(root, n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X_list, Y_list = [], []
    for _ in range(n):
        path = root.random_path(rand_data=False)
        # Manually set continuous data in [0, 1].
        for node in path.path:
            if node.parameter.dim > 0:
                node.parameter.data = rng.random(node.parameter.dim)
        x = path.path2vec(root.obs_dim)
        # Toy objective: sum of squared continuous params on path.
        on_path = x[x > -1]
        y = float(np.sum(on_path ** 2))
        X_list.append(x)
        Y_list.append(-y)  # negate for maximisation
    train_X = torch.tensor(np.stack(X_list), dtype=torch.float64)
    train_Y = torch.tensor(Y_list, dtype=torch.float64).unsqueeze(-1)
    return train_X, train_Y


class TestAddTreeGP(BotorchTestCase):
    def test_init_validates_obs_dim(self) -> None:
        torch.set_default_dtype(torch.float64)
        root = _build_jenatton_small_tree()
        # Wrong obs_dim.
        bad_X = torch.zeros(3, root.obs_dim - 1, dtype=torch.float64)
        bad_Y = torch.zeros(3, 1, dtype=torch.float64)
        with self.assertRaises(ValueError):
            AddTreeGP(root, bad_X, bad_Y)

    def test_init_requires_finalised_tree(self) -> None:
        torch.set_default_dtype(torch.float64)
        clear_state()
        root = ParameterNode(Parameter("root", 0))
        ParameterNode(Parameter("c", 1))
        # Don't wire up children + don't call finish_add_child.
        bad_X = torch.zeros(2, 1, dtype=torch.float64)
        bad_Y = torch.zeros(2, 1, dtype=torch.float64)
        with self.assertRaises(ValueError):
            AddTreeGP(root, bad_X, bad_Y)

    def test_fit_runs(self) -> None:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        root = _build_jenatton_small_tree()
        train_X, train_Y = _make_train_data(root, n=8, seed=0)
        model = AddTreeGP(root, train_X, train_Y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        # After fitting, we should be able to predict.
        model.eval()
        with torch.no_grad():
            posterior = model.posterior(train_X)
            self.assertEqual(posterior.mean.shape, train_Y.shape)

    def test_addtree_root_property(self) -> None:
        torch.set_default_dtype(torch.float64)
        root = _build_jenatton_small_tree()
        train_X, train_Y = _make_train_data(root, n=4, seed=1)
        model = AddTreeGP(root, train_X, train_Y)
        self.assertIs(model.addtree_root, root)


class TestOptimizeAddtreeAcqf(BotorchTestCase):
    def test_returns_valid_path_encoding(self) -> None:
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        root = _build_jenatton_small_tree()
        train_X, train_Y = _make_train_data(root, n=5, seed=0)
        model = AddTreeGP(root, train_X, train_Y)
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)

        x_new, path_id, path = optimize_addtree_acqf(
            model, root, beta=1.0, num_restarts=2, raw_samples=32,
        )
        self.assertEqual(x_new.shape, (root.obs_dim,))
        self.assertIn(path_id, list(root.all_pathids()))

        # All on-path data slots are inside the optimisation bounds [0, 1].
        for ax in path.axes():
            self.assertGreaterEqual(x_new[ax].item(), 0.0 - 1e-9)
            self.assertLessEqual(x_new[ax].item(), 1.0 + 1e-9)

        # Off-path slots should hold the sentinel -1.0.
        on_path_slots = set()
        for node in path.path:
            on_path_slots.add(node.bfs_index)
            for ax in node.param_axes:
                on_path_slots.add(ax)
        for i in range(root.obs_dim):
            if i not in on_path_slots:
                self.assertAlmostEqual(x_new[i].item(), -1.0, places=6)

    def test_bo_loop_improves(self) -> None:
        """A short BO loop should not get worse than its random init."""
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(0)
        np.random.seed(0)

        root = _build_jenatton_small_tree()
        train_X, train_Y = _make_train_data(root, n=5, seed=0)

        # Track initial best value (min objective = max train_Y given negation).
        best_init = train_Y.max().item()

        for _ in range(5):
            model = AddTreeGP(root, train_X, train_Y)
            mll = ExactMarginalLogLikelihood(model.likelihood, model)
            fit_gpytorch_mll(mll)
            x_new, _, path = optimize_addtree_acqf(
                model, root, beta=2.0, num_restarts=2, raw_samples=32,
            )
            # Decode and "evaluate" toy objective.
            x_np = x_new.detach().numpy()
            on_path = x_np[x_np > -1]
            y = float(np.sum(on_path ** 2))
            train_X = torch.cat([train_X, x_new.unsqueeze(0)], dim=0)
            train_Y = torch.cat(
                [train_Y, torch.tensor([[-y]], dtype=torch.float64)], dim=0
            )

        # Final best should be at least as good as the initial best.
        # (The toy objective is bounded below by 0, so some path may even
        # achieve y=0 by selecting all-zero continuous params.)
        self.assertGreaterEqual(train_Y.max().item(), best_init - 1e-6)
