# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Tests for the AddTree kernel module."""

import math

import numpy as np
import torch
from botorch.utils.testing import BotorchTestCase
from botorch_community.models.addtree.kernels import (
    AddTreeDeltaKernel,
    build_addtree_kernel,
)
from botorch_community.models.addtree.parameter import (
    clear_state,
    NodePath,
    Parameter,
    ParameterNode,
)


def _build_small_tree(seed: int = 0):
    rng = np.random.default_rng(seed)
    clear_state()
    root = ParameterNode(Parameter("root", 2, rng.random(2)))
    x1 = ParameterNode(Parameter("x1", 2, rng.random(2)))
    x2 = ParameterNode(Parameter("x2", 3, rng.random(3)))
    root.add_child(x1)
    root.add_child(x2)
    root.finish_add_child()
    return root, x1, x2


class TestAddTreeDeltaKernel(BotorchTestCase):
    def test_basic_equality(self) -> None:
        kern = AddTreeDeltaKernel(active_dims=(0,))
        x1 = torch.tensor([[0.0], [1.0], [-1.0]], dtype=torch.float64)
        # Compute as a 1-d kernel.
        K = kern(x1).to_dense()
        expected = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        self.assertTrue(torch.allclose(K, expected))

    def test_diag(self) -> None:
        kern = AddTreeDeltaKernel(active_dims=(0,))
        x1 = torch.tensor([[0.0], [1.0], [-1.0]], dtype=torch.float64)
        K_diag = kern(x1, diag=True).to_dense()
        self.assertTrue(torch.allclose(K_diag, torch.ones(3, dtype=torch.float64)))

    def test_active_dims_slicing(self) -> None:
        # Multi-dim input; only column 1 should drive the delta.
        kern = AddTreeDeltaKernel(active_dims=(1,))
        x1 = torch.tensor(
            [[0.0, 5.0], [1.0, 5.0], [9.0, 6.0]], dtype=torch.float64
        )
        K = kern(x1).to_dense()
        expected = torch.tensor(
            [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
        )
        self.assertTrue(torch.allclose(K, expected))

    def test_no_learnable_parameters(self) -> None:
        kern = AddTreeDeltaKernel(active_dims=(0,))
        params = list(kern.parameters())
        self.assertEqual(len(params), 0)


class TestBuildAddtreeKernel(BotorchTestCase):
    def test_requires_finalised_tree(self) -> None:
        clear_state()
        root = ParameterNode(Parameter("root", 0))
        # Don't call finish_add_child().
        with self.assertRaises(ValueError):
            build_addtree_kernel(root)

    def test_kernel_shape_and_psd(self) -> None:
        torch.set_default_dtype(torch.float64)
        root, x1, x2 = _build_small_tree()
        kern = build_addtree_kernel(root)

        # 5 random encoded vectors, alternating between path 0->x1 and 0->x2.
        np.random.seed(42)
        vecs = []
        for i in range(5):
            path = root.select_path("0" if i % 2 == 0 else "1")
            for node in path.path:
                node.parameter.set_rand()
            vecs.append(path.path2vec(root.obs_dim))
        X = torch.tensor(np.stack(vecs), dtype=torch.float64)

        K = kern(X).to_dense().detach()
        self.assertEqual(K.shape, (5, 5))
        # Symmetry.
        self.assertTrue(torch.allclose(K, K.T, atol=1e-12))
        # PSD check via Cholesky (with tiny jitter).
        try:
            torch.linalg.cholesky(K + 1e-6 * torch.eye(5, dtype=K.dtype))
        except RuntimeError as e:  # pragma: no cover
            self.fail(f"Kernel matrix is not PSD: {e}")

    def test_diagonal_dominates(self) -> None:
        # For the same point evaluated twice, K[i, i] should equal the
        # outer outputscale times the number of additive components.
        torch.set_default_dtype(torch.float64)
        root, _, _ = _build_small_tree()
        kern = build_addtree_kernel(root)

        path = root.select_path("0")
        v = path.path2vec(root.obs_dim)
        X = torch.tensor(np.stack([v, v]), dtype=torch.float64)
        K = kern(X).to_dense().detach()
        # Three additive components (root + x1 + x2). For identical points,
        # each delta is 1 and each RBF is 1, so K[0,0] == outputscale * 3.
        outputscale = kern.outputscale.item()
        self.assertAlmostEqual(K[0, 0].item(), 3.0 * outputscale, places=5)

    def test_path_separation(self) -> None:
        # Two different paths sharing only the root component should have
        # K[i, j] strictly less than K[i, i] (which counts all components).
        torch.set_default_dtype(torch.float64)
        root, _, _ = _build_small_tree()
        kern = build_addtree_kernel(root)

        v_a = NodePath([root, root.children[0]]).path2vec(root.obs_dim)
        v_b = NodePath([root, root.children[1]]).path2vec(root.obs_dim)
        X = torch.tensor(np.stack([v_a, v_b]), dtype=torch.float64)
        K = kern(X).to_dense().detach()
        self.assertGreater(K[0, 0].item(), K[0, 1].item())

    def test_lengthscale_bounds_match_george(self) -> None:
        # The default lengthscale interval is [exp(-3.5), exp(2)] in
        # plain-lengthscale space (translated from george's metric_bounds
        # = [(-7, 4)] which were on log(metric) = log(ell**2)).
        torch.set_default_dtype(torch.float64)
        root, _, _ = _build_small_tree()
        kern = build_addtree_kernel(root)

        # Find the first RBF and check its lengthscale_constraint.
        from gpytorch.kernels import RBFKernel

        rbf_kernels = [
            m for m in kern.modules() if isinstance(m, RBFKernel)
        ]
        self.assertGreater(len(rbf_kernels), 0)
        constraint = rbf_kernels[0].raw_lengthscale_constraint
        self.assertAlmostEqual(constraint.lower_bound.item(), math.exp(-3.5), places=5)
        self.assertAlmostEqual(constraint.upper_bound.item(), math.exp(2.0), places=5)
