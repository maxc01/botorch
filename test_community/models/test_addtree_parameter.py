# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Tests for the AddTree :mod:`botorch_community.models.addtree.parameter` module.

These tests are a port of the upstream ``addtree`` repo's
``tests/test_parameter.py`` and exercise the BFS-encoding logic. They do
**not** depend on torch or gpytorch.
"""

import numpy as np
import pytest
from botorch.utils.testing import BotorchTestCase
from botorch_community.models.addtree.parameter import (
    clear_state,
    NodePath,
    Parameter,
    ParameterNode,
)
from pytest import approx


def _build_small_tree1():
    clear_state()
    root = ParameterNode(Parameter("root", 2, np.array([1, 2])))
    x1 = ParameterNode(Parameter("x1", 2, np.array([3.3, 4])))
    x2 = ParameterNode(Parameter("x2", 3, np.array([5, 6.6, 7])))
    root.add_child(x1)
    root.add_child(x2)
    root.finish_add_child()
    return root, x1, x2


def _build_large_tree():
    clear_state()
    root = ParameterNode(Parameter("root", 0))
    x1 = ParameterNode(Parameter("x1", 1))
    x2 = ParameterNode(Parameter("x2", 1))
    root.add_child(x1)
    root.add_child(x2)
    x3 = ParameterNode(Parameter("x3", 1))
    x4 = ParameterNode(Parameter("x4", 1))
    x1.add_child(x3)
    x1.add_child(x4)
    x5 = ParameterNode(Parameter("x5", 1))
    x6 = ParameterNode(Parameter("x6", 1))
    x2.add_child(x5)
    x2.add_child(x6)
    root.finish_add_child()
    return root


class TestAddTreeParameter(BotorchTestCase):
    def test_bfs_template(self) -> None:
        root, _, _ = _build_small_tree1()
        self.assertEqual(len(root.bfs_template), 10)
        self.assertTrue(np.all(root.bfs_template == np.array([-1] * 10)))

    def test_obs_dim(self) -> None:
        root, _, _ = _build_small_tree1()
        self.assertEqual(root.obs_dim, 10)

    def test_set_data(self) -> None:
        root, x1, x2 = _build_small_tree1()
        p1 = NodePath([root, x1]).set_data(np.array([9, 8, 7, 6], "f"))
        self.assertEqual(p1[0].parameter.data, approx(np.array([9, 8])))
        self.assertEqual(p1[1].parameter.data, approx(np.array([7, 6])))

        p2 = NodePath([root, x2]).set_data(np.array([8, 7, 6, 5, 4], "f"))
        self.assertEqual(p2[0].parameter.data, approx(np.array([8, 7])))
        self.assertEqual(p2[1].parameter.data, approx(np.array([6, 5, 4])))

    def test_path2dict(self) -> None:
        root, x1, x2 = _build_small_tree1()
        d1 = NodePath([root, x1]).path2dict()
        self.assertEqual(d1["root"], approx(np.array([1, 2])))
        self.assertEqual(d1["x1"], approx(np.array([3.3, 4])))

        d2 = NodePath([root, x2]).path2dict()
        self.assertEqual(d2["root"], approx(np.array([1, 2])))
        self.assertEqual(d2["x2"], approx(np.array([5, 6.6, 7])))

    def test_path2vec(self) -> None:
        root, x1, x2 = _build_small_tree1()
        self.assertEqual(
            NodePath([root, x1]).path2vec(root.obs_dim),
            approx(np.array([0, 1, 2, 0, 3.3, 4, -1, -1, -1, -1])),
        )
        self.assertEqual(
            NodePath([root, x2]).path2vec(root.obs_dim),
            approx(np.array([0, 1, 2, -1, -1, -1, 1, 5, 6.6, 7])),
        )

    def test_bfs_nodes(self) -> None:
        root, x1, x2 = _build_small_tree1()
        all_nodes = root.bfs_nodes()
        self.assertEqual(all_nodes[0], root)
        self.assertEqual(all_nodes[1], x1)
        self.assertEqual(all_nodes[2], x2)

    def test_select_path(self) -> None:
        root, x1, x2 = _build_small_tree1()
        path1 = root.select_path("0")
        self.assertEqual(path1[0], root)
        self.assertEqual(path1[1], x1)

        path2 = root.select_path("1")
        self.assertEqual(path2[0], root)
        self.assertEqual(path2[1], x2)

    def test_all_pathids(self) -> None:
        root, _, _ = _build_small_tree1()
        self.assertEqual(list(root.all_pathids()), ["0", "1"])

    def test_all_pathids_large(self) -> None:
        root = _build_large_tree()
        self.assertEqual(list(root.all_pathids()), ["00", "01", "10", "11"])

    def test_clear_state_required_for_duplicates(self) -> None:
        clear_state()
        ParameterNode(Parameter("dup", 1))
        with pytest.raises(ValueError):
            ParameterNode(Parameter("dup", 1))
        # After clear_state, the same name can be reused.
        clear_state()
        ParameterNode(Parameter("dup", 1))

    def test_random_path_terminates_at_leaf(self) -> None:
        root = _build_large_tree()
        for _ in range(10):
            p = root.random_path(rand_data=True)
            self.assertTrue(p[-1].is_leaf())
            self.assertGreaterEqual(len(p.path), 2)
