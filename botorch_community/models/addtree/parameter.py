# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Tree definition for AddTree.

Ports ``addtree/parameter.py`` from https://github.com/maxc01/addtree
verbatim with only cosmetic changes (header, line-length wrapping). The
module is pure ``numpy``/Python and has **no** dependency on ``george``,
``torch``, or ``gpytorch`` so the encoding logic can be reused unchanged.

Important gotchas (preserved from the original):

* :data:`NAME2NODE` is a *module-level mutable global*. Constructing two
  ``ParameterNode`` instances with the same name raises ``ValueError``.
  Always call :func:`clear_state` before building a new tree.
* After wiring up children, the root must call
  :meth:`ParameterNode.finish_add_child`; this assigns ``bfs_index``,
  ``param_axes`` and ``obs_dim``. Nothing works (kernel build, ``path2vec``)
  before this is done.
* The flat encoding produced by :meth:`NodePath.path2vec` uses ``-1`` as the
  "this node is not on the selected path" sentinel.

The v2 usability roadmap (see ``PORT_TO_BOTORCH_PLAN.md`` §12) replaces
this state-ful API with a registry-free declarative spec; this v1 port
keeps the original API to enable parity testing against ``george``.

Contributor: maxc01
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


NAME2NODE: Dict[str, "ParameterNode"] = {}


def clear_state() -> None:
    """Reset the module-level :data:`NAME2NODE` registry."""
    global NAME2NODE
    NAME2NODE = {}


def get_state() -> Dict[str, "ParameterNode"]:
    """Return the current :data:`NAME2NODE` registry (mostly for debugging)."""
    return NAME2NODE


class NodePath:
    """A list of :class:`ParameterNode` objects representing a root-to-leaf path."""

    def __init__(self, path: Sequence["ParameterNode"]):
        """Wrap a sequence of nodes as a path."""
        self.path = path

    def path2dict(self) -> Dict[str, np.ndarray]:
        """Transform a path to a dict, which is then passed to the obj. function."""
        param_dict = {node.name: node.parameter.data for node in self.path}
        return param_dict

    def path2vec(self, obs_dim: int) -> np.ndarray:
        """Transform a path to a flat vector that can be added to a Storage."""
        param_dict = self.path2dict()
        return self.dict2vec(param_dict, obs_dim)

    def dict2vec(
        self, param_dict: Dict[str, np.ndarray], obs_dim: int
    ) -> np.ndarray:
        """Transform a dict into the flat BFS-encoded vector.

        IMPORTANT: The basic pattern is "first set flag, second set data" --
        the order matters because slot indices for the categorical flag
        and continuous data can interleave.
        """
        bfs_repr = np.array([-1] * obs_dim, dtype="f")
        for k, v in param_dict.items():
            node = NAME2NODE[k]
            bfs_repr[node.bfs_index] = node.local_id
            bfs_repr[node.param_axes] = v

        return bfs_repr

    def axes(self) -> list:
        """Return the concatenated continuous-parameter axes for this path."""
        _axes: list = []
        for node in self.path:
            _axes.extend(node.param_axes)
        return _axes

    def set_data(self, x: np.ndarray) -> "NodePath":
        """Write the contiguous data vector ``x`` back into the per-node parameters."""
        i = 0
        for node in self.path:
            node.parameter.data = x[i : (i + node.parameter.dim)]
            i += node.parameter.dim

        return self

    def rand(self, n: int, obs_dim: int, quasi: bool = False) -> np.ndarray:
        """Draw ``n`` random points constrained to this path.

        Args:
            n: Number of points to draw.
            obs_dim: Total dimensionality of the BFS encoding (``root.obs_dim``).
            quasi: If True, use a Halton sequence (requires the optional
                ``ghalton`` package, imported lazily).

        Returns:
            ``n x obs_dim`` array. Off-path slots are ``-1``; on-path
            categorical slots are set to the node's ``local_id`` and on-path
            continuous slots are sampled in ``[0, 1]``.
        """
        if quasi:
            import ghalton  # local import: optional dep

            a = -np.ones((n, obs_dim))
            for node in self.path:
                sequencer = ghalton.Halton(node.parameter.dim)
                a[:, node.bfs_index] = node.local_id
                a[:, node.param_axes] = sequencer.get(n)
        else:
            a = -np.random.rand(n, obs_dim)
            for node in self.path:
                a[:, node.bfs_index] = node.local_id
                a[:, node.param_axes] *= -1
        return a

    def __getitem__(self, idx):
        return self.path[idx]

    def __repr__(self) -> str:
        return "->".join([node.name for node in self.path])


class Parameter:
    """A named continuous parameter of a fixed dimensionality."""

    def __init__(self, name: str, dim: int, data: Optional[np.ndarray] = None):
        """Create a named ``dim``-dimensional continuous parameter."""
        self.name = name
        self.dim = dim
        self.data = data
        if data is None:
            self.set_rand()

    def set_rand(self) -> None:
        self.data = np.random.rand(self.dim)

    def __repr__(self) -> str:
        data_repr = ", ".join(["{:.2f}".format(i) for i in self.data])
        return "{}: [{}]".format(self.name, data_repr)


class ParameterNode:
    """A node in the AddTree parameter tree.

    Each node owns a :class:`Parameter`. Use :meth:`add_child` to wire up
    children, then call :meth:`finish_add_child` on the root exactly once
    to finalise the BFS encoding.
    """

    def __init__(self, parameter: Parameter):
        """Wrap a :class:`Parameter` as a tree node and register it globally."""
        self.parameter = parameter
        self.name = parameter.name
        # TODO: use ID instead of name to index node, because name can
        # duplicate but ID cannot.
        if self.name in NAME2NODE:
            raise ValueError(f"Node {self.name} already in the tree.")
        NAME2NODE[self.name] = self
        self.parent: Optional["ParameterNode"] = None
        # A valid local_id starts at 0; -1 indicates "no categorical
        # contribution" (used for the typical zero-dim root).
        self.local_id: int = 0 if parameter.dim > 0 else -1
        self.depth: int = 0
        self.children: list[ParameterNode] = []

    def add_child(self, child: "ParameterNode") -> None:
        child.depth = self.depth + 1
        child.parent = self
        child.local_id = len(self.children)
        self.children.append(child)

    def __repr__(self) -> str:
        return self.parameter.name

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ParameterNode):
            return NotImplemented
        return self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def finish_add_child(self) -> None:
        """Finalise the tree by computing BFS-indices and ``obs_dim``."""
        bfs_template: list = []

        def set_index(node):
            n_start = len(bfs_template)
            n_end = n_start + node.parameter.dim + 1
            node.bfs_index = n_start
            node.param_axes = list(range(n_start + 1, n_end))
            bfs_template.extend([-1] * (1 + node.parameter.dim))

        self._bfs(func=set_index)
        self.obs_dim = len(bfs_template)

        self.bfs_template = np.asarray(bfs_template, dtype="f")

    def _bfs(self, func=None, *func_args, **func_kwargs) -> None:
        bfs_queue: list[ParameterNode] = []
        bfs_queue.append(self)
        while len(bfs_queue):
            node = bfs_queue.pop(0)
            if callable(func):
                func(node, *func_args, **func_kwargs)
            for child in node.children:
                bfs_queue.append(child)

    def _dfs(self, func=None, *func_args, **func_kwargs) -> None:
        """Pre-order DFS."""

        def preorder(node):
            if callable(func):
                func(node, *func_args, **func_kwargs)
            for child in self.children:
                preorder(child)

        preorder(self)

    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def bfs_nodes(self) -> list["ParameterNode"]:
        all_nodes: list[ParameterNode] = []

        def collect_node(node):
            all_nodes.append(node)

        self._bfs(func=collect_node)
        return all_nodes

    def random_path(self, rand_data: bool = False) -> NodePath:
        """Generate a random path from this node to a leaf."""
        path: list[ParameterNode] = []

        def _sample(node):
            if rand_data:
                node.parameter.set_rand()
            path.append(node)
            if node.is_leaf():
                return
            else:
                child = np.random.choice(node.children)
                _sample(child)

        _sample(self)
        return NodePath(path)

    def select_path(self, path_id: str) -> NodePath:
        """Select a path from a string of child indices.

        ``path_id`` does **not** include the current node, e.g. ``"10"``
        means "second child of self, then first grandchild".
        """
        cur = self
        path = [cur]
        for local_id in path_id:
            local_id_int = int(local_id)
            path.append(cur.children[local_id_int])
            cur = cur.children[local_id_int]

        return NodePath(path)

    def all_pathids(self) -> Sequence[str]:
        """Return every leaf path-id (excluding the root's local_id)."""
        pathids: list[str] = []

        def preorder(node, cur_ids):
            cur_ids.append(str(node.local_id))
            if node.is_leaf():
                pathids.append("".join(cur_ids[1:]))
            for child in node.children:
                preorder(child, cur_ids)
            cur_ids.pop()

        cur_ids: list[str] = []
        preorder(self, cur_ids)
        return pathids

    def path_from_keys(self, keys) -> Sequence["ParameterNode"]:
        path = [self]
        for k in keys:
            path.append(NAME2NODE[k])
        return path
