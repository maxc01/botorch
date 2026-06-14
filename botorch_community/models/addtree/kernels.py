# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""AddTree covariance kernel for GPyTorch.

This module defines :class:`AddTreeDeltaKernel`, the GPyTorch equivalent of
``george.kernels.DeltaKernel`` used by the original AddTree implementation,
and :func:`build_addtree_kernel`, which assembles the additive
tree-structured kernel from a :class:`ParameterNode` tree.

The AddTree kernel is

.. math::
    k(x, x') = c \cdot \sum_{v \in \text{tree}}
        k_{\Delta,v}(\text{flag}_v(x), \text{flag}_v(x')) \cdot
        k_{\text{RBF},v}(\text{data}_v(x), \text{data}_v(x'))

where the sum runs over all BFS-ordered nodes of the tree. ``flag_v`` is the
node's ``local_id`` slot in the BFS-encoded vector, and ``data_v`` is the
contiguous block of continuous-parameter slots immediately after it.
Off-path slots are pinned to a sentinel ``-1`` (see
:meth:`NodePath.path2vec`).

References:

.. [Ma2020addtree]
    X. Ma and M. Blaschko. Additive Tree-Structured Covariance Function for
    Conditional Parameter Spaces in Bayesian Optimization. AISTATS 2020.

Contributor: maxc01
"""

from __future__ import annotations

import math
from functools import reduce

import torch
from gpytorch.constraints import Interval
from gpytorch.kernels import Kernel, RBFKernel, ScaleKernel
from torch import Tensor


# george: metric_bounds=[(-7, 4.0)]  -> log(metric); metric = lengthscale**2
# gpytorch lengthscale = ell. Hence ell in [exp(-7/2), exp(4/2)].
_LS_LOWER = math.exp(-7.0 / 2.0)
_LS_UPPER = math.exp(4.0 / 2.0)
# george: ConstantKernel(-0.69, bounds=[(-7, 4)]) -> log(c); c in [exp(-7), exp(4)].
_OS_LOWER = math.exp(-7.0)
_OS_UPPER = math.exp(4.0)
# george defaults: ExpSquaredKernel(0.5, ...) -> metric = 0.5 -> ell = sqrt(0.5).
_LS_INIT = math.sqrt(0.5)
# george: ConstantKernel(-0.69, ...) -> c = exp(-0.69) ~= 0.5.
_OS_INIT = math.exp(-0.69)


class AddTreeDeltaKernel(Kernel):
    r"""Hard delta kernel: ``K(x1, x2) = 1 if x1 == x2 else 0``.

    Mirrors ``george.kernels.DeltaKernel`` used by the original AddTree
    implementation. Stationary, no learnable parameters; intended to be
    multiplied by a continuous kernel (e.g. ``RBFKernel``) on a disjoint
    set of ``active_dims``.

    Notes:
        - Equality is exact tensor equality. The BFS-flag and ``local_id``
          slots in the AddTree encoding are integer-valued floats and are
          never the target of optimisation, so this is well-defined.
        - This kernel is **not** differentiable w.r.t. its inputs. The
          acquisition optimiser pins the flag dimensions via
          ``fixed_features`` so L-BFGS-B never sees them.
    """

    has_lengthscale = False
    is_stationary = True

    def forward(
        self,
        x1: Tensor,
        x2: Tensor,
        diag: bool = False,
        last_dim_is_batch: bool = False,
        **params,
    ) -> Tensor:
        if last_dim_is_batch:
            # GPyTorch convention: move the trailing dim into a batch dim.
            x1 = x1.transpose(-1, -2).unsqueeze(-1)
            x2 = x2.transpose(-1, -2).unsqueeze(-1)
        if diag:
            # Compute pairwise (i, i) entries only.
            eq = (x1 == x2).all(dim=-1)
            return eq.to(x1.dtype)
        eq = (x1.unsqueeze(-2) == x2.unsqueeze(-3)).all(dim=-1)
        return eq.to(x1.dtype)


def build_addtree_kernel(
    root,
    *,
    lengthscale_init: float = _LS_INIT,
    outputscale_init: float = _OS_INIT,
    lengthscale_bounds: tuple[float, float] = (_LS_LOWER, _LS_UPPER),
    outputscale_bounds: tuple[float, float] = (_OS_LOWER, _OS_UPPER),
) -> ScaleKernel:
    r"""Build the AddTree kernel for a finalised tree.

    Args:
        root: The root
            :class:`~botorch_community.models.addtree.parameter.ParameterNode`
            of the AddTree. ``root.finish_add_child()`` must have been
            called.
        lengthscale_init: Initial lengthscale for the per-node RBF kernels.
            Defaults to ``sqrt(0.5)`` (matches the george default
            ``ExpSquaredKernel(0.5)``).
        outputscale_init: Initial value of the outer ``ScaleKernel``.
            Defaults to ``exp(-0.69)`` (matches the george
            ``ConstantKernel(-0.69)`` default).
        lengthscale_bounds: ``(lower, upper)`` constraint for the RBF
            lengthscale. Defaults to ``(exp(-3.5), exp(2))`` -- the
            george ``metric_bounds=[(-7, 4.0)]`` translated from
            log-metric to plain lengthscale.
        outputscale_bounds: ``(lower, upper)`` constraint for the
            ``ScaleKernel.outputscale``. Defaults to ``(exp(-7), exp(4))``
            -- the george ``ConstantKernel(bounds=[(-7, 4)])`` translated
            from log-c to plain c.

    Returns:
        A :class:`ScaleKernel` wrapping the additive sum
        ``Sum_v DeltaKernel(active_dims=[bfs_index_v]) *
                 RBFKernel(active_dims=param_axes_v)``.
    """
    if not hasattr(root, "obs_dim"):
        raise ValueError(
            "root.obs_dim is undefined; did you forget to call "
            "root.finish_add_child() after wiring up children?"
        )

    ls_constraint = Interval(*lengthscale_bounds)
    os_constraint = Interval(*outputscale_bounds)

    components: list[Kernel] = []
    for node in root.bfs_nodes():
        delta = AddTreeDeltaKernel(active_dims=(node.bfs_index,))
        if len(node.param_axes) == 0:
            comp: Kernel = delta
        else:
            rbf = RBFKernel(
                ard_num_dims=len(node.param_axes),
                active_dims=tuple(node.param_axes),
                lengthscale_constraint=ls_constraint,
            )
            # Initialise lengthscale within bounds.
            init = max(lengthscale_bounds[0] * 1.01, lengthscale_init)
            init = min(lengthscale_bounds[1] * 0.99, init)
            with torch.no_grad():
                rbf.lengthscale = torch.full(
                    (1, len(node.param_axes)),
                    init,
                    dtype=torch.get_default_dtype(),
                )
            comp = delta * rbf
        components.append(comp)

    additive = reduce(lambda a, b: a + b, components)
    scaled = ScaleKernel(additive, outputscale_constraint=os_constraint)
    init_os = max(outputscale_bounds[0] * 1.01, outputscale_init)
    init_os = min(outputscale_bounds[1] * 0.99, init_os)
    with torch.no_grad():
        scaled.outputscale = init_os
    return scaled
