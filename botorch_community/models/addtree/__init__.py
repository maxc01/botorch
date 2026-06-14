# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""AddTree GP for tree-structured / conditional parameter spaces.

Implements the AddTree covariance kernel and Bayesian-optimisation utilities
from:

.. [Ma2020addtree]
    X. Ma and M. Blaschko. Additive Tree-Structured Covariance Function for
    Conditional Parameter Spaces in Bayesian Optimization. AISTATS 2020.

The original implementation (https://github.com/maxc01/addtree) was built on
top of a forked ``george`` GP backend; this version is a faithful port to
GPyTorch / BoTorch with no dependency on ``george``.

Contributor: maxc01
"""

from botorch_community.models.addtree.kernels import (
    AddTreeDeltaKernel,
    build_addtree_kernel,
)
from botorch_community.models.addtree.model import AddTreeGP
from botorch_community.models.addtree.parameter import (
    clear_state,
    NodePath,
    Parameter,
    ParameterNode,
)


__all__ = [
    "AddTreeDeltaKernel",
    "AddTreeGP",
    "NodePath",
    "Parameter",
    "ParameterNode",
    "build_addtree_kernel",
    "clear_state",
]
