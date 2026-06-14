# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""AddTree GP regression model.

Wraps :class:`~botorch.models.gp_regression.SingleTaskGP` with the
covariance module produced by
:func:`~botorch_community.models.addtree.kernels.build_addtree_kernel`.

Contributor: maxc01
"""

from __future__ import annotations

from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from gpytorch.likelihoods import Likelihood
from gpytorch.means import Mean
from torch import Tensor

from botorch_community.models.addtree.kernels import build_addtree_kernel


class AddTreeGP(SingleTaskGP):
    r"""SingleTaskGP whose covariance is the AddTree kernel for a given tree.

    Use BFS-encoded inputs (see
    :meth:`~botorch_community.models.addtree.parameter.NodePath.path2vec`)
    of length ``root.obs_dim`` as ``train_X``.

    Sign convention:
        BoTorch maximises acquisition functions; the original AddTree
        algorithm minimises the objective (see ``optimize_acq`` in the
        upstream ``addtree`` repo, which uses ``argsort(...)[:nb_seed]``
        and ``LCB``). To match that behaviour, **negate the observed
        objective values before passing them as** ``train_Y`` (i.e.
        ``train_Y = -y_obs``) and use a maximisation acquisition such as
        :class:`~botorch.acquisition.UpperConfidenceBound`. The helper
        :func:`~botorch_community.acquisition.addtree.optimize_addtree_acqf`
        does exactly this.
    """

    def __init__(
        self,
        root,
        train_X: Tensor,
        train_Y: Tensor,
        train_Yvar: Tensor | None = None,
        likelihood: Likelihood | None = None,
        mean_module: Mean | None = None,
        outcome_transform: OutcomeTransform | None = None,
        input_transform: InputTransform | None = None,
    ) -> None:
        r"""Initialise an AddTreeGP.

        Args:
            root: The finalised AddTree root (``root.finish_add_child()``
                must have been called).
            train_X: ``batch_shape x n x root.obs_dim`` BFS-encoded inputs.
            train_Y: ``batch_shape x n x m`` observations (negated if
                minimising; see class docstring).
            train_Yvar: Optional observation noise variances.
            likelihood: Optional GPyTorch likelihood.
            mean_module: Optional mean module (default ``ConstantMean``).
            outcome_transform: Optional outcome transform. ``None`` keeps
                the BoTorch default (``Standardize``).
            input_transform: Optional input transform. Usually ``None``
                because the AddTree encoding is already structured.
        """
        if not hasattr(root, "obs_dim"):
            raise ValueError(
                "root.obs_dim is undefined; did you forget to call "
                "root.finish_add_child() after wiring up children?"
            )
        if train_X.shape[-1] != root.obs_dim:
            raise ValueError(
                f"train_X has last dim {train_X.shape[-1]} but "
                f"root.obs_dim={root.obs_dim}."
            )

        # Forward only the kwargs that the user actually overrode so the
        # SingleTaskGP defaults (e.g. ``Standardize`` outcome transform)
        # apply when not specified.
        kwargs: dict = {}
        if likelihood is not None:
            kwargs["likelihood"] = likelihood
        if mean_module is not None:
            kwargs["mean_module"] = mean_module
        if outcome_transform is not None:
            kwargs["outcome_transform"] = outcome_transform
        if input_transform is not None:
            kwargs["input_transform"] = input_transform

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            train_Yvar=train_Yvar,
            covar_module=build_addtree_kernel(root),
            **kwargs,
        )
        # Keep a reference for downstream utilities (acquisition optimiser).
        self._addtree_root = root

    @property
    def addtree_root(self):
        """The :class:`ParameterNode` root used to build this model."""
        return self._addtree_root
