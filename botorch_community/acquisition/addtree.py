# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Acquisition-function optimisation for the AddTree conditional space.

The AddTree parameter space is a *finite* set of root-to-leaf paths each
indexing a *continuous* sub-space of varying dimensionality. The original
implementation enumerates every path id, draws a coarse grid on the
on-path axes, and runs L-BFGS-B on the seeds with the lowest LCB
(see ``addtree.acq.optimize_acq``).

Here we follow the same enumeration strategy but delegate the continuous
optimisation to BoTorch's :func:`~botorch.optim.optimize.optimize_acqf`
with a ``fixed_features`` dict that pins every off-path slot to the
sentinel ``-1`` and every on-path BFS-flag slot to the node's
``local_id``. Only the continuous on-path axes remain free for L-BFGS-B.

Sign convention:
    BoTorch maximises; the original AddTree minimises. Negate the
    observed objective values when constructing the model (see
    :class:`~botorch_community.models.addtree.model.AddTreeGP`) and use
    a maximisation acquisition function such as
    :class:`~botorch.acquisition.UpperConfidenceBound`. This module's
    default acquisition factory does so automatically.

Contributor: maxc01
"""

from __future__ import annotations

from typing import Callable

import torch
from botorch.acquisition import AcquisitionFunction, UpperConfidenceBound
from botorch.models.model import Model
from botorch.optim import optimize_acqf
from torch import Tensor


def _default_acqf_factory(beta: float) -> Callable[[Model], AcquisitionFunction]:
    def factory(model: Model) -> AcquisitionFunction:
        return UpperConfidenceBound(model=model, beta=beta, maximize=True)

    return factory


def optimize_addtree_acqf(
    model,
    root,
    *,
    beta: float = 1.0,
    pb_L: float = 0.0,
    pb_R: float = 1.0,
    num_restarts: int = 2,
    raw_samples: int = 100,
    sentinel: float = -1.0,
    acqf_factory: Callable[[Model], AcquisitionFunction] | None = None,
) -> tuple[Tensor, str, "object"]:
    r"""Optimise an acquisition function over the AddTree conditional space.

    For each root-to-leaf path, we build an instance of the acquisition
    function, pin the off-path slots and the BFS-flag slots via
    ``fixed_features``, and call :func:`optimize_acqf` over the on-path
    continuous axes. The best (acquisition value, path) pair across all
    paths is returned.

    Args:
        model: A fitted :class:`~botorch_community.models.addtree.model.AddTreeGP`
            or any other GP whose covariance is the AddTree kernel and
            which exposes the original tree as ``model.addtree_root``
            (or via the ``root`` argument of this function).
        root: The AddTree root :class:`ParameterNode`. Pass explicitly if
            ``model.addtree_root`` is unavailable.
        beta: ``beta`` passed to the default
            :class:`~botorch.acquisition.UpperConfidenceBound`. Larger
            values favour exploration. Mapped from the original
            ``optimize_acq``'s ``kappa`` argument.
        pb_L: Lower bound for the on-path continuous axes during
            optimisation. Defaults to ``0.0``.
        pb_R: Upper bound for the on-path continuous axes during
            optimisation. Defaults to ``1.0``.
        num_restarts: Multi-start count for L-BFGS-B (forwarded to
            :func:`optimize_acqf`). Mapped from ``nb_seed``.
        raw_samples: Number of Sobol initialisation samples per path
            (forwarded to :func:`optimize_acqf`). Mapped from
            ``grid_size``.
        sentinel: Value used to pin off-path slots. Must match the
            sentinel produced by
            :meth:`~botorch_community.models.addtree.parameter.NodePath.path2vec`
            (``-1`` by default).
        acqf_factory: Optional callable ``model -> AcquisitionFunction``
            for users who want to swap in another acquisition function
            (e.g. ``ExpectedImprovement``). If ``None``, falls back to
            :class:`UpperConfidenceBound` with the supplied ``beta``.

    Returns:
        ``(best_x, best_path_id, best_path)`` where ``best_x`` is a
        ``(root.obs_dim,)`` tensor in the BFS encoding ready to be added
        to ``train_X``, ``best_path_id`` is the string id (e.g. ``"01"``)
        and ``best_path`` is the corresponding
        :class:`~botorch_community.models.addtree.parameter.NodePath`.
    """
    if not hasattr(root, "obs_dim"):
        raise ValueError(
            "root.obs_dim is undefined; did you forget to call "
            "root.finish_add_child()?"
        )

    factory = acqf_factory or _default_acqf_factory(beta=beta)
    obs_dim = root.obs_dim

    # Use the model's training-input dtype so optimize_acqf is happy.
    try:
        ref_tensor = model.train_inputs[0]
        dtype = ref_tensor.dtype
        device = ref_tensor.device
    except (AttributeError, IndexError):
        dtype = torch.get_default_dtype()
        device = torch.device("cpu")

    bounds = torch.tensor(
        [[pb_L] * obs_dim, [pb_R] * obs_dim],
        dtype=dtype,
        device=device,
    )

    best_value: float | None = None
    best_x: Tensor | None = None
    best_path_id: str | None = None
    best_path = None

    for path_id in root.all_pathids():
        path = root.select_path(path_id)
        on_path_data_axes: list[int] = []
        fixed_features: dict[int, float] = {}

        # 1) Pin every slot to sentinel ...
        for i in range(obs_dim):
            fixed_features[i] = float(sentinel)

        # 2) ... then unfix continuous data slots for nodes on this
        # path, and pin BFS-flag slots to the node's local_id.
        for node in path.path:
            fixed_features[node.bfs_index] = float(node.local_id)
            for ax in node.param_axes:
                fixed_features.pop(ax, None)
                on_path_data_axes.append(ax)

        acqf = factory(model)

        if not on_path_data_axes:
            # Degenerate: a path with no continuous params. Build the
            # single feasible point from fixed_features and evaluate.
            x = torch.full((1, 1, obs_dim), float(sentinel), dtype=dtype, device=device)
            for idx, val in fixed_features.items():
                x[..., idx] = val
            with torch.no_grad():
                val = acqf(x).item()
            x_cand = x.squeeze(0).squeeze(0)
        else:
            x_opt, val_t = optimize_acqf(
                acq_function=acqf,
                bounds=bounds,
                q=1,
                num_restarts=num_restarts,
                raw_samples=raw_samples,
                fixed_features=fixed_features,
            )
            val = val_t.item()
            x_cand = x_opt.squeeze(0)

        if best_value is None or val > best_value:
            best_value = val
            best_x = x_cand
            best_path_id = path_id
            best_path = path

    assert best_x is not None and best_path_id is not None and best_path is not None
    return best_x, best_path_id, best_path
