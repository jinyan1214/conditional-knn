"""Differentiable, batched inverse-Cholesky columns for a fixed sparse pattern.

The convention matches cholesky.py: C[order, order]**(-1) ~= L @ L.T.
Only local covariance blocks are dense. Neither C nor L @ L.T is assembled.
The ordering/search is CPU-only and happens once, outside autograd.
"""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm


def geometric_sparsity(x, max_neighbors=64, rho=2.0, p=2,
                       ordering="maximin", feature_dims=None,
                       feature_scales=None, seed=0):
    """Return (order, sparsity) in ordered coordinates.

    max_neighbors counts the diagonal. Maximin uses the CPU package's p-maximin
    ordering and radius rho * length, capped by the nearest max_neighbors rows.
    Random/natural ordering uses capped nearest later neighbors without a radius.
    Event/domain identifiers should be excluded via feature_dims.

    Existing compiled KoLesky extensions are needed only for maximin ordering.
    A suffix KD-tree is periodically rebuilt so query memory stays bounded by
    the remaining pool, rather than forming a full distance matrix.
    """
    x = np.asarray(torch.as_tensor(x).detach().cpu(), dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite (n, d) array.")
    if max_neighbors < 1 or int(max_neighbors) != max_neighbors:
        raise ValueError("max_neighbors must be a positive integer.")
    if not math.isfinite(rho) or rho < 1 or p < 1 or int(p) != p:
        raise ValueError("rho must be finite and >= 1; p must be a positive integer.")
    dims = tuple(range(x.shape[1])) if feature_dims is None else tuple(feature_dims)
    if not dims or len(set(dims)) != len(dims) or any(d < 0 or d >= x.shape[1] for d in dims):
        raise ValueError("feature_dims must select distinct valid columns.")
    scales = np.ones(len(dims)) if feature_scales is None else np.asarray(feature_scales)
    if scales.shape != (len(dims),) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("feature_scales must contain one positive finite divisor per feature.")
    features = x[:, dims] / scales
    lengths = None
    if ordering == "maximin":
        try:
            from .ordering import p_reverse_maximin
        except ImportError as exc:
            raise ImportError("Maximin requires the compiled KoLesky extensions. "
                              "Build them or choose ordering='random'/'natural'.") from exc
        order, lengths = p_reverse_maximin(features, p=int(p))
    elif ordering == "random":
        order = np.random.default_rng(seed).permutation(len(x))
    elif ordering == "natural":
        order = np.arange(len(x))
    else:
        raise ValueError("ordering must be maximin, random, or natural.")
    features = features[order]
    tree, offset, sparsity = cKDTree(features), 0, {}
    for i in tqdm(range(len(x)), desc="Building sparsity pattern", disable=not tqdm):
        if i - offset > (len(x) - offset) // 2:
            tree, offset = cKDTree(features[i:]), i
        wanted = min(int(max_neighbors) - 1, len(x) - i - 1)
        count = min(tree.n, max(1, wanted + 1))
        while True:
            distances, indices = tree.query(features[i], k=count)
            indices = np.atleast_1d(indices) + offset
            distances = np.atleast_1d(distances)
            valid = indices > i
            rows, dist = indices[valid], distances[valid]
            if len(rows) >= wanted or count == tree.n:
                break
            count = min(tree.n, 2 * count)
        rows, dist = rows[:wanted], dist[:wanted]
        if lengths is not None:
            rows = rows[dist <= rho * lengths[i]]
        sparsity[i] = [i] + sorted(rows.tolist())
    return np.asarray(order, dtype=np.int64), sparsity


class FixedSparseInverseCholesky(nn.Module):
    """Batch independent local solves for a fixed lower-triangular sparsity.

    sparsity[i] lists ordered rows of column i, including i itself. Existing CPU
    sparsity dictionaries (without aggregated Empty placeholders) can be passed
    directly. For a CPU CSC factor use its indices/indptr to recover this mapping.
    Buckets use power-of-two sizes, padding with independent unit-variance rows.
    checkpoint_blocks recomputes local blocks in backward to avoid retaining all
    n local covariance matrices. Factor values still require O(nnz) storage.
    """

    def __init__(self, order, sparsity, batch_size=256, jitter=1e-6,
                 checkpoint_blocks=True, max_batch_entries=2_000_000):
        super().__init__()
        order = np.asarray(order)
        n = len(order)
        if order.ndim != 1 or not n or not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError("order must be a nonempty permutation of 0..n-1.")
        if (batch_size < 1 or int(batch_size) != batch_size or max_batch_entries < 1
                or int(max_batch_entries) != max_batch_entries):
            raise ValueError("batch_size and max_batch_entries must be positive integers.")
        if not math.isfinite(jitter) or jitter < 0:
            raise ValueError("jitter must be finite and nonnegative.")
        self.batch_size = int(batch_size)
        max_batch_entries = int(max_batch_entries)
        self.jitter = float(jitter)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.register_buffer("order", torch.as_tensor(order.copy(), dtype=torch.long))
        self.n = n
        columns, buckets = [], {}
        for i in range(n):
            raw = np.asarray(sparsity[i])
            if raw.ndim != 1 or not len(raw) or not np.issubdtype(raw.dtype, np.integer):
                raise ValueError("Each sparsity column must be a nonempty integer sequence.")
            rows = np.sort(raw.astype(np.int64))
            if rows[0] != i or rows[-1] >= n or len(np.unique(rows)) != len(rows):
                raise ValueError("Each column must contain its diagonal and unique rows >= column.")
            columns.append(rows)
            width = 1 << (len(rows) - 1).bit_length()
            buckets.setdefault(width, []).append(i)
        self._batch_count = 0
        all_rows, all_cols = [], []
        for width, cols in sorted(buckets.items()):
            if width * width > max_batch_entries:
                raise ValueError("A local block exceeds max_batch_entries; reduce neighbors or raise the budget.")
            chunk_size = min(self.batch_size, max_batch_entries // (width * width))
            for start in range(0, len(cols), chunk_size):
                chunk = cols[start:start + chunk_size]
                indices = np.zeros((len(chunk), width), dtype=np.int64)
                mask = np.zeros_like(indices, dtype=bool)
                for k, i in enumerate(chunk):
                    rows = columns[i]
                    indices[k, :len(rows)] = rows
                    mask[k, :len(rows)] = True
                all_rows.append(indices[mask].copy())
                all_cols.append(np.repeat(np.asarray(chunk, dtype=np.int64), mask.sum(axis=1)))
                b = self._batch_count
                self.register_buffer(f"indices_{b}", torch.from_numpy(indices))
                self.register_buffer(f"mask_{b}", torch.from_numpy(mask))
                self.register_buffer(f"positions_{b}", torch.from_numpy(np.flatnonzero(mask.reshape(-1))))
                self._batch_count += 1
        self.register_buffer("row", torch.from_numpy(np.concatenate(all_rows)))
        self.register_buffer("col", torch.from_numpy(np.concatenate(all_cols)))

    @property
    def nnz(self):
        return self.row.numel()

    def _solve_block(self, x, indices, mask, covariance):
        local_x = x[indices]
        matrix = covariance(local_x)
        if not torch.is_tensor(matrix):
            matrix = matrix.to_dense()
        expected = (*indices.shape, indices.shape[1])
        if matrix.shape != expected:
            raise ValueError(f"covariance must support batched inputs; expected {expected}, got {matrix.shape}.")
        valid = mask.to(matrix.dtype)
        matrix = matrix * (valid.unsqueeze(-1) * valid.unsqueeze(-2))
        # Jitter applies only to real observations; dummy rows are independent.
        matrix = 0.5 * (matrix + matrix.mT)
        matrix = matrix + torch.diag_embed((1 - valid) + self.jitter * valid)
        # Defer error inspection until all batches are launched, avoiding one
        # host/device synchronization per small GPU factorization batch.
        chol, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
        rhs = matrix.new_zeros((*indices.shape, 1))
        rhs[:, 0, 0] = 1
        solved = torch.cholesky_solve(rhs, chol).squeeze(-1)
        return solved / solved[:, :1].sqrt(), info

    def forward(self, train_x, covariance):
        """Return differentiable nonzero values aligned with self.row/self.col.

        covariance(x) must return observation covariances of shape (B, s, s)
        for x of shape (B, s, d), including likelihood noise exactly once.
        """
        if train_x.ndim != 2 or len(train_x) != self.n:
            raise ValueError("train_x must have shape (len(order), d).")
        if train_x.device != self.order.device:
            raise ValueError("Move the factor module and train_x to the same device.")
        x = train_x[self.order]
        values, infos = [], []
        for b in range(self._batch_count):
            indices, mask = getattr(self, f"indices_{b}"), getattr(self, f"mask_{b}")
            if self.checkpoint_blocks and torch.is_grad_enabled():
                block, info = checkpoint(self._solve_block, x, indices, mask, covariance,
                                         use_reentrant=False)
            else:
                block, info = self._solve_block(x, indices, mask, covariance)
            # Boolean GPU indexing would compute nonzero indices dynamically
            # and synchronize. The fixed pattern lets us cache these positions.
            values.append(block.reshape(-1).index_select(0, getattr(self, f"positions_{b}")))
            infos.append(info)
        if torch.cat(infos).ne(0).any():
            raise RuntimeError("A local observation covariance is not positive definite. "
                               "Check the kernel/noise or increase jitter.")
        return torch.cat(values)

    def precision_statistics(self, values, residual):
        """Return alpha = L(L.T r) and diag(LL.T), in factor ordering."""
        if values.shape != self.row.shape or residual.shape != (self.n,):
            raise ValueError("Expected values (nnz,) and ordered residual (n,).")
        z = residual.new_zeros(self.n).index_add(0, self.col, values * residual[self.row])
        alpha = residual.new_zeros(self.n).index_add(0, self.row, values * z[self.col])
        diagonal = values.new_zeros(self.n).index_add(0, self.row, values.square())
        return alpha, diagonal
