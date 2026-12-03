"""Batched parallel KD-tree searches in inverse-Cholesky column order."""

import warnings

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm


def _validate_options(workers, batch_size):
    if workers != -1 and (workers < 1 or int(workers) != workers):
        raise ValueError("workers must be -1 or a positive integer.")
    if batch_size < 1 or int(batch_size) != batch_size:
        raise ValueError("search batch_size must be a positive integer.")


def cap_column_neighbors(rows, column, max_neighbors):
    """Cap a column, retaining its diagonal and the same subset on every rank.

    A column-local seed and canonical candidate order make selection independent
    of process RNG state, query ordering, CPU worker count and MPI ownership.
    """
    if max_neighbors is None or len(rows) <= max_neighbors:
        return rows
    warnings.warn(f"Sparsity pattern {len(rows)} exceeds upper limit ({max_neighbors})! selecting a reproducible subset.",
                  UserWarning, stacklevel=2)
    later = np.asarray(sorted(j for j in rows if j != column), dtype=np.int64)
    chosen = np.random.default_rng(int(column)).choice(
        later, max_neighbors - 1, replace=False)
    return [int(column)] + sorted(chosen.tolist())


def capped_knn_sparsity(features, max_neighbors=None, lengths=None, rho=2.0,
                        workers=-1, batch_size=256, progress=True,
                        max_query_entries=1_000_000):
    """Find nearest later neighbors using parallel, memory-bounded queries.

    Keep the original half-pool suffix rebuild schedule. Only unresolved queries
    are retried with a larger k; large k also reduces the query batch size.
    max_neighbors includes the diagonal. Radius filtering, if requested, is
    applied after nearest-neighbor selection, as in the original implementation.
    None removes the neighbor cap: include every later row within the radius,
    or every later row when lengths is None. The diagonal is always included.
    """
    _validate_options(workers, batch_size)
    if max_query_entries < 1:
        raise ValueError("max_query_entries must be positive.")
    n = len(features)
    if max_neighbors is None and lengths is not None:
        return radius_sparsity(
            features, lengths, rho, workers=workers, batch_size=batch_size,
            progress=progress)
    sparsity = {}
    if max_neighbors is None:
        # With no radius or cap, every later row qualifies. Avoid querying and
        # sorting all distances just to recover this known triangular pattern.
        with tqdm(total=n, desc="Building sparsity pattern", unit="columns",
                  disable=not progress, leave=True) as bar:
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                for i in range(start, end):
                    sparsity[i] = list(range(i, n))
                bar.update(end - start)
        return sparsity
    offset = 0
    with tqdm(total=n, desc="Building sparsity pattern", unit="columns",
              disable=not progress, leave=True) as bar:
        while offset < n:
            tree = cKDTree(features[offset:])
            end = min(n, offset + (n - offset) // 2 + 1)
            for start in range(offset, end, batch_size):
                pending = np.arange(start, min(end, start + batch_size))
                count = min(tree.n, max_neighbors)
                while len(pending):
                    retry = []
                    query_batch = max(1, max_query_entries // count)
                    for part in range(0, len(pending), query_batch):
                        columns = pending[part:part + query_batch]
                        distances, indices = tree.query(
                            features[columns], k=count, workers=workers)
                        distances = distances.reshape(len(columns), count)
                        indices = indices.reshape(len(columns), count) + offset
                        for i, rows, dist in zip(columns, indices, distances):
                            wanted = min(max_neighbors - 1, n - i - 1)
                            valid = rows > i
                            rows, dist = rows[valid], dist[valid]
                            if len(rows) < wanted and count < tree.n:
                                retry.append(i)
                                continue
                            rows, dist = rows[:wanted], dist[:wanted]
                            if lengths is not None:
                                rows = rows[dist <= rho * lengths[i]]
                            sparsity[int(i)] = [int(i)] + sorted(rows.tolist())
                            bar.update(1)
                    pending = np.asarray(retry, dtype=np.int64)
                    count = min(tree.n, 2 * count)
            offset = end
    return sparsity


def radius_sparsity(features, lengths, rho, *, workers=None, batch_size=256,
                    progress=True, comm=None, max_neighbors=None):
    """Radius search with suffix rebuilds, CPU workers and optional MPI shards.

    Each rank owns strided columns. The complete pattern is allgathered for the
    existing supernode grouping/factorization API. Default to one query worker
    per MPI rank to avoid every rank spawning all available CPU threads.
    """
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    workers = (1 if comm is not None else -1) if workers is None else workers
    _validate_options(workers, batch_size)
    n = len(features)
    sparsity = {}
    if not n:
        return sparsity
    # Compute the same rebuild boundaries as the sequential implementation.
    # Searches within each segment are independent and share one suffix tree.
    boundaries = [0]
    length_scale = lengths[0]
    for i in range(n):
        if lengths[i] > 2 * length_scale:
            boundaries.append(i)
            length_scale = lengths[i]
    boundaries.append(n)
    description = (f"Process {rank}/{size} neighbor search" if comm is not None
                   else "Building sparsity pattern")
    total = len(range(rank, n, size))
    with tqdm(total=total, desc=description, unit="columns",
              disable=not progress, leave=True) as bar:
        for offset, end in zip(boundaries[:-1], boundaries[1:]):
            first = offset + (rank - offset) % size
            if first >= end:
                continue
            tree = cKDTree(features[offset:])
            for start in range(first, end, batch_size * size):
                columns = np.arange(start, min(end, start + batch_size * size), size)
                neighbors = tree.query_ball_point(
                    features[columns], rho * np.asarray(lengths)[columns],
                    workers=workers, return_sorted=True)
                for i, near in zip(columns, neighbors):
                    rows = [offset + j for j in near if offset + j >= i]
                    sparsity[int(i)] = cap_column_neighbors(rows, i, max_neighbors)
                bar.update(len(columns))
    if comm is not None:
        complete = {}
        for shard in comm.allgather(sparsity):
            complete.update(shard)
        sparsity = complete
    return sparsity
