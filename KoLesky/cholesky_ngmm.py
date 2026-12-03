import sys
import numpy as np
import os
import scipy.sparse as sparse
import scipy.linalg
from tqdm import tqdm
from scipy.spatial import KDTree, cKDTree


_limit = os.environ.get("SPARSITY_UPPER_LIM", "none").strip().lower()
SPARSITY_UPPER_LIM = None if _limit == "none" else int(_limit)

if SPARSITY_UPPER_LIM is not None and SPARSITY_UPPER_LIM < 1:
    raise ValueError("SPARSITY_UPPER_LIM must be a positive integer or 'none'.")

# script_dir = os.path.dirname(__file__)
# # Append the directory to conditional-knn
# kolexky_dir = os.path.join(os.path.dirname(script_dir),'conditional-knn','KoLesky')
# print(f"Appending KoLesky directory to sys.path: {kolexky_dir}")
# if kolexky_dir not in sys.path:
#     sys.path.append(kolexky_dir)
from . import cknn, ordering
from .typehints import (
    CholeskyFactor,
    CholeskySelect,
    Empty,
    GlobalSelect,
    Grouping,
    Kernel,
    LengthScales,
    Matrix,
    Ordering,
    Points,
    Select,
    Sparse,
    Sparsity,
)
from .cholesky import __mult_cholesky, __cholesky_subsample
from .neighbor_search import cap_column_neighbors

def cholesky_joint(
    x_train: Points,
    x_test: Points,
    kernel: Kernel,
    rho: float,
    lambd: float | None = None,
    p: int = 1,
    useMPI: bool = False,
    verbose: bool = False,
    exclude_cols: list[int] | None = None,
) -> CholeskyFactor:
    """Computes Cholesky of the joint covariance."""
    if useMPI:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        rank = 0
    if rank == 0 and verbose:
        print(f"Cholesky joint ordering, useMPI={useMPI}")
    x, order, lengths = __joint_order(x_train, x_test, p=p,
                                      verbose=verbose, exclude_cols=exclude_cols)
    if rank == 0 and verbose:
        print(f"Cholesky joint grouping, useMPI={useMPI}")
    sparsity, groups = __cholesky_kl(x, lengths, rho, lambd,
                                      verbose=verbose)
    if rank == 0 and verbose:
        sparsity_size = max([len(v) for v in sparsity.values()])
        print(f"Maximum sparsity size: {sparsity_size}")
    if useMPI:
        comm.Barrier()
        if rank == 0 and verbose:
            print("Starting MPI Cholesky factorization")
    return __mult_cholesky(x, kernel, sparsity, groups, useMPI), order


def cholesky_joint_subsample(
    x_train: Points,
    x_test: Points,
    kernel: Kernel,
    s: float,
    rho: float,
    lambd: float | None = None,
    p: int = 1,
    select: Select = cknn.chol_select,
    useMPI: bool = False,
    verbose : bool = False,
    exclude_cols: list[int] | None = None,
) -> CholeskyFactor:
    """Cholesky of the joint covariance with subsampling."""
    # standard geometric algorithm
    if useMPI:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    else:
        rank = 0
    if rank == 0:
        print(f"Cholesky joint ordering, useMPI={useMPI}, exclude_cols={exclude_cols}")
    x, order, lengths = __joint_order(x_train, x_test, p=p, verbose=verbose, exclude_cols=exclude_cols)
    if rank == 0:
        print(f"Cholesky joint grouping, useMPI={useMPI}, exclude_cols={exclude_cols}")
    sparsity, groups = __cholesky_kl(x, lengths, rho, lambd, verbose=verbose)
    # create bigger sparsity pattern for candidates
    if rank == 0:
        print(f"Cholesky joint candidate sparsity, useMPI={useMPI}")
    candidate_sparsity = sparsity_pattern(x, lengths, s * rho, debug=verbose)
    if rank == 0:
        print(f"Cholesky joint subsampling, useMPI={useMPI}")
    if useMPI:
        comm.Barrier()
        if rank == 0:
            print("Starting MPI Cholesky subsampling")
    return (
        __cholesky_subsample(
            x, kernel, sparsity, candidate_sparsity, groups, select,
            useMPI=useMPI
        ),
        order,
    )


def __joint_order(
    x_train: Points, x_test: Points, p: int = 1,
    verbose: bool = False,
    exclude_cols: list[int] | None = None,
) -> tuple[Points, Ordering, LengthScales]:
    """Return the joint ordering and length scale."""
    # Don't include the eq_id for ordering
    if exclude_cols is not None:
        x_train_sub = np.delete(x_train, exclude_cols, axis=1)
        x_test_sub = np.delete(x_test, exclude_cols, axis=1)
    else:
        x_train_sub = x_train
        x_test_sub = x_test
    train_order, train_lengths = ordering.p_reverse_maximin(x_train_sub, p=p, verbose=verbose)
    # initialize test point ordering with training points
    test_order, test_lengths = ordering.p_reverse_maximin(x_test_sub, x_train_sub, p=p, verbose=verbose)
    # put testing points before training points (after in transpose)
    x = np.vstack((x_test[test_order], x_train[train_order]))
    order = np.append(test_order, x_test.shape[0] + train_order)
    lengths = np.append(test_lengths, train_lengths)
    return x, order, lengths

def __cholesky_kl(
    x: Points,
    lengths: LengthScales,
    rho: float,
    lambd: float | None,
    verbose: bool = False
) -> tuple[Sparsity, Grouping]:
    """Computes Cholesky given pre-ordered points and length scales."""
    sparsity = sparsity_pattern(x, lengths, rho, debug=verbose)
    groups, sparsity = (
        ([[i] for i in range(len(x))], sparsity)
        if lambd is None
        else ordering.supernodes(sparsity, lengths, lambd)
    )
    return sparsity, groups

def sparsity_pattern(x: Points, lengths: LengthScales, rho: float,
                     debug: bool = False) -> Sparsity:
    """Compute the sparsity pattern with an optional per-column factor cap.

    Truncation retains the diagonal and uses a column-local seed so MPI ranks
    build identical patterns regardless of their global random-number states.
    The environment cap applies before supernode aggregation, not to Q = L L.T.
    """
    # O(n log^2 n + n s)
    x_sub = x[:, 1:]  # exclude eq_id for distance calculation
    tree, offset, length_scale = cKDTree(x_sub), 0, lengths[0]
    sparsity = {}
    if debug:
        iteration = tqdm(range(len(x)))
    else:
        iteration = range(len(x))
    for i in iteration:
        # length scale doubled, re-build tree to remove old points
        if lengths[i] > 2 * length_scale:
            tree, offset, length_scale = cKDTree(x_sub[i:]), i, lengths[i]
        sparsity[i] = [
            offset + j
            for j in tree.query_ball_point(x_sub[i], rho * lengths[i])
            if offset + j >= i
        ]
        sparsity[i] = cap_column_neighbors(sparsity[i], i, SPARSITY_UPPER_LIM)

    return sparsity
