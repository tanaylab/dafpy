"""
The data of the compile cases (for internal use; see ``compile_cases``). Its sizes don't matter, but its types do: each
property is stored with the element type, dense or sparse layout, and sparse index type of a real metacells repository,
since Julia compiles separately for each of these. Each storage variant is a function, by its name in ``STORAGES``. It
is not part of the API, so the package does not import it.
"""

import os
from typing import Callable
from typing import Dict

import numpy as np
import scipy.sparse as sp  # type: ignore

from .data import DafReader
from .data import DafWriter
from .formats import complete_daf
from .formats import files_daf
from .formats import memory_daf
from .formats import set_base_daf_links

__all__ = ["STORAGES"]

# The entries of each axis.
GENES = ["A", "B", "C", "D", "E", "F"]
CELLS = ["C1", "C2", "C3", "C4"]


def _eltype(values: np.ndarray) -> type:
    # The element type of the ``values``, as ``dafpy`` names it (it takes Python's ``bool``, rather than ``numpy``'s).
    return bool if values.dtype == np.bool_ else values.dtype.type


def _set_sparse_vector(daf: DafWriter, axis: str, name: str, values: np.ndarray, *, indtype: type) -> None:
    # Store the ``values`` as a sparse vector, with the ``indtype`` indices (as a real repository has them, rather than
    # what their small size would choose).
    positions = np.flatnonzero(values)
    with daf.empty_sparse_vector(axis, name, _eltype(values), len(positions), indtype) as (nzind, nzval):
        nzind[:] = positions + 1
        nzval[:] = values[positions]


def _set_sparse_matrix(
    daf: DafWriter, rows_axis: str, columns_axis: str, name: str, values: np.ndarray, *, indtype: type
) -> None:
    # Store the ``values`` as a sparse (column-major) matrix, with the ``indtype`` indices.
    csc = sp.csc_matrix(values)
    with daf.empty_sparse_matrix(rows_axis, columns_axis, name, _eltype(values), csc.nnz, indtype) as (
        colptr,
        rowval,
        nzval,
    ):
        colptr[:] = csc.indptr + 1
        rowval[:] = csc.indices + 1
        nzval[:] = csc.data


def _write_base(daf: DafWriter, *, counts_dtype: str = "uint32") -> None:
    # The genes and cells, with their properties. The UMIs counts of the cells are stored as ``counts_dtype``.
    daf.add_axis("gene", GENES)
    daf.add_axis("cell", CELLS)

    _set_sparse_vector(daf, "gene", "is_lateral", np.array([False, True, False, False, True, False]), indtype=np.uint16)
    daf.set_vector("gene", "is_marker", np.array([True, True, True, True, False, False]))
    daf.set_vector("gene", "marker_rank", np.array([1, 2, 3, 4, 2**32 - 1, 2**32 - 1], dtype="uint32"))

    daf.set_vector("cell", "type", np.array(["T1", "T1", "T2", "T2"]))
    daf.set_vector("cell", "n_UMIs", np.array([10, 20, 30, 40], dtype=counts_dtype))
    daf.set_vector("cell", "age", np.array([1, 2, 3, 4], dtype="float32"))

    fractions = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
            [0.0, 0.1, 0.0, 0.1],
            [0.2, 0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1, 0.1],
            [0.3, 0.0, 0.3, 0.0],
        ],
        dtype="float32",
        order="F",
    )
    daf.set_matrix("gene", "cell", "fraction", fractions)
    _set_sparse_matrix(daf, "gene", "cell", "is_high", fractions > 0.25, indtype=np.uint32)

    correlations = np.zeros((len(GENES), len(GENES)), dtype="float64")
    correlations[0, 1] = correlations[1, 0] = 0.8
    correlations[0, 2] = correlations[2, 0] = -0.5
    _set_sparse_matrix(daf, "gene", "gene", "correlation", correlations, indtype=np.uint32)


def memory(directory: str) -> Callable[[], DafReader]:  # pylint: disable=unused-argument
    """
    A memory repository, which may be written to.
    """
    daf = memory_daf(name="memory")
    _write_base(daf)
    return lambda: daf


def files(directory: str) -> Callable[[], DafReader]:
    """
    A files repository, opened to be written to.
    """
    path = os.path.join(directory, "files")
    daf = files_daf(path, "w", name="files")
    assert isinstance(daf, DafWriter)
    _write_base(daf)
    return lambda: files_daf(path, "r+", name="files")


def _files_chain(directory: str, *, counts_dtype: str = "uint32") -> Callable[[], DafReader]:
    # Write a chain of two files repositories in the ``directory`` (the data, then a repository above it, as metacells
    # repositories are chained), and return how to open it as a user opens a repository.
    base = files_daf(os.path.join(directory, "base"), "w", name="base")
    assert isinstance(base, DafWriter)
    _write_base(base, counts_dtype=counts_dtype)
    top = files_daf(os.path.join(directory, "top"), "w", name="top")
    assert isinstance(top, DafWriter)
    top.add_axis("gene", GENES)
    top.add_axis("cell", CELLS)
    set_base_daf_links(top, base)
    return lambda: complete_daf(os.path.join(directory, "top"))


def files_chain(directory: str) -> Callable[[], DafReader]:
    """
    A read-only chain of files repositories, as a user opens a metacells repository.
    """
    return _files_chain(directory)


def int8_counts(directory: str) -> Callable[[], DafReader]:
    """
    The chain of files repositories, with the UMIs counts of the cells as ``Int8``, which no real repository has (counts
    overflow it). Only the compile test's canary uses it, so it compiles code no workload covers.
    """
    return _files_chain(directory, counts_dtype="int8")


#: The storage variants, by name. Each writes its data in a directory of its own, and returns how to open it.
STORAGES: Dict[str, Callable[[str], Callable[[], DafReader]]] = {
    "memory": memory,
    "files": files,
    "files_chain": files_chain,
    "int8_counts": int8_counts,
}
