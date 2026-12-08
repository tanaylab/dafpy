"""
Test ``Daf`` storage formats.
"""

# pylint: disable=wildcard-import,unused-wildcard-import,missing-function-docstring
# flake8: noqa: F403,F405

from tempfile import TemporaryDirectory
from textwrap import dedent
from typing import Any
from typing import Callable
from typing import Sequence
from typing import Tuple

import numpy as np
import pytest
import scipy.sparse as sp  # type: ignore

import dafpy as dp

from .utilities import assert_raises


def make_files() -> Tuple[dp.DafWriter, str]:
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with
    files = dp.files_daf(tmpdir.name, "w", name="test!")
    setattr(files, "__gc_anchor__", tmpdir)
    assert isinstance(files, dp.DafWriter)
    return (
        files,
        dedent(f"""
            path: {tmpdir.name}
            mode: w
            """)[1:],
    )


def make_h5df() -> Tuple[dp.DafWriter, str]:
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with
    h5df = dp.h5df(tmpdir.name + "/test.h5df", "w", name="test!")
    assert isinstance(h5df, dp.DafWriter)
    setattr(h5df, "__gc_anchor__", tmpdir)
    return (
        h5df,
        dedent(f"""
            root: HDF5.File: (read-write) {tmpdir.name}/test.h5df
            mode: w
            """)[1:],
    )


def make_zarr() -> Tuple[dp.DafWriter, str]:
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with
    zarr_path = tmpdir.name + "/test.daf.zarr"
    zarr = dp.zarr_daf(zarr_path, "w", name="test!")
    assert isinstance(zarr, dp.DafWriter)
    setattr(zarr, "__gc_anchor__", tmpdir)
    return (
        zarr,
        dedent(f"""
            path: {zarr_path}
            mode: w
            """)[1:],
    )


FORMATS = [
    ("MemoryDaf", lambda: (dp.memory_daf(name="test!"), "")),
    ("FilesDaf", make_files),
    ("H5df", make_h5df),
    ("ZarrDaf", make_zarr),
]


@pytest.mark.parametrize("format_data", FORMATS)
@pytest.mark.parametrize("scalar_data", [("1.0.1", "String"), (np.int8(1), "Int8"), (0.5, "Float64")])
def test_scalars(
    format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]], scalar_data: Tuple[dp.StorageScalar, str]
) -> None:
    format_name, create_empty = format_data
    scalar_value, julia_type = scalar_data

    daf, extra = create_empty()
    assert daf.name == "test!"

    assert len(daf.scalars_set()) == 0
    assert not daf.has_scalar("foo")
    assert daf.get_scalar("foo", default=None) is None
    assert daf.get_scalar("foo", default=scalar_value) == scalar_value
    daf.set_scalar("foo", scalar_value)
    assert daf.has_scalar("foo")
    assert daf.get_scalar("foo") == scalar_value
    assert set(daf.scalars_set()) == set(["foo"])

    if julia_type == "String":
        scalar_value = '"' + str(scalar_value) + '"'
    else:
        scalar_value = f"{scalar_value}"

    assert (
        daf.description()
        == dedent(f"""
            name: test!
            type: {format_name}
            """)[1:]
        + extra
        + dedent(f"""
            scalars:
              foo: {scalar_value}
            """)[1:]
    )

    daf.delete_scalar("foo")
    assert len(daf.scalars_set()) == 0
    assert not daf.has_scalar("foo")


@pytest.mark.parametrize("format_data", FORMATS)
@pytest.mark.parametrize("axis_data", [("cell", ["A", "B"]), ("gene", np.array(["X", "Y", "Z"]))])
def test_axes(
    format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]], axis_data: Tuple[str, Sequence[str]]
) -> None:
    format_name, create_empty = format_data
    axis_name, axis_entries = axis_data

    daf, extra = create_empty()

    assert len(daf.axes_set()) == 0
    assert not daf.has_axis(axis_name)

    daf.add_axis(axis_name, axis_entries)

    assert daf.has_axis(axis_name)
    assert daf.axis_length(axis_name) == len(axis_entries)
    assert list(daf.axis_np_vector(axis_name)) == list(axis_entries)
    assert list(daf.axis_np_entries(axis_name)) == list(axis_entries)
    assert list(daf.axis_np_entries(axis_name, range(1))) == [axis_entries[0]]
    assert list(daf.axis_np_entries(axis_name, range(-1, 1), allow_empty=True)) == ["", axis_entries[0]]
    assert list(sorted([(str(name), index) for (name, index) in daf.axis_dict(axis_name).items()])) == sorted(
        [(name, index) for (index, name) in enumerate(axis_entries)]
    )
    assert np.all(daf.axis_np_indices(axis_name, axis_entries) == np.arange(len(axis_entries)))
    assert list(daf.axis_np_indices(axis_name, [axis_entries[0]])) == [0]
    assert list(daf.axis_np_indices(axis_name, ["", axis_entries[0]], allow_empty=True)) == [-1, 0]
    assert np.all(daf.axis_pd_indices(axis_name, axis_entries).values == np.arange(len(axis_entries)))
    assert list(daf.axis_pd_indices(axis_name, axis_entries).index) == list(axis_entries)
    assert set(daf.axes_set()) == set([axis_name])
    assert (
        daf.description()
        == dedent(f"""
            name: test!
            type: {format_name}
            """)[1:]
        + extra
        + dedent(f"""
            axes:
              {axis_name}: {len(axis_entries)} entries
            """)[1:]
    )

    daf.delete_axis(axis_name)

    assert len(daf.axes_set()) == 0
    assert not daf.has_axis(axis_name)


@pytest.mark.parametrize("format_data", FORMATS)
def test_vectors_defaults(format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]]) -> None:
    _format_name, create_empty = format_data

    daf, _extra = create_empty()
    daf.add_axis("cell", ["A", "B"])

    with assert_raises(dedent("""
            missing vector: foo
            for the axis: cell
            in the daf data: test!
            """[1:])):
        daf.get_np_vector("cell", "foo")

    assert daf.get_np_vector("cell", "foo", default=None) is None
    assert daf.get_pd_vector("cell", "foo", default=None) is None
    assert list(daf.get_np_vector("cell", "foo", default=1)) == [1, 1]
    assert list(daf.get_np_vector("cell", "foo", default=[1, 2])) == [1, 2]
    assert list(daf.get_np_vector("cell", "foo", default=np.array([1, 2]))) == [1, 2]


@pytest.mark.parametrize("format_data", FORMATS)
@pytest.mark.parametrize(
    "vector_data",
    [(["X", "Y"], "String"), ([1, 2], "Int64"), ([1.0, 2.0], "Float64"), (np.array([[1, 2]], dtype="i1"), "Int8")],
)
def test_dense_vectors(  # pylint: disable=too-many-locals,too-many-statements
    format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]], vector_data: Tuple[Any, str]
) -> None:
    format_name, create_empty = format_data
    vector_entries, julia_type = vector_data

    daf, extra = create_empty()
    daf.add_axis("cell", ["A", "B"])
    assert len(daf.vectors_set("cell")) == 0
    assert not daf.has_vector("cell", "foo")

    vector_entries = np.array(vector_entries)
    daf.set_vector("cell", "foo", vector_entries)

    assert daf.has_vector("cell", "foo")
    assert set(daf.vectors_set("cell")) == set(["foo"])
    stored_vector = daf.get_np_vector("cell", "foo")
    stored_series = daf.get_pd_vector("cell", "foo")
    repeated_vector = daf.get_np_vector("cell", "foo")
    assert id(repeated_vector) == id(stored_vector)

    assert list(stored_vector) == list(vector_entries.reshape(-1))
    assert list(stored_series.values) == list(vector_entries.reshape(-1))
    assert list(stored_series.index) == ["A", "B"]
    if isinstance(stored_vector[0], str):
        julia_type = "Str"
    elif format_name == "MemoryDaf":
        if not vector_entries.flags.writeable:  # Due to get_np_vector above.
            vector_entries.flags.writeable = True
        vector_entries.reshape(-1)[0] = vector_entries.reshape(-1)[1]
        assert list(stored_vector) == list(vector_entries.reshape(-1))
        assert list(stored_series.values) == list(vector_entries.reshape(-1))
    description = daf.description()
    assert description.startswith(
        dedent(f"""
            name: test!
            type: {format_name}
            """)[1:]
        + extra
        + dedent(f"""
            axes:
              cell: 2 entries
            vectors:
              cell:
                foo: 2 x {julia_type}
            """)[1:-1]
    )

    daf.delete_vector("cell", "foo")

    assert len(daf.vectors_set("cell")) == 0
    assert not daf.has_vector("cell", "foo")

    daf.set_vector("cell", "foo", list(vector_entries.reshape(-1)))
    new_vector = daf.get_np_vector("cell", "foo")
    assert id(new_vector) != id(stored_vector)

    if isinstance(stored_vector[0], str):
        return

    with daf.empty_dense_vector("cell", "foo", np.float32, overwrite=True) as empty_vector:
        empty_vector[:] = [-1.5, 2.5]
    assert np.all(daf.get_np_vector("cell", "foo") == np.array([-1.5, 2.5]))

    with daf.empty_sparse_vector("cell", "foo", np.float32, 1, np.int8, overwrite=True) as (
        nzind,
        nzval,
    ):
        nzind[0] = 2
        nzval[0] = 2.5
    assert np.all(daf.get_pd_vector("cell", "foo").values == np.array([0.0, 2.5]))

    sparse_vector = sp.csc_matrix(np.array([[2.5, 0.0]]))
    daf.set_vector("cell", "foo", sparse_vector, overwrite=True)
    assert np.all(daf.get_np_vector("cell", "foo") == np.array([2.5, 0.0]))

    sparse_vector = sp.csr_matrix(np.array([[0.0, 2.5]]))
    daf.set_vector("cell", "foo", sparse_vector, overwrite=True)
    assert np.all(daf.get_np_vector("cell", "foo") == np.array([0.0, 2.5]))


@pytest.mark.parametrize("format_data", FORMATS)
def test_matrices_defaults(format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]]) -> None:
    _format_name, create_empty = format_data

    daf, _extra = create_empty()
    daf.add_axis("cell", ["A", "B"])
    daf.add_axis("gene", ["X", "Y", "Z"])

    with assert_raises(dedent("""
            missing matrix: UMIs
            for the rows axis: cell
            and the columns axis: gene
            in the daf data: test!
            """[1:])):
        daf.get_np_matrix("cell", "gene", "UMIs", relayout=False)

    assert daf.get_np_matrix("cell", "gene", "UMIs", default=None) is None
    assert daf.get_pd_matrix("cell", "gene", "UMIs", default=None) is None
    assert np.all(daf.get_np_matrix("cell", "gene", "UMIs", default=1) == np.array([[1, 1, 1], [1, 1, 1]]))
    default_matrix = np.array([[1, 2], [3, 4], [5, 6]]).transpose()
    assert id(daf.get_np_matrix("cell", "gene", "UMIs", default=default_matrix)) == id(default_matrix)

    fill_matrix = np.array([[0.0, 2.5], [3.5, 0.0], [0.0, 6.5]]).transpose()
    with daf.empty_dense_matrix("cell", "gene", "UMIs", np.float32) as empty_matrix:
        empty_matrix[:, :] = fill_matrix
    assert np.all(daf.get_np_matrix("cell", "gene", "UMIs") == fill_matrix)

    sparse_matrix = sp.csc_matrix(fill_matrix)
    with daf.empty_sparse_matrix("cell", "gene", "UMIs", np.float32, sparse_matrix.nnz, np.int8, overwrite=True) as (
        colptr,
        rowval,
        nzval,
    ):
        colptr[:] = sparse_matrix.indptr[:]
        colptr += 1
        rowval[:] = sparse_matrix.indices[:]
        rowval += 1
        nzval[:] = sparse_matrix.data[:]
    assert isinstance(daf.get_np_matrix("cell", "gene", "UMIs"), sp.csc_matrix)
    assert np.all(daf.get_pd_matrix("cell", "gene", "UMIs").values == fill_matrix)

    fill_matrix = np.array([[0.0, 1.5], [2.5, 0.0], [0.0, 3.5]]).transpose()
    daf.set_matrix("cell", "gene", "UMIs", sp.csc_matrix(fill_matrix), overwrite=True)
    assert isinstance(daf.get_np_matrix("cell", "gene", "UMIs"), sp.csc_matrix)
    assert np.all(daf.get_pd_matrix("cell", "gene", "UMIs").values == fill_matrix)

    with assert_raises("type not in column-major layout: 2 x 3 x Float64 in Rows (Transpose, Sparse 3 (50%) [Int32])"):
        daf.set_matrix("cell", "gene", "UMIs", sp.csr_matrix(fill_matrix), overwrite=True)


@pytest.mark.parametrize("format_data", FORMATS)
def test_dense_matrices(format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]]) -> None:
    format_name, create_empty = format_data

    daf, extra = create_empty()
    daf.add_axis("cell", ["A", "B"])
    daf.add_axis("gene", ["X", "Y", "Z"])

    assert len(daf.matrices_set("cell", "gene", relayout=False)) == 0
    assert not daf.has_matrix("cell", "gene", "UMIs", relayout=False)

    row_major_umis = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int8)
    column_major_umis = row_major_umis.transpose()

    daf.set_matrix("cell", "gene", "UMIs", column_major_umis, relayout=False)

    assert daf.has_matrix("cell", "gene", "UMIs", relayout=False)
    assert set(daf.matrices_set("cell", "gene", relayout=False)) == set(["UMIs"])
    stored_matrix = daf.get_np_matrix("cell", "gene", "UMIs", relayout=False)
    stored_frame = daf.get_pd_matrix("cell", "gene", "UMIs", relayout=False)
    assert list(stored_frame.index) == ["A", "B"]
    assert list(stored_frame.columns) == ["X", "Y", "Z"]
    repeated_matrix = daf.get_np_matrix("cell", "gene", "UMIs", relayout=False)
    assert id(repeated_matrix) == id(stored_matrix)

    assert np.all(stored_matrix == column_major_umis)
    if format_name == "MemoryDaf":
        if not column_major_umis.flags.writeable:  # Due to get_np_matrix above.
            column_major_umis.flags.writeable = True
        column_major_umis[1, 2] += 1
        assert np.all(stored_matrix == column_major_umis)

    description = daf.description()
    assert description.startswith(
        dedent(f"""
            name: test!
            type: {format_name}
            """)[1:]
        + extra
        + dedent("""
            axes:
              cell: 2 entries
              gene: 3 entries
            matrices:
              cell,gene:
                UMIs: 2 x 3 x Int8 (Dense)
            """)[1:-1]
    )

    assert not daf.has_matrix("gene", "cell", "UMIs", relayout=False)
    daf.relayout_matrix("cell", "gene", "UMIs")
    assert daf.has_matrix("gene", "cell", "UMIs", relayout=False)
    assert np.all(
        daf.get_np_matrix("cell", "gene", "UMIs", relayout=False)
        == daf.get_np_matrix("gene", "cell", "UMIs", relayout=False).transpose()
    )

    description = daf.description()
    assert description.startswith(
        dedent(f"""
            name: test!
            type: {format_name}
            """)[1:]
        + extra
        + dedent("""
            axes:
              cell: 2 entries
              gene: 3 entries
            matrices:
              cell,gene:
                UMIs: 2 x 3 x Int8 (Dense)
            """)[1:-1]
    )

    daf.delete_matrix("cell", "gene", "UMIs")

    assert len(daf.matrices_set("cell", "gene")) == 0
    assert not daf.has_matrix("cell", "gene", "UMIs", relayout=False)


def test_files_zarr_round_trip() -> None:
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with
    files_src = f"{tmpdir.name}/src"
    zarr_mid = f"{tmpdir.name}/mid.daf.zarr"
    files_dst = f"{tmpdir.name}/dst"

    row_major_umis = np.array(
        [[1, 5, 9], [2, 6, 10], [3, 7, 11], [4, 8, 12]],
        dtype=np.int32,
    )
    expected_umis = row_major_umis.transpose()

    source = dp.files_daf(files_src, "w", name="src!")
    assert isinstance(source, dp.DafWriter)
    source.set_scalar("version", "v1")
    source.add_axis("cell", ["A", "B", "C"])
    source.add_axis("gene", ["X", "Y", "Z", "W"])
    source.set_vector("cell", "age", np.array([10, 20, 30], dtype=np.int32))
    source.set_matrix("cell", "gene", "UMIs", expected_umis)

    dp.files_to_zarr(files_path=files_src, zarr_path=zarr_mid)

    zarr = dp.zarr_daf(zarr_mid, "r", name="zarr!")
    assert isinstance(zarr, dp.DafReadOnly)
    assert zarr.get_scalar("version") == "v1"
    assert list(zarr.axis_np_vector("cell")) == ["A", "B", "C"]
    assert np.array_equal(zarr.get_np_vector("cell", "age"), np.array([10, 20, 30]))
    assert np.array_equal(zarr.get_np_matrix("cell", "gene", "UMIs"), expected_umis)

    dp.zarr_to_files(zarr_path=zarr_mid, files_path=files_dst)

    roundtripped = dp.files_daf(files_dst, "r", name="dst!")
    assert isinstance(roundtripped, dp.DafReadOnly)
    assert roundtripped.get_scalar("version") == "v1"
    assert list(roundtripped.axis_np_vector("cell")) == ["A", "B", "C"]
    assert np.array_equal(roundtripped.get_np_vector("cell", "age"), np.array([10, 20, 30]))
    assert np.array_equal(roundtripped.get_np_matrix("cell", "gene", "UMIs"), expected_umis)


def test_open_daf_dispatch() -> None:
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with

    files_writer = dp.open_daf(f"{tmpdir.name}/plain", "w", name="files!")
    assert isinstance(files_writer, dp.DafWriter)
    files_writer.set_scalar("version", 1.0)
    files_reader = dp.open_daf(f"{tmpdir.name}/plain", "r")
    assert isinstance(files_reader, dp.DafReadOnly)
    assert files_reader.get_scalar("version") == 1.0

    h5df_writer = dp.open_daf(f"{tmpdir.name}/test.h5df", "w", name="h5df!")
    assert isinstance(h5df_writer, dp.DafWriter)
    h5df_writer.set_scalar("version", 2.0)
    h5df_reader = dp.open_daf(f"{tmpdir.name}/test.h5df", "r")
    assert isinstance(h5df_reader, dp.DafReadOnly)
    assert h5df_reader.get_scalar("version") == 2.0

    zarr_writer = dp.open_daf(f"{tmpdir.name}/test.daf.zarr", "w", name="zarr!")
    assert isinstance(zarr_writer, dp.DafWriter)
    zarr_writer.set_scalar("version", 3.0)
    zarr_reader = dp.open_daf(f"{tmpdir.name}/test.daf.zarr", "r")
    assert isinstance(zarr_reader, dp.DafReadOnly)
    assert zarr_reader.get_scalar("version") == 3.0

    zip_writer = dp.open_daf(f"{tmpdir.name}/test.daf.zip", "w", name="zip!")
    assert isinstance(zip_writer, dp.DafWriter)
    zip_writer.set_scalar("version", 4.0)
    zip_reader = dp.open_daf(f"{tmpdir.name}/test.daf.zip", "r")
    assert isinstance(zip_reader, dp.DafReadOnly)
    assert zip_reader.get_scalar("version") == 4.0


def test_zip_packed() -> None:
    # ZipDaf is append-only, so it is tested here on its own rather than with the formats which allow deletion.
    tmpdir = TemporaryDirectory()  # pylint: disable=consider-using-with
    zip_path = f"{tmpdir.name}/test.daf.zip"

    writer = dp.zip_daf(zip_path, "w", name="test!", packed=True)
    assert isinstance(writer, dp.DafWriter)
    writer.add_axis("cell", ["A", "B", "C"])
    writer.add_axis("gene", ["X", "Y"])
    writer.set_vector("cell", "age", np.array([1, 2, 3]), packed=False)
    writer.set_matrix("cell", "gene", "UMIs", np.array([[0, 1, 2], [3, 4, 5]]).transpose(), relayout=False, packed=True)
    writer.set_vector("gene", "score", np.array([0.5, 1.5], dtype=np.float32), packed=True)
    writer.relayout_matrix("cell", "gene", "UMIs", packed=True)
    assert writer.description() == dedent(f"""
        name: test!
        type: ZipDaf
        path: {zip_path}
        mode: w
        axes:
          cell: 3 entries
          gene: 2 entries
        vectors:
          cell:
            age: 3 x Int64 (Dense)
          gene:
            score: 2 x Float32 (Dense)
        matrices:
          cell,gene:
            UMIs: 3 x 2 x Int64 (Dense)
          gene,cell:
            UMIs: 2 x 3 x Int64 (Dense)
        """)[1:]

    reader = dp.zip_daf(zip_path, "r")
    assert isinstance(reader, dp.DafReadOnly)
    assert np.array_equal(reader.get_np_vector("cell", "age"), np.array([1, 2, 3]))
    assert np.array_equal(reader.get_np_vector("gene", "score"), np.array([0.5, 1.5], dtype=np.float32))
    assert np.array_equal(reader.get_np_matrix("cell", "gene", "UMIs"), np.array([[0, 1, 2], [3, 4, 5]]).transpose())
    assert np.array_equal(reader.get_np_matrix("gene", "cell", "UMIs"), np.array([[0, 1, 2], [3, 4, 5]]))


def test_writer_keywords() -> None:
    memory = dp.memory_daf(name="test!")
    memory.add_axis("cell", ["A", "B", "C"])
    memory.add_axis("gene", ["X", "Y"])

    memory.set_vector("cell", "age", [1, 2, 3], eltype=np.float32)
    assert memory.get_np_vector("cell", "age").dtype == np.float32
    memory.set_vector("cell", "score", sp.csr_matrix(np.array([[0.0, 1.0, 0.0]])), eltype=np.float32)
    assert memory.get_np_vector("cell", "score").dtype == np.float32
    with memory.empty_dense_vector("gene", "score", np.float32, packed=True) as empty_vector:
        empty_vector[:] = [0.5, 1.5]  # pylint: disable=unsupported-assignment-operation
    assert np.array_equal(memory.get_np_vector("gene", "score"), np.array([0.5, 1.5], dtype=np.float32))

    memory.set_matrix("cell", "gene", "UMIs", np.array([[0, 1, 2], [3, 4, 5]]).transpose(), eltype=np.float32)
    assert memory.get_np_matrix("cell", "gene", "UMIs").dtype == np.float32
    assert memory.has_matrix("gene", "cell", "UMIs", relayout=False)

    memory.set_matrix("cell", "gene", "U_is_high", np.zeros((2, 3), dtype=bool).transpose(), relayout=False)
    memory.set_matrix("cell", "gene", "V_is_high", np.zeros((2, 3), dtype=bool).transpose(), relayout=False)
    memory.add_axis("batch", ["U", "V"])
    assert set(memory.matrices_set("cell", "gene", tensors=False)) == {"UMIs", "U_is_high", "V_is_high"}
    assert set(memory.matrices_set("cell", "gene")) == {"UMIs", "/batch/_is_high"}

    memory.delete_matrix("cell", "gene", "UMIs", relayout=False)
    assert not memory.has_matrix("cell", "gene", "UMIs", relayout=False)
    assert memory.has_matrix("gene", "cell", "UMIs", relayout=False)


@pytest.mark.parametrize("format_data", FORMATS)
def test_failed_empty_properties(format_data: Tuple[str, Callable[[], Tuple[dp.DafWriter, str]]]) -> None:
    _format_name, create_empty = format_data

    daf, _extra = create_empty()
    daf.add_axis("cell", ["A", "B"])
    daf.add_axis("gene", ["X", "Y", "Z"])

    with assert_raises("failed fill"):
        with daf.empty_dense_vector("cell", "foo", np.float32):
            raise ValueError("failed fill")
    assert not daf.has_vector("cell", "foo")

    with assert_raises("failed fill"):
        with daf.empty_sparse_vector("cell", "foo", np.float32, 1, np.int8):
            raise ValueError("failed fill")
    assert not daf.has_vector("cell", "foo")

    with assert_raises("failed fill"):
        with daf.empty_dense_matrix("cell", "gene", "UMIs", np.float32):
            raise ValueError("failed fill")
    assert not daf.has_matrix("cell", "gene", "UMIs", relayout=False)
    assert not daf.has_matrix("gene", "cell", "UMIs", relayout=False)

    with assert_raises("failed fill"):
        with daf.empty_sparse_matrix("cell", "gene", "UMIs", np.float32, 1, np.int8):
            raise ValueError("failed fill")
    assert not daf.has_matrix("cell", "gene", "UMIs", relayout=False)
    assert not daf.has_matrix("gene", "cell", "UMIs", relayout=False)

    daf.set_vector("cell", "foo", [1.5, 2.5])
    assert np.all(daf.get_np_vector("cell", "foo") == np.array([1.5, 2.5]))


def test_chains() -> None:
    first_writer = dp.memory_daf(name="first!")
    first_writer.set_scalar("version", 1.0)

    first = first_writer.read_only()
    assert id(first) != id(first_writer)
    assert id(first) == id(first.read_only())
    assert id(first) != id(first.read_only(name="renamed"))

    second = dp.memory_daf(name="second!")
    second.set_scalar("version", 2.0)

    read_chain = dp.chain_reader([first, second], name="chain!")
    assert read_chain.get_scalar("version") == 2.0

    write_chain = dp.chain_writer([first, second], name="chain!")
    write_chain.set_scalar("version", 3.0, overwrite=True)
    assert second.get_scalar("version") == 3.0


def test_complete_chain(tmp_path) -> None:
    # Unlike a plain chain, this records where the base is, so the chain can be reopened given only the new path.
    base = dp.files_daf(f"{tmp_path}/base", "w", name="base!")
    assert isinstance(base, dp.DafWriter)
    base.add_axis("cell", ["A", "B"])
    base.set_vector("cell", "age", [1, 2])

    new = dp.files_daf(f"{tmp_path}/new", "w", name="new!")
    assert isinstance(new, dp.DafWriter)
    chain = dp.complete_chain(base_daf=base, new_daf=new, name="chain!")
    chain.set_vector("cell", "score", [0.5, 1.5])

    assert list(chain.axis_np_vector("cell")) == ["A", "B"]
    assert list(chain.get_np_vector("cell", "age")) == [1, 2]

    reopened = dp.complete_daf(f"{tmp_path}/new", "r", name="reopened!")
    assert list(reopened.get_np_vector("cell", "age")) == [1, 2]
    assert list(reopened.get_np_vector("cell", "score")) == [0.5, 1.5]


def test_complete_chain_of_several(tmp_path) -> None:
    # Two repositories resting on the same base, and a third resting on both of them, which is how one variant of an
    # analysis rests on both the results shared by all variants and the parameters of this one.
    cells = dp.files_daf(f"{tmp_path}/cells", "w", name="cells!")
    assert isinstance(cells, dp.DafWriter)
    cells.add_axis("cell", ["A", "B"])
    cells.add_axis("gene", ["X", "Y"])
    cells.set_vector("cell", "age", [1, 2])

    results = dp.files_daf(f"{tmp_path}/results", "w", name="results!")
    assert isinstance(results, dp.DafWriter)
    dp.complete_chain(base_daf=cells, new_daf=results).set_vector("cell", "score", [0.5, 1.5])

    masks = dp.files_daf(f"{tmp_path}/masks", "w", name="masks!")
    assert isinstance(masks, dp.DafWriter)
    dp.complete_chain(base_daf=cells, new_daf=masks).set_vector("gene", "is_marker", [True, False])

    leaf = dp.files_daf(f"{tmp_path}/leaf", "w", name="leaf!")
    assert isinstance(leaf, dp.DafWriter)
    dp.complete_chain(base_daf=[results, masks], new_daf=leaf)

    reopened = dp.complete_daf(f"{tmp_path}/leaf", "r", name="reopened!")
    assert list(reopened.get_np_vector("cell", "age")) == [1, 2]
    assert list(reopened.get_np_vector("cell", "score")) == [0.5, 1.5]
    assert list(reopened.get_np_vector("gene", "is_marker")) == [True, False]


def test_complete_chain_of_a_view(tmp_path) -> None:
    # Only what the view exposes is chained on, and reopening applies the same view.
    cells = dp.files_daf(f"{tmp_path}/cells", "w", name="cells!")
    assert isinstance(cells, dp.DafWriter)
    cells.add_axis("cell", ["A", "B"])
    cells.add_axis("gene", ["X", "Y"])

    metacells = dp.files_daf(f"{tmp_path}/metacells", "w", name="metacells!")
    assert isinstance(metacells, dp.DafWriter)
    dp.complete_chain(base_daf=dp.BaseDaf(cells, axes={"cell": "="}), new_daf=metacells)

    reopened = dp.complete_daf(f"{tmp_path}/metacells", "r", name="reopened!")
    assert set(reopened.axes_set()) == {"cell"}
    assert not reopened.has_axis("gene")


def test_base_daf_links(tmp_path) -> None:
    # The bases are recorded in the stored repository, and can be replaced or removed.
    cells = dp.files_daf(f"{tmp_path}/cells", "w", name="cells!")
    assert isinstance(cells, dp.DafWriter)
    cells.add_axis("cell", ["A", "B"])
    cells.add_axis("gene", ["X", "Y"])

    metacells = dp.files_daf(f"{tmp_path}/metacells", "w", name="metacells!")
    assert isinstance(metacells, dp.DafWriter)
    assert dp.get_base_daf_links(metacells) is None

    dp.set_base_daf_links(
        metacells, dp.BaseDaf(cells, axes={"cell": "=", "gene": "="}, data={("cell", "gene", "*"): "="})
    )
    bases = dp.get_base_daf_links(metacells)
    assert bases is not None
    assert len(bases) == 1
    assert bases[0].path == "cells"
    assert bases[0].axes == {"cell": "=", "gene": "="}
    assert bases[0].data == {("cell", "gene", "*"): "="}

    dp.set_base_daf_links(metacells, cells)
    bases = dp.get_base_daf_links(metacells)
    assert bases is not None
    assert len(bases) == 1
    assert bases[0].path == "cells"
    assert bases[0].axes is None
    assert bases[0].data is None

    assert dp.get_base_daf_links(dp.complete_daf(f"{tmp_path}/metacells", "r")) is None

    dp.set_base_daf_links(metacells, None)
    assert dp.get_base_daf_links(metacells) is None
