"""
Reconstruct implicit axes. See the Julia
`documentation <https://tanaylab.github.io/DataAxesFormats.jl/v0.3.0/reconstruction.html>`__
for details.
"""

__all__ = ["connect_axes", "reconstruct_axis", "unify_empty_vector_values"]

from typing import AbstractSet
from typing import Collection
from typing import Mapping
from typing import Sequence
from typing import Type

import numpy as np

from .data import DafWriter
from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import _from_julia_array
from .julia_import import _given
from .julia_import import _to_julia_array
from .julia_import import _to_julia_scalar_or_collection
from .julia_import import _to_julia_strings_set
from .julia_import import _to_julia_type
from .julia_import import jl
from .storage_types import StorageScalar


def reconstruct_axis(
    dset: DafWriter,
    *,
    existing_axis: str,
    implicit_axis: str,
    rename_axis: str | None | DefaultValue = DEFAULT,
    implicit_properties: AbstractSet[str] | None | DefaultValue = DEFAULT,
    skipped_properties: AbstractSet[str] | None | DefaultValue = DEFAULT,
    properties_defaults: Mapping[str, StorageScalar | None] | None | DefaultValue = DEFAULT,
) -> Mapping[str, StorageScalar | None]:
    """
    Given an ``existing_axis`` in a ``Daf`` data set, which has a property ``implicit_axis``, create a new axis with the
    same name (or, if specified, call it ``rename_axis``). An empty string means there is no value; data spelling that
    some other way should be passed through ``unify_empty_vector_values`` first. See the Julia
    `documentation <https://tanaylab.github.io/DataAxesFormats.jl/v0.3.0/reconstruction.html#DataAxesFormats.Reconstruction.reconstruct_axis!>`__
    for details.
    """
    return jl.DataAxesFormats.reconstruct_axis_b(
        dset,
        existing_axis=existing_axis,
        implicit_axis=implicit_axis,
        **_given(
            rename_axis=rename_axis,
            implicit_properties=_to_julia_strings_set(implicit_properties),
            skipped_properties=_to_julia_strings_set(skipped_properties),
            properties_defaults=properties_defaults,
        ),
    )


def connect_axes(
    dset: DafWriter,
    *,
    base_axis: str,
    from_axis: str,
    from_property: str | None | DefaultValue = DEFAULT,
    to_axis: str,
    to_property: str | None | DefaultValue = DEFAULT,
    connect_property: str | None | DefaultValue = DEFAULT,
    overwrite: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Given a ``base_axis`` with two vector properties, one holding a reference to ``from_axis`` and one to ``to_axis``,
    create a property of ``from_axis`` that references ``to_axis``. This is only possible if every entry of
    ``from_axis`` is always associated with a single entry of ``to_axis``. See the Julia
    `documentation <https://tanaylab.github.io/DataAxesFormats.jl/v0.3.0/reconstruction.html#DataAxesFormats.Reconstruction.connect_axes!>`__
    for details.
    """
    jl.DataAxesFormats.connect_axes_b(
        dset,
        base_axis=base_axis,
        from_axis=from_axis,
        to_axis=to_axis,
        **_given(
            from_property=from_property,
            to_property=to_property,
            connect_property=connect_property,
            overwrite=overwrite,
        ),
    )


def unify_empty_vector_values(
    values: Sequence[StorageScalar] | np.ndarray,
    *,
    empty_values: StorageScalar | Collection[StorageScalar],
    dtype: Type | None | DefaultValue = DEFAULT,
    empty_value: StorageScalar | None | DefaultValue = DEFAULT,
) -> np.ndarray:
    """
    Return the ``values`` with every one of the ``empty_values`` replaced by a single ``empty_value``, so that "there is
    no value here" is spelled one way, converted to a ``dtype`` on the way if one is given. To clean a stored property,
    pass it the property's values, and set the property to the result (with ``overwrite=True``). See the Julia
    `documentation <https://tanaylab.github.io/DataAxesFormats.jl/v0.3.0/reconstruction.html#DataAxesFormats.Reconstruction.unify_empty_vector_values>`__
    for details.
    """
    return _from_julia_array(
        jl.DataAxesFormats.unify_empty_vector_values(
            _to_julia_array(values),
            empty_values=_to_julia_scalar_or_collection(empty_values),
            **_given(dtype=_to_julia_type(dtype), empty_value=empty_value),
        )
    )
