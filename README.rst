Daf.py 0.3.0 - Data in Axes in Formats
======================================

`DataAxesFormats.jl <DafAxesFormats://github.com/tanaylab/DataAxesFormats.jl>`_ is a Julia package which provides a uniform
generic interface for accessing 1D and 2D data arranged along some set of axes. This is a much-needed generalization of
the `AnnData <https://github.com/scverse/anndata>`_ functionality. This package (``dafpy``) is a wrapper around the
Julia package that allows accessing ``Daf`` data from Python, using the
`JuliaCall <https://github.com/JuliaPy/PythonCall.jl>`_ package.

Installation
------------

Just ``pip install dafpy``, like installing any other Python package.

Usage
-----

The Python package provides the same API as the Julia package, with the following modifications:

- (Most) functions are exposed as member functions of the ``DafReader`` and ``DafWriter`` classes (e.g., write
  ``reader.get_scalar("version")`` in Python instead of ``get_scalar(reader, "version")`` in Julia).

- There is no ``!`` suffix for functions that modify the data (e.g., write ``writer.set_scalar("version", "1.0")`` in
  Python instead of ``set_scalar!(writer, "version", "1.0")`` in Julia.

- ``DataAxesFormats.jl`` supports importing and exporting ``AnnData`` objects. However, since it is a Julia package, these
  objects are **not** Python ``anndata`` objects; instead they use the implementation provides by the
  `Muon.jl <https://github.com/scverse/Muon.jl>`_ Julia package. That is, to import/export ``AnnData`` between ``Daf``
  and Python, your best bet is to go through ``h5ad`` files.

See the `Python v0.3.0 documentation <https://tanaylab.github.io/dafpy/v0.3.0/html/index.html>`_ and the
`Julia v0.3.0 documentation <https://tanaylab.github.io/DataAxesFormats.jl/v0.3.0/index.html>`_ for details.

Reporting slow first runs
-------------------------

Calls into Julia should be fast from the start, since the code they need is compiled when the package is installed. If
a call is slow the first time you make it in a session, it probably had to compile code we didn't anticipate. Please
tell us, so we cover your case too:

1. Set ``METACELLS_TRACE_COMPILE=1`` before importing ``dafpy`` (or any of our packages). In a notebook, put
   ``%env METACELLS_TRACE_COMPILE=1`` in the first cell, and restart the kernel.

2. Work as usual. Each call which had to compile shows a warning.

3. Call ``dafpy.compile_report()``. It prints a report, and saves it in ``metacells_compiles/report.txt``. Send us that
   file.

To make such calls errors instead of warnings, call ``dafpy.compile_handler(dafpy.AbnormalHandler.ErrorHandler)``.

Status
------

Version 0.3.0 is an alpha release. We hope it is feature complete and have started using it for internal projects.
However, everything is subject to change based on user feedback (so don't be shy). Comments, bug reports and PRs
are welcome!

License (MIT)
-------------

Copyright © 2025 Weizmann Institute of Science

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
