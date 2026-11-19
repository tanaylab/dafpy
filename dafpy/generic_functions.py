"""
Functions from `TanayLabUtilities <https://tanaylab.github.io/TanayLabUtilities.jl>`__ which it is useful to make
available. In principle we should put these in a separate ``TanayLabUtilities.py`` wrapper package, but that's too much of
a hassle. Also, the functions for finding what Julia has to compile in the calls of our packages, which use the same
``AbnormalHandler``.
"""

# The enum values are named exactly as they are in Julia, so they are not UPPER_CASE.
# pylint: disable=invalid-name


import os
from sys import stderr
from sys import stdout
from typing import TextIO

from .julia_import import DEFAULT
from .julia_import import DefaultValue
from .julia_import import JlEnum
from .julia_import import _given
from .julia_import import jl

__all__ = [
    "AbnormalHandler",
    "compile_handler",
    "compile_report",
    "inefficient_action_handler",
    "LogLevel",
    "setup_logger",
]


class AbnormalHandler(JlEnum):
    """
    The action to take when encountering an "abnormal" (but recoverable) operation. See the Julia
    `documentation <https://tanaylab.github.io/TanayLabUtilities.jl/v0.1.0/handlers.html#TanayLabUtilities.Handlers.AbnormalHandler>`__
    for details.
    """

    #: Ignore the abnormal operation.
    IgnoreHandler = "IgnoreHandler"
    #: Print a warning for the abnormal operation.
    WarnHandler = "WarnHandler"
    #: Raise an error for the abnormal operation.
    ErrorHandler = "ErrorHandler"


JL_ABNORMAL_HANDLER = {
    AbnormalHandler.IgnoreHandler: jl.TanayLabUtilities.IgnoreHandler,
    AbnormalHandler.WarnHandler: jl.TanayLabUtilities.WarnHandler,
    AbnormalHandler.ErrorHandler: jl.TanayLabUtilities.ErrorHandler,
}

PY_ABNORMAL_HANDLER = {
    jl.TanayLabUtilities.IgnoreHandler: AbnormalHandler.IgnoreHandler,
    jl.TanayLabUtilities.WarnHandler: AbnormalHandler.WarnHandler,
    jl.TanayLabUtilities.ErrorHandler: AbnormalHandler.ErrorHandler,
}


def inefficient_action_handler(handler: AbnormalHandler) -> AbnormalHandler:
    """
    Specify the ``AbnormalHandler`` to use when accessing a matrix in an inefficient way ("against the grain"). Returns
    the previous handler. See the Julia
    `documentation <https://tanaylab.github.io/TanayLabUtilities.jl/v0.1.0/matrix_layouts.html#TanayLabUtilities.MatrixLayouts.GLOBAL_INEFFICIENT_ACTION_HANDLER>`__
    for details.
    """
    return PY_ABNORMAL_HANDLER[jl.DafPy._inefficient_action_handler(JL_ABNORMAL_HANDLER[handler])]  # type: ignore


def compile_handler(handler: AbnormalHandler) -> AbnormalHandler:
    """
    Specify the ``AbnormalHandler`` to use when a call of one of our packages had to compile Julia code (because the
    precompiled workloads don't cover it yet), and return the previous handler. By default this is
    ``AbnormalHandler.WarnHandler``. This applies only while compile tracing is enabled, by setting the
    ``METACELLS_TRACE_COMPILE`` environment variable before importing any of our packages (see
    :py:func:`compile_report`); otherwise nothing is checked, and the handler has no effect. An error is raised after
    the call returns, so its result is lost.
    """
    from .compile_tracing import set_handler  # pylint: disable=import-outside-toplevel

    return AbnormalHandler(set_handler(handler.value))


def compile_report() -> None:
    """
    Print a report of what Julia had to compile in our packages' calls, because the precompiled workloads don't cover
    it yet, and save it as ``report.txt`` in the directory of the records. Please send it to us, so we add these cases
    to the workloads.

    This needs compile tracing, which is enabled by setting the ``METACELLS_TRACE_COMPILE`` environment variable before
    importing any of our packages, to a directory to write the records in, or to ``1`` for the directory
    ``metacells_compiles`` in the working directory. In a notebook, put ``%env METACELLS_TRACE_COMPILE=1`` in the first
    cell. While it is enabled, each call which compiled is reported by the :py:func:`compile_handler` (by default, as
    a warning).
    """
    from . import compile_tracing  # pylint: disable=import-outside-toplevel

    directory = compile_tracing.trace_directory()
    if directory is None or not compile_tracing.is_tracing():
        print(
            "Compile tracing is not enabled. To enable it, set METACELLS_TRACE_COMPILE=1 before importing any of our "
            "packages (in a notebook, put %env METACELLS_TRACE_COMPILE=1 in the first cell, and restart the kernel)."
        )
        return
    text = compile_tracing.report(directory)
    path = os.path.join(directory, "report.txt")
    with open(path, "w", encoding="utf8") as file:
        file.write(text + "\n")
    print(text)
    print(f"\nThis report is saved in: {path}")


class LogLevel(JlEnum):
    """
    The (Julia) log levels. A specific ``int`` level can be used instead of any of these.
    """

    #: Show debug messages and above.
    Debug = "Debug"
    #: Show informational messages and above.
    Info = "Info"
    #: Show warning messages and above.
    Warn = "Warn"
    #: Show only error messages.
    Error = "Error"


JL_LOG_LEVEL = {
    LogLevel.Debug: jl.Logging.Debug,
    LogLevel.Info: jl.Logging.Info,
    LogLevel.Warn: jl.Logging.Warn,
    LogLevel.Error: jl.Logging.Error,
}


def setup_logger(
    io: TextIO = stderr,
    *,
    level: LogLevel | int | DefaultValue = DEFAULT,
    show_time: bool | DefaultValue = DEFAULT,
    show_module: bool | DefaultValue = DEFAULT,
    show_location: bool | DefaultValue = DEFAULT,
) -> None:
    """
    Setup a global logger that will print into ``io`` (which currently must be either ``sys.stdout`` or ``sys.stderr``),
    printing messages with a timestamp prefix. See the Julia
    `documentation <https://tanaylab.github.io/TanayLabUtilities.jl/v0.1.0/logger.html#TanayLabUtilities.Logger.setup_logger>`__
    for details.
    """
    if id(io) == id(stdout):
        jl_io = jl.stdout
    elif id(io) == id(stderr):
        jl_io = jl.stderr
    else:
        raise ValueError("not implemented: logging into anything other than stdout and stderr")

    if isinstance(level, DefaultValue):
        jl_level = level
    elif isinstance(level, int):
        jl_level = jl.Logging.LogLevel(level)
    else:
        jl_level = JL_LOG_LEVEL[level]

    jl.TanayLabUtilities.Logger.setup_logger(
        jl_io,
        **_given(level=jl_level, show_time=show_time, show_module=show_module, show_location=show_location),
    )
