"""Logging setup shared by the CLI and later pipeline tasks."""

import logging

_DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: str | int = "INFO", *, force: bool = False) -> None:
    """Configure root logging once.

    With ``force=False`` (default) an already-configured handler set is
    left untouched, so importing/calling this from several entrypoints in
    one process does not stack duplicate handlers.
    """
    logging.basicConfig(level=level, format=_DEFAULT_FORMAT, force=force)
