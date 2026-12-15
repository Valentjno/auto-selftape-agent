"""Temporal stabilization of alpha mattes.

Public home of the pinned Task 5 interface: :func:`stabilize_masks`
(causal streaming EMA) and :func:`mask_variation` (flicker metric). The
one-step recurrence lives in :mod:`auto_selftape_agent.temporal.smoothing`.
``optical_flow.py`` exists only if EMA fails the real-clip gate (see the
``stabilization`` module docstring and the Task 5 report).
"""

from auto_selftape_agent.temporal.stabilization import mask_variation, stabilize_masks

__all__ = ["mask_variation", "stabilize_masks"]
