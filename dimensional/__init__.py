"""Exact dimensional analysis."""

from .dimensions import Dimension
from .equations import EquationResult, check_equation
from .buckingham import buckingham_pi, dimensional_matrix
from .recognition import GroupMatch, recognize_group
from .scaling import scaling_law
from .scalecheck import ScaleResult, scale_check
from .nondimensional import NondimensionalResult, nondimensionalize
from .collapse import CollapseResult, data_collapse
from .automatic import AutoCollapseResult, auto_collapse
from ._ranking import CollapseScore, RunScore

__all__ = ["Dimension", "buckingham_pi", "dimensional_matrix", "GroupMatch", "recognize_group", "scaling_law",
           "ScaleResult", "scale_check", "EquationResult", "check_equation",
           "NondimensionalResult", "nondimensionalize", "CollapseResult", "data_collapse",
           "AutoCollapseResult", "CollapseScore", "RunScore", "auto_collapse"]

