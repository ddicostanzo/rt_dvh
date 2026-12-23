"""rt_dvh: RTDOSE grid reader, RTSTRUCT contour reader, DVH computation, dose histogram and metrics.

Depends only on the standard library, numpy and pydicom. It never logs, writes files or opens a connection; its
error and warning text is fixed and carries no ROI name, UID or patient value. ``__all__`` is the public API and is
pinned by a test. Not a clinical tool.
"""
from rt_dvh.accumulator import DoseAccumulator
from rt_dvh.compute import DVHResult, DVHSkip, DVHWarning, SkipReason, WarningCode, compute_dvh
from rt_dvh.constants import DEFAULT_SAMPLE_MM, MAX_DOSE_CGY
from rt_dvh.contours import ContourSet, read_contours
from rt_dvh.dose_grid import DoseGrid, DoseGridResult, DosePolicy, read_dose_grid
from rt_dvh.eclipse import EclipseStructure, ExportError, accumulator_from_curve, parse_eclipse_export
from rt_dvh.metrics import Metric, MetricParseError, evaluate_metrics, parse_metric

__version__ = "0.12.0"

__all__ = [
    "DEFAULT_SAMPLE_MM",
    "MAX_DOSE_CGY",
    "ContourSet",
    "DVHResult",
    "DVHSkip",
    "DVHWarning",
    "DoseAccumulator",
    "DoseGrid",
    "DoseGridResult",
    "DosePolicy",
    "EclipseStructure",
    "ExportError",
    "Metric",
    "MetricParseError",
    "SkipReason",
    "WarningCode",
    "accumulator_from_curve",
    "compute_dvh",
    "evaluate_metrics",
    "parse_eclipse_export",
    "parse_metric",
    "read_contours",
    "read_dose_grid",
]
