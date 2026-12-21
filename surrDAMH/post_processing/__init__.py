#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-processing of one sampling run (output format v2, see ``docs/outputs.md``).

``Samples`` is the entry point: it loads the output of a run and provides statistics (moments, ESS,
R-hat, autocorrelation, best fits), matplotlib figures and the HTML report. The modules ``base``,
``statistics``, ``plots``, ``html_report`` and ``loading`` are layers of ``Samples`` and an
implementation detail; import names from this package.

    from surrDAMH.post_processing import Samples
    samples = Samples(no_parameters, output_dir)   # output_dir CONTAINS sampling_output/

``Samples(..., include_previous=None, selection=None)`` also reads a lineage of continued runs
(``read_lineage``) and applies a (stage, chain) selection mask (``post_processing.selection``).

``Samples.find_best_fits`` and ``Samples.calculate_gelman_rubin`` are methods of
``Samples`` (defined in ``statistics.py``), not module-level functions.
"""

# Report generation must work without a display; set before pyplot is imported anywhere
# in the package (this module runs first for every ``surrDAMH.post_processing`` import).
# The backend is left alone when the user already plots: pyplot imported before surrDAMH (their
# choice of backend) or a Jupyter/IPython kernel (figures shown inline in the notebook).
import sys

import matplotlib

if "matplotlib.pyplot" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

from surrDAMH.modules.manifest import RunFormatError  # noqa: E402
from surrDAMH.modules.run_data import (RunData, raw_data_columns,  # noqa: E402
                                       read_lineage, read_run, sampling_output_dir)
from surrDAMH.post_processing.base import SamplesBase  # noqa: E402
from surrDAMH.post_processing.loading import Samples, StageSamples  # noqa: E402
from surrDAMH.post_processing.plots import (SamplesPlots,  # noqa: E402
                                            add_normal_dist_grid)
from surrDAMH.post_processing.html_report import SamplesReports  # noqa: E402
from surrDAMH.post_processing.statistics import (Autocorrelation,  # noqa: E402
                                                 SamplesStatistics,
                                                 auto_window, autocorr_FM,
                                                 decompress,
                                                 rank_best_fit_candidates)

__all__ = [
    # facade
    "Samples", "StageSamples",
    # format-v2 reader, re-exported so user scripts need only this import
    "read_run", "read_lineage", "RunData", "RunFormatError", "raw_data_columns", "sampling_output_dir",
    # statistics
    "Autocorrelation", "rank_best_fit_candidates", "decompress",
    "autocorr_FM", "auto_window",
    # plots
    "add_normal_dist_grid",
    # layers of Samples's mixin chain (SamplesStatistics(SamplesBase) -> SamplesPlots ->
    # SamplesReports -> Samples); exported for subclassing
    "SamplesBase", "SamplesStatistics", "SamplesPlots", "SamplesReports",
]
