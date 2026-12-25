"""Interactive 3D animation and publication-grade paper plotting."""

from dualweld_opt.viz.paper_plots import generate_paper_figures
from dualweld_opt.viz.plotly_3d import export_interactive_3d_html

__all__ = [
    "export_interactive_3d_html",
    "generate_paper_figures",
]
