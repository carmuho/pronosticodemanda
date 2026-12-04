import matplotlib.pyplot as plt
import pandas as pd
import pytest

from boreal.visualization import Visualization


def test_plot_closes_figure_when_renderer_fails(monkeypatch, tmp_path):
    def fail_to_render(**kwargs):
        raise RuntimeError("render failed")

    monkeypatch.setattr("boreal.visualization.sns.lineplot", fail_to_render)
    open_figures_before = set(plt.get_fignums())

    with pytest.raises(RuntimeError, match="render failed"):
        Visualization().plot(pd.DataFrame(), pd.DataFrame(), tmp_path)

    assert set(plt.get_fignums()) == open_figures_before
