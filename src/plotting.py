from typing import List

import arviz as az
import numpy as np
import pandas as pd
import plotnine as p9
import xarray as xr
from matplotlib import pyplot as plt


PALETTE_MEDIUM = [
    "#999999",
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#F0E442",
    "#0072B2",
    "#D55E00",
    "#CC79A7",
]
PALETTE_PROTEIN = ["#999999", "#E69F00", "#56B4E9"]
YCOL_TO_HUMAN = {"fe": "Fold Expansion", "sp": "Specific Productivity"}


def plot_raw_data(
    measurements: pd.DataFrame,
    ycol: str,
    facet_col: str,
    title: str,
) -> p9.ggplot:
    """Plot some raw data"""
    theme = p9.theme(
        panel_grid_major=p9.element_blank(),
        panel_grid_minor=p9.element_blank(),
        axis_title_x=p9.element_blank(),
        axis_text_x=p9.element_blank(),
        axis_ticks_minor_x=p9.element_blank(),
        axis_ticks_major_x=p9.element_blank(),
    )
    medium_x_axis = measurements["medium"].str.cat(measurements["clone"])
    aes = p9.aes(color="medium", x=medium_x_axis, xend=medium_x_axis)
    return (
        p9.ggplot(measurements, aes)
        + p9.ggtitle(f"Raw Data: {YCOL_TO_HUMAN[ycol]} by {facet_col}")
        + theme
        + p9.geom_point(p9.aes(y=ycol), size=1)
        + p9.facet_wrap(facet_col)
        + p9.scale_color_manual(PALETTE_MEDIUM)
    )


def plot_ppc(
    measurements: pd.DataFrame,
    quantiles: pd.DataFrame,
    ycol: str,
    facet_col: str,
    title: str,
):
    """Draw a prior or posterior predictive check plot."""
    theme = p9.theme(
        panel_grid_major=p9.element_blank(),
        panel_grid_minor=p9.element_blank(),
        axis_title_x=p9.element_blank(),
        axis_text_x=p9.element_blank(),
        axis_ticks_minor_x=p9.element_blank(),
        axis_ticks_major_x=p9.element_blank(),
    )
    medium_x_axis = measurements["medium"].str.cat(measurements["clone"])
    aes = p9.aes(color="medium", x=medium_x_axis, xend=medium_x_axis)
    return (
        p9.ggplot(measurements.join(quantiles.add_prefix("q")), aes)
        + p9.ggtitle(
            f"Prediction intervals: {YCOL_TO_HUMAN[ycol]} by {facet_col}"
        )
        + theme
        + p9.geom_linerange(p9.aes(ymin="q0.975", ymax="q0.025"))
        + p9.geom_linerange(
            p9.aes(ymin="q0.75", ymax="q0.25"), size=1, show_legend=False
        )
        + p9.geom_point(p9.aes(y=ycol), size=1, color="black")
        + p9.facet_wrap(facet_col)
        + p9.scale_color_manual(PALETTE_MEDIUM)
    )


# def get_pct_diff(df, c1, c2):
# return df[c1].subtract(df[c2]).divide(df[c1]).multiply(-100)


def get_pct_diff(da: xr.DataArray, v1: str, v2: str, d: str) -> xr.DataArray:
    """Get the da difference between d values v1 and v2 in percent of v1."""
    da1 = da.sel({d: v1})
    da2 = da.sel({d: v2})
    return ((da1 - da2) / da1) * -100


def get_pct_diffs(posterior: xr.Dataset, ycol) -> pd.DataFrame:
    """Get a dataframe of percentage differences."""
    compare_dim = "method" if "method" in posterior["mu_s"].dims else "protein"
    control_col = "random" if "method" in posterior["mu_s"].dims else "ETN"
    compare_cols = ["targeted"] if compare_dim == "method" else ["EPO", "C1INH"]
    return pd.concat(
        [
            get_pct_diff(posterior["mu_s"], control_col, col, compare_dim)
            .to_series()
            .reset_index()
            .rename(columns={"mu_s": "pct_diff"})
            .assign(
                compare_col=col,
                control_col=control_col,
                y_human=f"{YCOL_TO_HUMAN[ycol]} ({col})",
            )
            for col in compare_cols
        ]
    )


def plot_pct_diffs(posterior_fe: xr.Dataset, posterior_sp: xr.Dataset):
    """Get a plot of percent differences of parameter mu_s vs a control."""
    pct_diffs = pd.concat(
        get_pct_diffs(posterior, ycol)
        for posterior, ycol in zip([posterior_fe, posterior_sp], ["fe", "sp"])
    )
    control_col = "radom" if "method" in posterior_fe["mu_s"].dims else "ETN"
    xmin = pct_diffs["pct_diff"].min()
    xmax = pct_diffs["pct_diff"].quantile(0.999)
    binwidth = 3
    probtexts = [
        f"Probability of reduction: {p}"
        for p in pct_diffs["pct_diff"]
        .le(0)
        .groupby(pct_diffs["y_human"])
        .mean()
    ]
    plot = (
        p9.ggplot(pct_diffs, p9.aes(x="pct_diff"))
        + p9.theme_minimal()
        + p9.theme(
            panel_grid_major=p9.element_blank(),
            panel_grid_minor=p9.element_blank(),
            plot_background=p9.element_rect(fill="#F5F5F5"),
        )
        + p9.geom_histogram(breaks=np.arange(xmin, 0, binwidth))
        + p9.geom_histogram(breaks=np.arange(xmin, xmax, binwidth), alpha=0.2)
        + p9.facet_wrap("y_human")
        + p9.labs(
            x=f"Mean measurement error vs {control_col} (percent)",
            y="Posterior draws",
        )
    )
    f = plot.draw()
    for ax, txt in zip(f.axes, probtexts):
        ax.text(
            0,
            0,
            txt,
            fontsize="x-small",
            transform=ax.transAxes,
            horizontalalignment="left",
        )
    f.tight_layout()
    return f


def plot_sigmas(analysis):
    results_fe, results_sp = analysis["results_fe"], analysis["results_sp"]
    theme = p9.theme_minimal() + p9.theme(
        panel_grid_major=p9.element_blank(),
        panel_grid_minor=p9.element_blank(),
        plot_background=p9.element_rect(fill="#F5F5F5"),
    )
    if "method" in results_fe["infd"].posterior.dims:
        control_col = "random"
        compare_cols = ["targeted"]
        figsize = [10, 15]
    else:
        control_col = "ETN"
        compare_cols = ["EPO", "C1INH"]
        figsize = [15, 15]
    media = results_fe["sigma"].columns.get_level_values("medium").unique()
    y_to_human = {"sp": "Specific productivity", "fe": "Fold expansion"}
    pct_diffs = pd.concat(
        [
            results["sigma"][medium]
            .pipe(get_pct_diff, control_col, compare_col)
            .reset_index()
            .assign(y=f"{y_to_human[ycol]} ({compare_col})", medium=medium)
            .rename(columns={0: "value"})
            for compare_col in compare_cols
            for results, ycol in [(results_fe, "fe"), (results_sp, "sp")]
            for medium in media
        ]
    )
    probs = pct_diffs.groupby(["medium", "y"])["value"].apply(
        lambda s: s.le(0).mean()
    )
    probtexts = [f"Probability of reduction: " + str(p) for p in probs]
    xlabel = f"Measurement error vs {control_col} (percent)"
    aes = p9.aes(x="value")
    plot = (
        p9.ggplot(pct_diffs, aes)
        + theme
        + p9.geom_histogram(breaks=np.arange(pct_diffs["value"].min(), 0, 1))
        + p9.geom_histogram(
            breaks=np.arange(pct_diffs["value"].min(), 100, 1), alpha=0.2
        )
        + p9.facet_grid(["medium", "y"])
        + p9.labs(x=xlabel, y="Posterior draws")
    )
    f = plot.draw()
    f.set_size_inches(*figsize, forward=True)
    for ax, txt in zip(f.axes, probtexts):
        ax.text(
            0,
            -0.1,
            txt,
            fontsize="x-small",
            transform=ax.transAxes,
            horizontalalignment="left",
        )
    return f


def plot_relative_yhats(posterior: xr.Dataset, ycol: str) -> plt.Figure:
    mean_by_protein = posterior["yhat"].mean(dim=["chain", "draw", "medium"])
    diff_from_mean = (
        ((posterior["yhat"] - mean_by_protein) / mean_by_protein * 100)
    )
    pct_diffs = (diff_from_mean - diff_from_mean.sel({"protein": "ETN"})).drop_sel({"protein": "ETN"}).to_series().reset_index()
    qs = pct_diffs["yhat"].quantile([0.025, 0.975]).values
    xmin = pct_diffs["yhat"].min()
    xmax = pct_diffs["yhat"].max()
    binwidth = 1
    plot = (
        p9.ggplot(pct_diffs, p9.aes(x="yhat"))
        + p9.theme_minimal()
        + p9.theme(
            panel_grid_major=p9.element_blank(),
            panel_grid_minor=p9.element_blank(),
            plot_background=p9.element_rect(fill="#F5F5F5"),
        )
        + p9.geom_histogram(breaks=np.arange(*qs, binwidth))
        + p9.geom_histogram(breaks=np.arange(xmin, xmax, binwidth), alpha=0.2)
        + p9.scale_color_manual(PALETTE_MEDIUM)
        + p9.labs(
            x=f"{YCOL_TO_HUMAN[ycol]} difference vs ETN (percent of protein mean)",
            y="Posterior draws",
        )
    )
    q1, q2 = map(lambda x: round(x, 2), qs)
    f = plot.draw()
    f.axes[0].text(
        0,
        -0.02,
        f"95% of posterior draws in range [{q1}, {q2}]",
        transform=f.axes[0].transAxes,  # use the axis coordinates
        fontsize="x-small",
        horizontalalignment="left",
    )
    return f
