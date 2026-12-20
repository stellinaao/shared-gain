import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr, sem

from utils.viz_utils import center_title

""" DISTRO RELATIONSHIP (2) """


# plot two data distros against each other as a scatter
def plot_scatter(
    x,
    y,
    xerr=None,
    yerr=None,
    xlabel="",
    ylabel="",
    title="",
    mn=None,
    mx=None,
    xscale="linear",
    yscale="linear",
    color=None,
    color_log=False,
    vmin=None,
    vmax=None,
    cmap="viridis",
    label=None,
    add_colorbar=False,
    add_title=True,
    add_unity=False,
    add_lr=False,
    lr_color="#BA3737",
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(2, 2), tight_layout=True)

    r = pearsonr(x, y).statistic
    gr = np.mean(x < y)

    mn = (
        (
            1.05 * min([np.min(x), np.min(y)])
            if xerr is None
            else 1.05 * min([np.min(x - xerr), np.min(y - yerr)])
        )
        if mn is None
        else mn
    )
    mx = (
        (
            1.05 * max([np.max(x), np.max(y)])
            if xerr is None
            else 1.05 * max([np.max(x + xerr), np.max(y + yerr)])
        )
        if mx is None
        else mx
    )

    if color_log:
        vmin = vmin if vmin is not None else color[color > 0].min()
        vmax = vmax if vmax is not None else color.max()
        sc = ax.scatter(
            x,
            y,
            s=0.5,
            cmap=cmap,
            vmin=-0.2,
            vmax=0.2,
            c=color,
            alpha=0.8,
            label=label,
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
    else:
        sc = ax.scatter(
            x, y, s=0.5, cmap=cmap, c=color, alpha=0.5, vmin=-0.2, vmax=0.2, label=label
        )

    if add_colorbar:
        plt.colorbar(
            sc,
            ax=ax,
        )

    if xerr is not None or yerr is not None:
        ax.errorbar(
            x,
            y,
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor="#888888",
            elinewidth=0.5,
            alpha=0.5,
            zorder=1,
        )

    if add_unity:
        ax.plot([mn, mx], [mn, mx], linewidth=0.5, linestyle="--", color="#666666")

    if add_lr:
        lr = LinearRegression().fit(x.reshape(-1, 1), y)
        m = lr.coef_[0]
        b = lr.intercept_

        ax.plot(
            [mn, mx],
            [m * mn + b, m * mx + b],
            linewidth=0.5,
            color=lr_color,
            label=f"{m:.3f}x+{b:.3f}",
        )
        ax.legend(loc="upper right")

    ax.axhline(y=0, linewidth=0.5, color="#888888", zorder=-20)
    ax.axvline(x=0, linewidth=0.5, color="#888888", zorder=-20)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim([mn, mx])
    ax.set_ylim([mn, mx])
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    if add_title:
        if title == "":
            title = f"r={r:.3f}, gr={gr:.3f}"
        else:
            title = f"{title} (r={r:.3f}), gr={gr:.3f}"
        ax.set_title(title)

    return ax


# plot two data distros against each other as a 2d histogram
def plot_hist2d(
    x,
    y,
    mn=None,
    mx=None,
    xlabel="",
    ylabel="",
    title="",
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(2.25, 2), tight_layout=True)
    else:
        fig = ax.figure

    r = pearsonr(x, y).statistic

    mn = 1.05 * min([np.min(x), np.min(y)]) if mn is None else mn
    mx = 1.05 * max([np.max(x), np.max(y)]) if mx is None else mx

    _, _, _, im = ax.hist2d(
        x, y, range=[[mn, mx], [mn, mx]], bins=50, cmap="Blues", density=True
    )
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.05)

    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title == "":
        title = f"r={r:.3f}"
    else:
        title = f"{title} (r={r:.3f})"
    ax.set_title(title)

    return ax


def plot_contour(
    x,
    y,
    mn=None,
    mx=None,
    fill=True,
    levels=20,
    thresh=0,
    bw_adjust=1.0,
    cmap="Blues",
    cbar=False,
    xlabel="",
    ylabel="",
    title="",
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(2.25, 2), tight_layout=True)

    r = pearsonr(x, y).statistic

    mn = 1.05 * min([np.min(x), np.min(y)]) if mn is None else mn
    mx = 1.05 * max([np.max(x), np.max(y)]) if mx is None else mx

    sns.kdeplot(
        x=x,
        y=y,
        fill=fill,
        levels=levels,
        thresh=thresh,
        bw_adjust=bw_adjust,
        cmap=cmap,
        clip=((mn, mx), (mn, mx)),
        cbar=cbar,
        cbar_kws=dict(fraction=0.05, pad=0.05) if cbar else None,
        ax=ax,
    )

    ax.set_xlim([mn, mx])
    ax.set_ylim([mn, mx])
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title == "":
        title = f"r={r:.3f}"
    else:
        title = f"{title} (r={r:.3f})"
    ax.set_title(title)

    return ax


# plot multiple pairs of distros against each other
def plot_2d_row(
    fn,
    data: dict,  # panel_label -> (x, y) tuple
    color: dict = None,
    xlabel="",
    ylabel="",
    sharey=True,
    sharex=True,
    panel_width=2.5,
    panel_height=3,
    title="",  # overall row title
    fig=None,
    axes=None,
    **kwargs,
):
    if axes is None:
        fig, axes = plt.subplots(
            ncols=len(data),
            nrows=1,
            figsize=(panel_width * len(data), panel_height),
            sharey=sharey,
            sharex=sharex,
            tight_layout=True,
        )
    if len(data) == 1:
        axes = [axes]

    for i, (panel_label, (x, y)) in enumerate(data.items()):
        if color is None:
            fn(
                x=x,
                y=y,
                xlabel=xlabel,
                ylabel=ylabel if i == 0 else "",
                title=panel_label,
                ax=axes[i],
                **kwargs,
            )
        else:
            fn(
                x=x,
                y=y,
                color=color[panel_label],
                xlabel=xlabel,
                ylabel=ylabel if i == 0 else "",
                title=panel_label,
                ax=axes[i],
                **kwargs,
            )

    if title:
        center_title(fig, axes, title)

    return fig, axes


# plot groups of two distros against each other on the same scatter plot
def plot_scatter_groups(
    data: dict,  # group_label -> (x, y) tuple
    xlabel="",
    ylabel="",
    title="",
    colors: dict = {},
    add_unity=False,
    add_lr=False,
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(2, 2), tight_layout=True)

    x_all = np.concatenate([x for x, y in data.values()])
    y_all = np.concatenate([y for x, y in data.values()])

    r = pearsonr(x_all, y_all).statistic

    mn = 1.05 * min(x_all.min(), y_all.min())
    mx = 1.05 * max(x_all.max(), y_all.max())

    for group_label, (x, y) in data.items():
        ax.scatter(x, y, s=0.5, c=colors.get(group_label), alpha=0.5, label=group_label)

    if add_unity:
        ax.plot([mn, mx], [mn, mx], linewidth=0.5, linestyle="--", color="#666666")

    if add_lr:
        lr = LinearRegression().fit(x_all.reshape(-1, 1), y_all)
        m, b = lr.coef_[0], lr.intercept_
        ax.plot(
            [mn, mx],
            [m * mn + b, m * mx + b],
            linewidth=0.5,
            color="#BA3737",
            label=f"{m:.3f}x+{b:.3f}",
        )

    ax.axhline(y=0, linewidth=0.5, color="k")
    ax.axvline(x=0, linewidth=0.5, color="k")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    title = f"r={r:.3f}" if title == "" else f"{title} (r={r:.3f})"
    ax.set_title(title)

    ax.legend(fontsize=5, loc="upper left")

    return ax


""" TRAJECTORIES """


# plot a 2d trajectory with line color encoding time (LineCollection)
def plot_trajectory(
    x,
    y,
    x_ci=None,
    y_ci=None,
    mn=None,
    mx=None,
    xlabel="",
    ylabel="",
    title="",
    cmap="plasma",
    s=2,
    start_marker="*",
    end_marker="s",
    mid_marker=".",
    start_size_mult=10,
    end_size_mult=2,
    ci_color="#333333",
    ci_alpha=0.5,
    ci_linewidth=0.5,
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(2, 2), tight_layout=True)

    t = np.arange(len(x))
    vmin, vmax = t.min(), t.max()

    # error bars first, so everything else draws on top
    if (x_ci is not None) or (y_ci is not None):
        ax.errorbar(
            x,
            y,
            xerr=x_ci,
            yerr=y_ci,
            fmt="none",
            ecolor=ci_color,
            alpha=ci_alpha,
            elinewidth=ci_linewidth,
            capsize=0,
            zorder=1,
        )

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = LineCollection(segments, cmap=cmap, array=t[:-1], linewidth=1, zorder=2)
    lc.set_clim(vmin, vmax)
    ax.add_collection(lc)

    # middle points
    if len(x) > 2:
        ax.scatter(
            x[1:-1],
            y[1:-1],
            c=t[1:-1],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            s=s,
            marker=mid_marker,
            zorder=3,
        )

    # start and end, drawn on top with distinct markers
    ax.scatter(
        x[0],
        y[0],
        c="#ffffff",
        s=s * start_size_mult,
        marker=start_marker,
        zorder=4,
        edgecolors="k",
        linewidths=0.5,
    )
    ax.scatter(
        x[-1],
        y[-1],
        c="#ffffff",
        s=s * end_size_mult,
        marker=end_marker,
        zorder=4,
        edgecolors="k",
        linewidths=0.5,
    )

    # axes
    ax.axvline(x=0, color="k", linewidth=0.5, zorder=-2)
    ax.axhline(y=0, color="k", linewidth=0.5, zorder=-2)

    # lim
    if (mn is not None) and (mx is not None):
        ax.set_xlim([mn, mx])
        ax.set_ylim([mn, mx])

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return ax


""" MULTIPLE DISTROS """


# plot multiple distros as kdes
def plot_kdes(
    data: dict,
    bw_method=1,
    xlim=None,
    xnorm="linear",
    ynorm=False,
    do_sem=False,
    label="",
    ylabel=True,
    legend=True,
    cmap="tab10",
    add_means=True,
    line_kwargs: dict = {},
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(2.5, 2.5), tight_layout=True)
    else:
        fig = ax.get_figure()

    from scipy.stats import gaussian_kde

    if xlim is not None:
        (mn, mx) = xlim
    else:
        mn = np.min([np.min(v) for v in data.values()])
        mx = np.max([np.max(v) for v in data.values()])

    if xnorm == "linear":
        x, step = np.linspace(mn, mx, 300, retstep=True)
    elif xnorm == "log":
        print(mn, mx)
        x = np.logspace(np.log10(mn), np.log10(mx), 300, base=10)
    else:
        raise ValueError("norm can be either 'linear' or 'log'")

    colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(data)))

    for (data_label, data_vals), default_color in zip(data.items(), colors):
        if not do_sem:
            kde = gaussian_kde(data_vals, bw_method=bw_method)
            y = kde(x)
            y_sem = None
        else:
            print("hai")
            kde = None
            ys = np.array(
                [
                    gaussian_kde(data_vals_, bw_method=bw_method)(x)
                    for data_vals_ in data_vals
                ]
            )  # data_vals should be (k, n), where k is the number of distros of that kind
            y = ys.mean(axis=0)
            y_sem = sem(ys, axis=0)

        if ynorm:
            y = (y * 100) * step
            y_sem = (y_sem * 100) * step

        style = {"color": default_color, "linewidth": 0.5}
        style.update(line_kwargs.get(data_label, {}))

        ax.plot(x, y, label=data_label, **style)
        if y_sem is not None:
            ax.fill_between(x, y - y_sem, y + y_sem, alpha=0.25, **style)

        if add_means:
            avg = np.mean([np.mean(data_vals_) for data_vals_ in data_vals])
            if kde is not None:
                kde_avg = kde(avg)
            else:
                idx = np.searchsorted(x, avg)
                kde_avg = y[idx - 1 : idx + 1].mean()
            ax.plot(
                avg,
                kde_avg,
                marker="v",
                color=style["color"],
                markersize=1,
                linestyle="none",
            )
            ax.axvline(x=avg, **style)
    ax.set_xlabel(label)
    if ylabel:
        if ynorm:
            ax.set_ylabel("percentage of cells")
        else:
            ax.set_ylabel("density")
    if legend:
        ax.legend()
    ax.set_xscale(xnorm)

    return fig, ax


# plot nested distros as a row of kdes
def plot_kde_row(
    data: dict,  # dict of dicts
    line_kwargs: dict = {},
    title: str = None,
    sharey=True,
    panel_width=1.5,
    panel_height=1.5,
    legend_panel=-1,
    legend_kwargs: dict = {},
    **kwargs,
):
    fig, axes = plt.subplots(
        ncols=len(data),
        nrows=1,
        figsize=(panel_width * len(data), panel_height),
        sharey=sharey,
        tight_layout=True,
    )
    if len(data) == 1:
        axes = [axes]  # plt.subplots returns a bare Axes, not an array, when ncols=1

    for i, (k, data_) in enumerate(data.items()):
        ax = plot_kdes(
            data_,
            line_kwargs=line_kwargs,
            ax=axes[i],
            ylabel=(i == 0),
            legend=False,
            **kwargs,
        )
        ax.set_title(k)
    # title
    if title is not None:
        center_title(fig, axes, title)

    # legend
    if legend_panel is not None:
        handles, labels = axes[0].get_legend_handles_labels()
        small_legend = dict(
            fontsize=5,
            handlelength=1.0,
            labelspacing=0.3,
            borderaxespad=0.3,
            frameon=False,
        )
        small_legend.update(legend_kwargs)
        axes[legend_panel].legend(handles, labels, **small_legend)

    return fig, axes


""" DISTROS """


# plot data distro as a raincloud
def plot_raincloud(data, label="", xlim=None, ax=None, log=False):
    if ax is None:
        _, ax = plt.subplots(figsize=(2.5, 2.5), tight_layout=True)

    cloud_color = "#666666"
    rain_color = "#246193"

    if log:
        data = np.log10(data)
        label = f"log₁₀({label})"

    # half violin (KDE)
    from scipy.stats import gaussian_kde

    if xlim is not None:
        x = np.linspace(xlim[0], xlim[1], 300)
    else:
        x = np.linspace(data.min(), data.max(), 300)

    kde = gaussian_kde(data)
    y = kde(x)
    y_norm = y / y.max() * 0.3  # scale height

    offset = 0.5
    ax.fill_between(
        x, offset, offset + y_norm, alpha=0.5, color=cloud_color
    )  # 0.6 is to offset to the top of figure
    ax.plot(x, offset + y_norm, color=cloud_color, linewidth=0.5)

    # jittered strip plot
    jitter = np.random.uniform(-0.125, 0.125, size=len(data))
    ax.scatter(data, 0.3 + jitter, s=2, alpha=0.4, color=rain_color)

    # boxplot
    ax.boxplot(
        data,
        vert=False,
        positions=[0.1],
        widths=[0.08],
        patch_artist=True,
        boxprops=dict(facecolor=rain_color, alpha=0.85),
        medianprops=dict(color="k", linewidth=1.5),
        whiskerprops=dict(color="k"),
        capprops=dict(color="k"),
        flierprops=dict(marker=".", color=rain_color, markersize=2, alpha=0.4),
    )

    ax.axvline(x=0, color="#666666", linestyle="--", linewidth=0.5)
    ax.set_xlabel(label)
    if xlim is not None:
        ax.set_xlim(xlim)
    ax.set_yticks([])
    ax.set_ylim(0, 1.1)
    for spine in ["left", "top", "right"]:
        ax.spines[spine].set_visible(False)

    return ax


""" ACROSS SESSIONS """


# plot data distro as boxplots across sessions
def plot_boxplots_sess(data_sess, sess_ids, data_label):
    fig, ax = plt.subplots(figsize=(6, 3), tight_layout=True)

    ax.boxplot(
        data_sess,
        widths=0.5,
        patch_artist=True,
        flierprops=dict(
            marker="o",
            markersize=1.5,
            alpha=0.4,
            markeredgewidth=0,
            markerfacecolor="steelblue",
        ),
        medianprops=dict(color="k", linewidth=1),
        boxprops=dict(facecolor="steelblue", alpha=0.6),
        whiskerprops=dict(linewidth=0.8),
        capprops=dict(linewidth=0.8),
    )

    ax.axhline(y=0, color="k", linewidth=0.5, linestyle="--", zorder=0)

    ax.set_xlabel("Session")
    ax.set_ylabel(data_label)
    ax.set_xticks(np.arange(len(sess_ids)) + 1)
    ax.set_xticklabels(sess_ids, rotation=45, ha="right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.show()


# plot data distro as ridges across sessions (from sns galler)
def plot_ridges_sess(data_sess, key, sess_ids, data_label):
    saved_params = plt.rcParams.copy()
    sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})

    # initialize the facetgrid object
    palette = sns.cubehelix_palette(len(sess_ids), rot=-0.25, light=0.7)
    grid = sns.FacetGrid(
        data_sess, row="key", hue="key", aspect=15, height=0.5, palette=palette
    )

    # draw the densities
    grid.map(
        sns.kdeplot,
        key,
        bw_adjust=0.5,
        clip_on=False,
        fill=True,
        alpha=1,
        linewidth=1.5,
    )
    grid.map(sns.kdeplot, key, clip_on=False, color="w", lw=2, bw_adjust=0.5)

    # passing color=None to refline() uses the hue mapping
    grid.refline(y=0, linewidth=1.2, linestyle="-", color=None, clip_on=False)

    # add a line at 0
    grid.map(plt.axvline, x=0, color="#ffffff", linewidth=2, linestyle="--")

    # define and use a simple function to label the plot in axes coordinates
    def label(x, color, label):
        ax = plt.gca()
        ax.text(
            0,
            0.2,
            label,
            fontweight="bold",
            color=color,
            ha="left",
            va="center",
            transform=ax.transAxes,
        )

    grid.map(label, key)

    # set the subplots to overlap
    grid.figure.subplots_adjust(hspace=-0.25)

    # remove axes details that don't play well with overlap
    grid.set_titles("")
    grid.set(yticks=[], ylabel="")
    grid.despine(bottom=True, left=True)

    # update axis label
    grid.set_axis_labels(x_var=data_label, y_var="")

    plt.rcParams.update(saved_params)


""" GROUPED DISTROS """


# plot one violin per group within each condition (vertical)
def plot_grouped_violin(
    data,
    ylabel="",
    ylim=None,
    title="",
    colors=None,
    ax=None,
):
    # data: {condition: {group: values}}  (values = array-like of samples)
    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 3), tight_layout=True)

    conditions = list(data)
    groups = list(data[conditions[0]])

    if colors is None:
        colors = {g: f"C{i}" for i, g in enumerate(groups)}

    x = np.arange(len(conditions))
    width = 0.8 / len(groups)

    for i, g in enumerate(groups):
        positions = x + (i - (len(groups) - 1) / 2) * width
        vp = ax.violinplot(
            [data[c][g] for c in conditions],
            positions=positions,
            widths=width * 0.9,
            bw_method=0.2,
            showmeans=False,
            showmedians=True,
            showextrema=True,
        )
        for body in vp["bodies"]:
            body.set_facecolor(colors[g])
            body.set_edgecolor("k")
            body.set_linewidth(0.5)
            body.set_alpha(0.8)
        for element in ("cmedians", "cmaxes", "cmins", "cbars"):
            vp[element].set_color("k")
            vp[element].set_linewidth(0.5)
        # dummy patch for legend
        ax.bar(np.nan, np.nan, color=colors[g], linewidth=0, label=g)

    ax.legend(loc="upper right")
    ax.axhline(y=0, linewidth=0.5, color="k")

    ax.set_ylim(ylim)

    ax.set_xticks(x, conditions, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return fig, ax


def plot_grouped_means(
    data: dict,
    ylim=None,
    colors: dict = {},
    markers: dict = {},
    cmap="tab10",
    scale_ms=True,
    ms=4,
    ms_frac=0.8,
    ms_range=(1.5, 8),
    errorbar_kwargs: dict = {},
    cluster_frac=0.6,
    legend=True,
    legend_kwargs: dict = {},
    ax=None,
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(2.5, 2.5), tight_layout=True)
    else:
        fig = ax.get_figure()

    subjects = list(data)
    groups = list(dict.fromkeys(g for sub in data.values() for g in sub))
    hues = list(
        dict.fromkeys(h for sub in data.values() for grp in sub.values() for h in grp)
    )
    default_colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(hues)))
    default_markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    colors_ = {h: colors.get(h, c) for h, c in zip(hues, default_colors)}
    markers_ = {
        s: markers.get(s, default_markers[k % len(default_markers)])
        for k, s in enumerate(subjects)
    }

    w = 0.8 / len(hues)
    sw = w * cluster_frac / len(subjects)

    ax.set_xlim(-0.5, len(groups) - 0.5)

    if scale_ms:
        # width of one entry in points: x extent is pinned, so let the layout settle and measure
        fig.draw_without_rendering()
        pts_per_unit = ax.get_window_extent().width * 72 / fig.dpi / len(groups)
        ms_ = float(np.clip(sw * pts_per_unit * ms_frac, *ms_range))
    else:
        ms_ = ms

    for j, hue in enumerate(hues):
        hue_offset = (j - (len(hues) - 1) / 2) * w
        for k, subj in enumerate(subjects):
            offset = hue_offset + (k - (len(subjects) - 1) / 2) * sw
            pos, means, sems = [], [], []
            for i, group in enumerate(groups):
                vals = np.asarray(data[subj].get(group, {}).get(hue, []), dtype=float)
                vals = vals[np.isfinite(vals)]
                if len(vals) > 0:
                    pos.append(i + offset)
                    means.append(vals.mean())
                    sems.append(
                        vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                    )
            if not pos:
                continue

            kwargs = dict(
                fmt=markers_[subj],
                color=colors_[hue],
                ms=ms_,
                elinewidth=0.8,
                capsize=1.5,
                zorder=3,
            )
            kwargs.update(errorbar_kwargs.get(hue, {}))
            ax.errorbar(pos, means, yerr=sems, **kwargs)

    ax.set_ylim(ylim)
    ax.axhline(y=0, color="#666666", linestyle="--", linewidth=0.5)
    ax.set_xticks(np.arange(len(groups)), groups, rotation=45, ha="right")

    if legend:
        handles = [Patch(facecolor=colors_[h], label=h) for h in hues]
        handles += [
            Line2D(
                [], [], marker=markers_[s], color="k", linestyle="none", ms=ms_, label=s
            )
            for s in subjects
        ]
        ax.legend(handles=handles, framealpha=0.3, **legend_kwargs)

    return fig, ax


def plot_grouped_boxes(
    data: dict, ylim=None, colors: dict = {}, widths=None, plot_points=True, ax=None
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(2.5, 2.5), tight_layout=True)
    else:
        fig = ax.get_figure()

    rng = np.random.default_rng(0)

    # data is {group: {hue: values}}; groups go along x, hues sit side by side
    groups = list(data)
    hues = list(dict.fromkeys(h for sub in data.values() for h in sub))
    default_colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(hues)))
    w = 0.8 / len(hues)
    bw = w * 0.9 if widths is None else widths

    for j, (hue, default_color) in enumerate(zip(hues, default_colors)):
        color = colors.get(hue, default_color)
        offset = (j - (len(hues) - 1) / 2) * w
        pos, sets = [], []
        for i, group in enumerate(groups):
            vals = np.asarray(data[group].get(hue, []), dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                pos.append(i + offset)
                sets.append(vals)
        if not sets:
            continue

        # whiskers at the 5th/95th percentiles; every point is drawn below
        parts = ax.boxplot(
            sets,
            positions=pos,
            widths=bw,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            boxprops={
                "facecolor": (*to_rgb(color), 0.4),
                "edgecolor": "k",
                "linewidth": 0.5,
            },
            whiskerprops={"color": "k", "linewidth": 0.5},
            capprops={"color": "k", "linewidth": 0.5},
            medianprops={"color": "k", "linewidth": 0.8, "zorder": 4},
        )
        parts["boxes"][0].set_label(hue)

        if plot_points:
            for p, vals in zip(pos, sets):
                x = p + (rng.random(len(vals)) - 0.5) * bw * 0.5
                ax.scatter(
                    x, vals, color=color, s=1.5, alpha=0.2, linewidths=0, zorder=3
                )

    ax.set_ylim(ylim)

    ax.axhline(y=0, color="#666666", linestyle="--", linewidth=0.5)
    ax.set_xticks(np.arange(len(groups)), groups, rotation=45, ha="right")
    ax.legend()

    return fig, ax


""" GROUPED VALUES """


# plot one bar per group within each condition (vertical)
def plot_grouped_bar_v(
    data,
    ylabel="",
    title="",
    colors=None,
    ax=None,
):
    # data: {condition: {group: value}}
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 2), tight_layout=True)

    conditions = list(data)
    groups = list(data[conditions[0]])

    if colors is None:
        colors = {g: f"C{i}" for i, g in enumerate(groups)}

    x = np.arange(len(conditions))
    width = 0.8 / len(groups)

    for i, g in enumerate(groups):
        ax.bar(
            x + (i - (len(groups) - 1) / 2) * width,
            [data[c][g] for c in conditions],
            width,
            color=colors[g],
            linewidth=0,
            label=g,
        )

    ax.legend(loc="upper right")
    ax.axhline(y=0, linewidth=0.5, color="k")

    ax.set_xticks(x, conditions, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return ax


# plot one bar per group within each condition (horizontal)
def plot_grouped_bar_h(
    data,
    do_sem=False,
    ylabel="",
    title="",
    colors=None,
    legend=True,
    ax=None,
):
    # data: {condition: {group: value}}
    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 3), tight_layout=True)

    conditions = list(data)
    groups = list(data[conditions[0]])
    if colors is None:
        colors = {g: f"C{i}" for i, g in enumerate(groups)}

    y = np.arange(len(conditions))
    height = 0.8 / len(groups)

    for i, g in enumerate(groups):
        if do_sem:
            data_mu = [np.mean(data[c][g]) for c in conditions]
            data_sem = [sem(data[c][g]) for c in conditions]
        else:
            data_mu = [data[c][g] for c in conditions]
            data_sem = None
        ax.barh(
            y + (i - (len(groups) - 1) / 2) * height,
            data_mu,
            height,
            xerr=data_sem,
            error_kw=dict(capsize=2, elinewidth=1, capthick=1)
            if data_sem is not None
            else None,
            color=colors[g],
            linewidth=0,
            label=g,
        )

    if legend:
        ax.legend(loc="upper right")
    ax.axvline(x=0, linewidth=0.5, color="k")

    ax.set_yticks(y, conditions)
    ax.set_xlabel(ylabel)
    ax.set_title(title)

    return fig, ax
