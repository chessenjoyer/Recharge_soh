"""Render the paired Peng and ReCharge errors for all eleven battery groups."""

import numpy as np


def plot_current_peng(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from soh.release.plot_style import paper_style

    rows = data.loc[data.protocol == "Peng · online"]
    y = np.arange(len(rows))
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(8, 4.5), sharey=True)
        for ax, metric, label in zip(axes, ("rmse", "mape"), ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
            author = rows["author_" + metric]
            ours = rows["our_" + metric]
            ax.hlines(y, np.minimum(author, ours), np.maximum(author, ours), color="#a9b3b7", lw=1.4)
            ax.scatter(author, y - .09, label="Peng (повтор)", color="#b75322", marker="s", s=23)
            ax.scatter(ours, y + .09, label="ReCharge", color="#175b70", s=26)
            ax.set(xlim=(0, max(author.max(), ours.max())*1.08), xlabel=label)
            ax.grid(axis="x", alpha=.18)
        axes[0].set_yticks(y, rows.group)
        axes[0].invert_yaxis()
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
        fig.subplots_adjust(top=.88, bottom=.13, left=.18, right=.98, wspace=.12)
        fig.savefig(path)
        plt.close(fig)


if __name__ == "__main__":
    from results_analysis_code.article_tables import article_tables
    from soh.constants import PROCESSED_RESULTS

    protocol = "Peng · online"
    rows = article_tables(PROCESSED_RESULTS)[protocol]
    plot_current_peng(rows.assign(protocol=protocol), PROCESSED_RESULTS / "peng_damage_filter/peng_selected.png")
