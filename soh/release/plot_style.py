"""Common SciencePlots settings for ReCharge figures with Russian labels."""


def paper_style():
    import matplotlib.pyplot as plt
    import scienceplots  # Registers the bundled Matplotlib styles.

    return plt.style.context(["science", "no-latex", "bright", {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 10,
        "mathtext.fontset": "dejavuserif",
        "savefig.dpi": 240,
    }])
