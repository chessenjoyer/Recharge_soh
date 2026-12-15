"""Choose one monotone charging indicator inside the training cells of four Peng groups."""

from soh.peng.candidate_benchmark import run
from soh.peng.health_marker import NAME, predictions


if __name__ == "__main__":
    run(__doc__, "peng_health_marker", predictions, (NAME,),
        groups={"XJTU-2C", "XJTU-3C", "XJTU-RW", "TJU-1"}, shares=(.025, .1, .25, .5, 1.))
