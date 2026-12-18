"""Re-run the original eight EPA development questions against reference answers."""

from pathlib import Path
import sys
from benchmarks.evaluate import run

questions = [
    "For 2008 vehicles with four cylinders, rank manufacturers by average highway MPG, highest first.",
    "By class, what percentage of rows with cyl >= 6 have hwy >= 25?",
    "For front-wheel-drive vehicles only (drv = f), what is the Pearson correlation between displ and hwy?",
    "How many vehicles have cyl >= 8 OR hwy < 18? Count each vehicle only once.",
    "Which three models have the highest median city MPG among vehicles with engine displacement under 2.5 litres?",
    "For each vehicle class, how much did average highway MPG change from 1999 to 2008?",
    "Which manufacturer has the largest average gap between highway and city MPG? Only include manufacturers with at least 10 records.",
    "Rank the top 3 manufacturers by median hwy where year = 2008 and displ >= 3.",
]


def cases():
    refs = [
        lambda d: (
            d.query("year == 2008 and cyl == 4")
            .groupby("manufacturer")
            .hwy.mean()
            .sort_values(ascending=False)
        ),
        lambda d: (
            d.query("cyl >= 6")
            .groupby("class")
            .hwy.apply(lambda x: 100 * (x >= 25).mean())
            .sort_values(ascending=False)
        ),
        lambda d: d.query("drv=='f'").displ.corr(d.query("drv=='f'").hwy),
        lambda d: ((d.cyl >= 8) | (d.hwy < 18)).sum(),
        lambda d: d.query("displ<2.5").groupby("model").cty.median().nlargest(3),
        lambda d: (
            d.groupby(["class", "year"])
            .hwy.mean()
            .unstack()
            .diff(axis=1)[2008]
            .sort_values(ascending=False)
        ),
        lambda d: (
            (d.hwy - d.cty)
            .groupby(d.manufacturer)
            .agg(["size", "mean"])
            .query("size>=10")["mean"]
            .nlargest(1)
        ),
        lambda d: (
            d.query("year==2008 and displ>=3").groupby("manufacturer").hwy.median().nlargest(3)
        ),
    ]
    for question, reference in zip(questions, refs, strict=True):
        yield "mpg", question, reference


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), cases)
