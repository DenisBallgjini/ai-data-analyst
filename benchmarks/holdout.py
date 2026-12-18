"""Frozen first-attempt evaluation. Never import these examples into the planner."""
from statistics import median

# File, prompt, reference computation. Each result is a scalar or an ordered
# series indexed by group. No partial credit for incomplete group lists.
def cases():
    yield "penguins", "Which island has the heaviest penguins on average?", lambda d: d.groupby("island").body_mass_g.mean().nlargest(1)
    yield "penguins", "Rank species by median flipper length in mm for females only, highest first.", lambda d: d[d.sex.str.lower()=="female"].groupby("species").flipper_length_mm.median().sort_values(ascending=False)
    yield "penguins", "Among penguins with body mass over 4000 grams, how strongly are bill length and bill depth correlated?", lambda d: d[d.body_mass_g>4000].bill_length_mm.corr(d[d.body_mass_g>4000].bill_depth_mm)
    yield "penguins", "How many records have bill_length_mm > 50 OR flipper_length_mm >= 220?", lambda d: int(((d.bill_length_mm>50)|(d.flipper_length_mm>=220)).sum())
    yield "penguins", "For each species, what percentage of rows with body_mass_g >= 3500 have bill_depth_mm < 17?", lambda d: d.query("body_mass_g>=3500").dropna(subset=["bill_depth_mm"]).groupby("species").bill_depth_mm.apply(lambda x:100*(x<17).mean()).sort_values(ascending=False)
    yield "taxis", "Which three pickup boroughs had the highest average fare for trips with at least two passengers?", lambda d: d.query("passengers>=2").groupby("pickup_borough").fare.mean().nlargest(3)
    yield "taxis", "Rank payment methods by average tip divided by fare per ride, excluding zero fares.", lambda d: d.query("fare>0").assign(ratio=lambda v:v.tip/v.fare).groupby("payment").ratio.mean().sort_values(ascending=False)
    yield "taxis", "Compare the average distance by color for trips where passengers = 1 and fare > 10, highest first.", lambda d: d.query("passengers==1 and fare>10").groupby("color").distance.mean().sort_values(ascending=False)
    yield "taxis", "Which pickup zone had the highest mean total for groups with at least 50 records?", lambda d: d.groupby("pickup_zone").total.agg(["size","mean"]).query("size>=50")["mean"].nlargest(1)
    yield "taxis", "How many rides had no tip but paid a toll?", lambda d: int(((d.tip==0)&(d.tolls>0)).sum())
    yield "gap", "For each continent, how much did average life expectancy change from 1952 to 2007?", lambda d: (d.query("year==2007").groupby("continent").lifeExp.mean()-d.query("year==1952").groupby("continent").lifeExp.mean()).sort_values(ascending=False)
    yield "gap", "In 2007, which five countries had the largest populations?", lambda d: d.query("year==2007").groupby("country")["pop"].sum().nlargest(5)
    yield "gap", "What was the median GDP per capita in Asia in 1997?", lambda d: median(d.query("continent=='Asia' and year==1997").gdpPercap)
    yield "gap", "What is the correlation between lifeExp and gdpPercap where year = 2002?", lambda d: d.query("year==2002").lifeExp.corr(d.query("year==2002").gdpPercap)
    yield "gap", "Rank continents by mean lifeExp in 1987, lowest first.", lambda d: d.query("year==1987").groupby("continent").lifeExp.mean().sort_values()
