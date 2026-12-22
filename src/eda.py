"""Training-only churn tables, figures and retention hypotheses."""

import os

import pandas as pd

from src.data_analysis import table
from src.data_cleaning import DOMAINS, NUMERIC, ROOT
from src.data_split import TRAIN, load_verified

os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter

TRAIN_HASH = "97c9849245172a9f734e98a1067ca12d9b3c65aade71864129d3342dbf94815d"
REPORTS = ROOT / "reports"
MIN_SIZE = 50
BLUE, RED = "#186481", "#c44830"
LABELS = ["Retained", "Churned"]


def summarize(target, groups):
    counts = target.groupby(groups, observed=True).agg(customers="size", churned="sum")
    counts["rate_pct"] = 100 * counts.churned / counts.customers
    counts["share_of_churn_pct"] = 100 * counts.churned / target.sum()
    counts["small"] = counts.customers < MIN_SIZE
    return counts.rename_axis("group").reset_index()


def analyze(d):
    y = d.Churn
    groups = {name: d[name] for name in DOMAINS if name != "Churn"}
    groups["TenureMonths"] = pd.cut(d.tenure, [-1, 6, 12, 24, 48, float("inf")],
                                    labels=["0–6", "7–12", "13–24", "25–48", "49+"])
    groups["MonthlyBand"] = pd.cut(d.MonthlyCharges, [0, 35, 60, 85, float("inf")],
                                   right=False, labels=["<35", "35 to <60", "60 to <85", "85+"])
    groups["Contract / Internet"] = d.Contract + " / " + d.InternetService
    groups["Support / Security"] = d.TechSupport + " / " + d.OnlineSecurity
    segments = pd.concat([summarize(y, g).assign(feature=k) for k, g in groups.items()],
                         ignore_index=True)
    counts = y.value_counts().sort_index().rename("customers").reset_index()
    counts["pct"] = counts.customers * 100 / len(y)
    stats = []
    for label, frame in [("All", d), ("Retained", d[y == 0]), ("Churned", d[y == 1])]:
        for name in NUMERIC:
            values = frame[name]
            q1, q3 = values.quantile([.25, .75])
            margin = 1.5 * (q3 - q1)
            flags = (~values.between(q1 - margin, q3 + margin)).sum()
            stats.append(dict(status=label, metric=name, **values.describe().to_dict(),
                              iqr_flags=flags))
    corr = d[[*NUMERIC, "Churn"]].corr().rename_axis("metric").reset_index()
    return dict(target=counts, segments=segments, numerical=pd.DataFrame(stats), correlation=corr)


def draw(d, results, folder):
    sns.set_theme(style="whitegrid", palette=[BLUE, RED], font_scale=1.05)
    folder.mkdir(exist_ok=True, parents=True)

    def save(fig, ax, name, title):
        ax.set_title(title, loc="left", pad=18, weight="bold", color="#17334a")
        sns.despine(ax=ax)
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=.25)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    target = results["target"]
    bars = ax.barh(LABELS, target.pct, color=[BLUE, RED], height=.55)
    ax.bar_label(bars, labels=[f" {n:,} ({p:.2f}%)" for n, p in zip(target.customers, target.pct)])
    ax.set(xlim=(0, 100), xlabel="Share of training customers (%)")
    save(fig, ax, "01_target", "Customer retention and churn")

    for i, (col, label) in enumerate(zip(NUMERIC, ["Tenure (months)", "Monthly charges",
                                                   "Total charges"]), 2):
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(data=d, x=col, hue=d.Churn.map(dict(enumerate(LABELS))),
                     hue_order=LABELS, bins=24, stat="percent", common_norm=False,
                     element="step", alpha=.25, ax=ax)
        ax.set(xlabel=label, ylabel="Customers within status (%)")
        save(fig, ax, f"0{i}_{col}", f"{label} by churn status")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(results["correlation"].set_index("metric"), annot=True, fmt=".2f",
                cmap="vlag", vmin=-1, vmax=1, ax=ax)
    ax.set_ylabel("")
    save(fig, ax, "09_correlation", "Pearson correlations in the training sample")

    segments = results["segments"]
    for name, feature in [("05_contract", "Contract"), ("06_payment", "PaymentMethod"),
                          ("07_internet", "InternetService"), ("08_support", "TechSupport"),
                          ("10_tenure", "TenureMonths"), ("11_risk", "Contract / Internet")]:
        rows = segments[(segments.feature == feature) & ~segments.small]
        if feature != "TenureMonths":
            rows = rows.sort_values("rate_pct", ascending=False)
        fig, ax = plt.subplots(figsize=(10, max(4, .65 * len(rows))))
        baseline = d.Churn.mean() * 100
        bars = ax.barh(rows.group, rows.rate_pct, height=.62,
                       color=[RED if v > baseline else BLUE for v in rows.rate_pct])
        ax.bar_label(bars, labels=[f" {v:.1f}%  (n={n:,})" for v, n in zip(rows.rate_pct, rows.customers)])
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="Churn rate within group")
        ax.xaxis.set_major_formatter(PercentFormatter())
        title = {"PaymentMethod": "payment method", "InternetService": "internet service",
                 "TechSupport": "technical support", "TenureMonths": "tenure in months",
                 "Contract / Internet": "contract and internet service", "Contract": "contract"}[feature]
        save(fig, ax, name, f"Churn by {title}  |  Red above {baseline:.1f}% overall")


def main():
    data = load_verified(TRAIN, TRAIN_HASH)
    results = analyze(data)
    folder = REPORTS / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")
    draw(data, results, REPORTS / "figures")
    write_report(results)


def write_report(results):
    segments = results["segments"]
    sections = ["# Customer churn | Training sample",
        "Stratified on Churn with a 20% holdout and seed 42. The 5,634 training "
        "customers and 1,409 reserved customers have disjoint IDs. All 7,043 "
        "records are preserved. Exclude customerID from predictors. Only the "
        "verified training file feeds this report.",
        "## Retention priorities",
        "1,495 customers churned (26.54%). Retained customers outnumber them "
        "2.77 to one. A majority-only prediction would miss every departure.",
        table(results["target"].round(2)),
        "### Where to test interventions",
        "These observations are specific to the pinned training snapshot. "
        "Groups overlap across features. Do not sum their churn counts or infer causality.",
        "- **Monthly contracts.** 1,326 of 3,102 churned (42.75%), versus 39 of "
        "1,359 on two-year agreements (2.87%). Monthly customers account for "
        "88.70% of departures. Test optional renewal incentives against a control. "
        "Customers already inclined to stay may prefer longer commitments.",
        "- **Monthly fiber customers.** 940 of 1,707 churned (55.07%), versus "
        "309 of 973 monthly DSL customers (31.76%). Prioritize service reviews "
        "and trial proactive troubleshooting. Pricing and coverage may differ.",
        "- **Early tenure.** 611 of 1,170 in months 0–6 churned (52.22%), versus "
        "178 of 1,789 at 49+ months (9.95%). Test first-bill check-ins. "
        "Long-tenure customers are survivors, so this is not a six-month forecast.",
        "- **Support and security.** 1,000 of 2,034 internet customers without "
        "either service churned (49.16%), versus 77 of 886 with both (8.69%). "
        "Pilot guided setup. Bundle choice may reflect contract or budget.",
        "- **Electronic checks.** 865 of 1,891 churned (45.74%). Investigate "
        "payment friction and test reminders. Billing failures were not measured.",
        "## Numerical profiles",
        "Median tenure was 10 months for churners versus 38 for retained customers. "
        "Churners paid higher monthly charges on average but accumulated lower totals. "
        "Totals are right-skewed and track tenure closely (Pearson r = 0.83). "
        "Flags use each row's quartiles and 1.5 IQR fences. No observations removed.",
        table(results["numerical"].round(2)), table(results["correlation"].round(3)),
        "## Segment reference",
        "rate_pct divides departures by customers in that group. share_of_churn_pct "
        "divides departures by all 1,495 churners. Both are percentages. "
        "Groups below 50 customers are flagged and omitted from rate charts. "
        "This descriptive cutoff and the billing and tenure bands are analyst choices. "
        "Rates are unadjusted and do not quantify uncertainty."]
    for feature, frame in segments.groupby("feature", sort=False):
        sections.extend([f"### {feature}", table(frame.drop(columns="feature").round(2))])
    sections.append("## Figures")
    for path in sorted((REPORTS / "figures").glob("*.png")):
        sections.append(f"![{path.stem}](figures/{path.name})")
    (REPORTS / "eda_report.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
