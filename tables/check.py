"""Calculates the numbers of the paper again from the saved results and compares them with the printed values.

    python tables/check.py

It needs only Python 3.9 or newer. No data set, no trained network and no further package is used, and it takes a few seconds.
It writes one text file for every table (with the values of the single runs where they exist) and numbers.csv, which lists
every number that was compared, with the place in the paper, the printed value, the calculated value and the source.

In numbers.csv, "single runs" means that the value was calculated from the results of the single runs. "average" means that the
single runs are no longer available, so that the printed value can only be compared with the average in the report of that time."""
import csv
import json
import math
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
T4 = 2.7764451051977987  # 97.5 % quantile of the Student-t distribution with four degrees of freedom
ROWS, BAD = [], []


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def table(name):
    with open(ROOT / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def normal(values):
    """mean and half width of the nominal 95 % interval"""
    return [st.mean(values), 1.96 * st.stdev(values) / math.sqrt(len(values))]


def student(values):
    """mean and half width of the Student-t interval for five seeds"""
    return [st.mean(values), T4 * st.stdev(values) / math.sqrt(len(values))]


def compare(place, what, printed, values, source, kind="single runs", known=False):
    """printed = the text in the paper, values = the calculated numbers in the same order, known = a difference that README.md explains"""
    values = values if isinstance(values, (list, tuple)) else [values]
    shown = re.findall(r"[-+]?\d[\d,]*\.?\d*(?:e-?\d+)?", printed.replace("\u2212", "-"))
    assert len(shown) == len(values), (place, what, printed, values)
    ok = True
    for s, v in zip(shown, values):
        s = s.replace(",", "")
        mantissa, _, power = s.partition("e")
        step = 10.0 ** (int(power or 0) - len(mantissa.partition(".")[2]))
        ok &= abs(float(s) - v) <= 0.5001 * step
    ROWS.append({"place": place, "what": what, "paper": printed, "calculated": " ".join(f"{v:.6g}" for v in values),
                 "agrees": "yes" if ok else "differs in the last digit, see README.md" if known else "NO", "from": kind, "source": source})
    if not ok and not known:
        BAD.append(ROWS[-1])


# ---------------------------------------------------------------- exchanged backgrounds (Tables C.2 and C.3, Figure 5a and b)
SEEDS = range(22, 27)
RUNS = "artifacts/prospective_v2/runs"
NAMES = {"landbird/land": "Landbirds on land", "landbird/water": "Landbirds on water",
         "waterbird/land": "Waterbirds on land", "waterbird/water": "Waterbirds on water"}
sel = {s: load(f"{RUNS}/erm_lam0_seed{s}/selection.json") for s in SEEDS}
shift = {s: load(f"{RUNS}/erm_lam0_seed{s}/shift_results.json") for s in SEEDS}
val = {s: {g["name"]: g for g in sel[s]["families"]["groups"]["slices"]} for s in SEEDS}
out = {s: {g["slice"]: g for g in shift[s]["by_group"]} for s in SEEDS}

C2 = {"landbird/land": (467, "0.990 0.005", "0.038 0.016", "0.737 0.046", "0.436 0.045", "0.590 0.027"),
      "landbird/water": (466, "0.703 0.019", "1.670 0.156", "0.794 0.032", "0.289 0.014", "0.365 0.026"),
      "waterbird/land": (133, "0.389 0.021", "7.717 0.800", "0.973 0.033", "0.764 0.031", "0.786 0.036"),
      "waterbird/water": (133, "0.920 0.013", "0.638 0.038", "2.063 0.054", "0.511 0.021", "0.248 0.015")}
FIELDS = (("accuracy", "accuracy"), ("nll", "loss"), ("raw_fisher", "raw information"),
          ("projected_fisher", "remaining information"), ("projected_over_raw", "remaining share"))
rows = []
for g, printed in C2.items():
    compare("Table C.2", f"{NAMES[g]}, number of images", str(printed[0]), val[22][g]["n"], f"{RUNS}/erm_lam0_seed22/selection.json")
    for (field, name), p in zip(FIELDS, printed[1:]):
        compare("Table C.2, Figure 5a", f"{NAMES[g]}, {name}", p, normal([val[s][g][field] for s in SEEDS]), f"{RUNS}/erm_lam0_seed*/selection.json")
    rows += [{"group": NAMES[g], "seed": s, "images": val[s][g]["n"], **{n: val[s][g][f] for f, n in FIELDS}} for s in SEEDS]
save("table-C2-four-groups.csv", rows)

C3 = {"landbird/land": ("2,255", "98.9", "99.3", "72.6", "26.7 1.8", "26.8", "14.8"),
      "landbird/water": ("2,255", "71.3", "72.3", "99.2", "-26.9 2.0", "0.2", "0.1"),
      "waterbird/land": ("642", "42.3", "40.6", "92.3", "-51.7 2.0", "1.1", "0.3"),
      "waterbird/water": ("642", "92.0", "93.2", "40.6", "52.6 1.4", "56.4", "41.8")}
FIELDS = (("acc_original", "accuracy, original"), ("acc_same", "accuracy, same type"), ("acc_opposite", "accuracy, opposite type"),
          ("delta_nuisance", "fall"), ("flip_among_correct", "misclassified, all"), ("confident_flip_quantile", "misclassified, confident half"))
rows = []
for g, printed in C3.items():
    compare("Table C.3", f"{NAMES[g]}, birds", printed[0], out[22][g]["n"], f"{RUNS}/erm_lam0_seed22/shift_results.json")
    for (field, name), p in zip(FIELDS, printed[1:]):
        v = normal([100 * out[s][g][field] for s in SEEDS])
        compare("Table C.3, Figure 5b", f"{NAMES[g]}, {name} (%)", p, v if " " in p else v[0], f"{RUNS}/erm_lam0_seed*/shift_results.json")
    rows += [{"group": NAMES[g], "seed": s, "birds": out[s][g]["n"], **{n: out[s][g][f] for f, n in FIELDS}} for s in SEEDS]
save("table-C3-exchanged-backgrounds.csv", rows)
compare("Appendix C.2", "Waterbirds on water, confident half misclassified in front of other water (%)", "0.7",
        st.mean(100 * out[s]["waterbird/water"]["confident_flip_quantile_same"] for s in SEEDS), f"{RUNS}/erm_lam0_seed*/shift_results.json")

# other rules for the selection
count = {}
for s in SEEDS:
    mid = st.median(g["nll"] for g in val[s].values())
    good = [g for g in val[s].values() if g["accuracy"] >= sel[s]["val_overall_accuracy"] and g["nll"] <= mid]
    assert sorted(g["name"] for g in good) == ["landbird/land", "waterbird/water"]
    for pool, name in ((good, "qualified"), (list(val[s].values()), "all four")):
        for rule, key in (("smallest remaining share", lambda g: g["projected_over_raw"]), ("lowest accuracy", lambda g: g["accuracy"]),
                          ("highest loss", lambda g: -g["nll"]), ("smallest raw information", lambda g: g["raw_fisher"]),
                          ("smallest remaining information", lambda g: g["projected_fisher"])):
            k = (name, rule, min(pool, key=key)["name"])
            count[k] = count.get(k, 0) + 1
save("text-C2-other-rules.csv", [{"among": a, "rule": b, "selected group": NAMES[c], "seeds": n} for (a, b, c), n in count.items()])
for pool, rule, group in (("qualified", "smallest remaining share", "waterbird/water"), ("qualified", "lowest accuracy", "waterbird/water"),
                          ("qualified", "highest loss", "waterbird/water"), ("qualified", "smallest raw information", "landbird/land"),
                          ("qualified", "smallest remaining information", "landbird/land"), ("all four", "lowest accuracy", "waterbird/land"),
                          ("all four", "highest loss", "waterbird/land")):
    compare("Appendix C.2", f"{rule}, among {pool}: {NAMES[group]} (seeds)", "5", count.get((pool, rule, group), 0), f"{RUNS}/erm_lam0_seed*/selection.json")

# other ways to calculate the share
M = table("reanalysis/matrix_constructions/per_seed_moments_and_fractions.csv")
for field, name, land, water in (("centered_fraction", "without the averages", "0.779", "0.855"), ("predictive_fisher_fraction", "with p(1-p)", "0.987", "0.273")):
    for g, p in (("landbird/land", land), ("waterbird/water", water)):
        compare("Appendix C.2", f"{NAMES[g]}, remaining share {name}", p, st.mean(float(r[field]) for r in M if r["group"] == g),
                "reanalysis/matrix_constructions/per_seed_moments_and_fractions.csv")
save("text-C2-ways-to-calculate-the-share.csv", [{"group": NAMES[r["group"]], "seed": r["seed"], "as in the main text": r["uncentered_fraction"],
     "without the averages": r["centered_fraction"], "with p(1-p)": r["predictive_fisher_fraction"]} for r in M])

# one number for a whole network
P = [float(r["D_max_pp"]) for r in table("reanalysis/four_way_swap/panel_c.csv")]
compare("Appendix C.2", "Rank correlations with the largest fall, smallest and largest", "-0.15 0.26", [min(P), max(P)], "reanalysis/four_way_swap/panel_c.csv")

# which birds will be misclassified
F = table("reanalysis/flip_prediction/paired_per_seed.csv")
part = lambda v, k: [float(r[k]) for r in F if r["variant"] == v]
m, h = normal(part("selected_slice", "delta_auprc"))
compare("Appendix C.2", "Selected group, gain in the area under the precision-recall curve", "0.0257 0.0211 0.0302", [m, m - h, m + h], "reanalysis/flip_prediction/paired_per_seed.csv")
for v, k, p, name in (("selected_slice", "delta_auroc", "0.0150", "Selected group, gain in the area under the ROC curve"),
                      ("selected_slice", "heldout_loglik_gain_per_row", "0.0128", "Selected group, gain in log-likelihood"),
                      ("pooled_no_group", "delta_auprc", "0.035", "All groups, gain in the area under the precision-recall curve"),
                      ("pooled_with_group", "delta_auprc", "-0.007", "All groups with the group known, change of the same area")):
    compare("Appendix C.2", name, p, st.mean(part(v, k)), "reanalysis/flip_prediction/paired_per_seed.csv")
compare("Section 6", "Seeds for which the prediction became better", "5", sum(x > 0 for x in part("selected_slice", "delta_auprc")), "reanalysis/flip_prediction/paired_per_seed.csv")

# ---------------------------------------------------------------- the group that the search found (Table C.5, Figure 5c)
H = "artifacts/hidden_slice_corrected_v2/aggregate.json"
agg = load(H)
arm = {r["key"]: r for r in agg["main_table"]}
metric = lambda k, name: arm[k]["metrics"][name]["values"]
C5 = (("erm_hidden_fisher", "Least information, CLIP direction", "0.005 0.001", "0.031 0.017", None),
      ("erm_high_loss", "High loss, same size", "0.019 0.006", "5.779 0.496", "-0.014 -0.020 -0.008"),
      ("erm_random_slice", "Random, same size", "0.013 0.001", "1.025 0.059", "-0.008 -0.009 -0.007"),
      ("erm_uniform_gate", "Whole class", "0.013 0.001", "1.027 0.049", "-0.008 -0.009 -0.007"),
      ("erm_random_nuisance", "Least information, random direction", "0.006 0.001", "0.031 0.015", "-0.0004 -0.0015 0.0007"))
found = metric("erm_hidden_fisher", "predictive_fisher")
rows = []
for k, name, info, loss, diff in C5:
    f, l = metric(k, "predictive_fisher"), metric(k, "slice_loss")
    compare("Table C.5, Figure 5c", f"{name}, remaining information", info, student(f), H)
    compare("Table C.5, Figure 5c", f"{name}, average loss", loss, student(l), H)
    if diff:
        m, h = student([a - b for a, b in zip(found, f)])
        compare("Table C.5", f"Found group minus {name}", diff, [m, m - h, m + h], H)
    rows += [{"group": name, "seed": s, "remaining information": a, "average loss": b} for s, a, b in zip(agg["seeds"], f, l)]
save("table-C5-group-found-by-the-search.csv", rows)
for place, name, printed, v in (
        ("Appendix C.4", "Average accuracy of the classifiers (%)", "76.3 0.7", student([100 * x for x in metric("erm_hidden_fisher", "overall_accuracy")])),
        ("Appendix C.4", "Accuracy of the worst group (%)", "57.3 1.3", student([100 * x for x in metric("erm_hidden_fisher", "oracle_worst_group_accuracy")])),
        ("Section 6", "Accuracy of the group that was found (%)", "98.8", 100 * st.mean(metric("erm_hidden_fisher", "slice_accuracy"))),
        ("Appendix C.4", "Share of the class in the group", "0.083", st.mean(metric("erm_hidden_fisher", "heldout_membership_mass"))),
        ("Appendix C.4", "Landbirds on land in the group (%)", "97.0", 100 * st.mean(arm["erm_hidden_fisher"]["composition"]["weighted_group_composition"]["landbird/land"]["values"])),
        ("Appendix C.4", "Overlap between searches in different folds", "0.258", st.mean(arm["erm_hidden_fisher"]["gate_stability"]["top_overlap"]["values"])),
        ("Appendix C.4", "Overlap with the group with a high loss", "0.001", st.mean(r["top_slice_jaccard"] for r in agg["selector_distinctness"]["per_seed"])),
        ("Appendix C.4", "Seeds in which the group with a high loss consists of landbirds", "3", sum(r["right_class"] == 0 for r in agg["selector_distinctness"]["per_seed"]))):
    compare(place, name, printed, v, H)
m, h = student(agg["hidden_vs_predefined"]["paired_difference"]["values"])
compare("Appendix C.4", "Found group minus the weakest known group", "-0.0029 -0.0034 -0.0024", [m, m - h, m + h], H)
S = [float(r["predictive_fisher_mean"]) for r in table("artifacts/hidden_slice_corrected_v2/sensitivity.csv") if r["selector"] == "fisher"]
compare("Appendix C.4", "Information for other sizes and shares, smallest and largest", "0.004 0.006", [min(S), max(S)], "artifacts/hidden_slice_corrected_v2/sensitivity.csv")
for k, name in (("fisher_repair", "penalty for the information"),):
    compare("Appendix C.6", f"Repair with the {name}: seeds in which the original classifier was kept", "5",
            int(next(r for r in table("artifacts/hidden_slice_corrected_v2/main_table.csv") if r["key"] == k)["repair_no_op_seeds"]), "artifacts/hidden_slice_corrected_v2/main_table.csv")
compare("Appendix C.6", "Group DRO, accuracy of the worst group (%)", "64.8", 100 * st.mean(metric("oracle_group_dro", "oracle_worst_group_accuracy")), H)
compare("Appendix C.6", "Group DRO, information of the group that a new search finds", "0.005", st.mean(metric("oracle_group_dro", "predictive_fisher")), H)

# ---------------------------------------------------------------- 75 audits (Table B.1)
W = "artifacts/w2_audit/report/ridge_exact_audit.csv"
audits = table(W)
test = [r for r in audits if r["split"] == "test" and r["schur_ridge"] == "0.001"]
kind = lambda r: ("CivilComments, known groups" if r["dataset"].startswith("Civil") else "Waterbirds, known groups") if r["method"] == "diagnostic" else (
    "Training on fixed features" if r["model"].startswith("Frozen") else "Training of all layers")
compare("Table B.1", "Number of audits", "75", len(test), W)
rows = []
for name, n, weak, gap, cert, low in (("CivilComments, known groups", "5", "1.456", "0.00116", "0.4970", "0.4618"), ("Waterbirds, known groups", "5", "0.211", "0.00125", "0.1639", "0.1504"),
                                      ("Training on fixed features", "30", "0.227", "0.00144", "0.1972", "0.1814"), ("Training of all layers", "35", "0.349", "0.00252", "0.2185", "0.2004")):
    R = [r for r in test if kind(r) == name]
    col = lambda k: [float(r[k]) for r in R]
    v = dict(audits=len(R), weakest=min(col("minimum_nuisance_eigenvalue")), gap=max(col("maximum_ridge_to_exact_gap")), certificate=min(col("exact_certificate")), lower=min(col("conservative_lower_certificate")))
    for p, k in ((n, "audits"), (weak, "weakest"), (gap, "gap"), (cert, "certificate"), (low, "lower")):
        compare("Table B.1", f"{name}, {k}", p, v[k], W)
    rows += [{"audited classifiers": name, "method": r["method"], "strength of the penalty": r["lambda_fg"], "seed": r["seed"], "weakest nuisance": r["minimum_nuisance_eigenvalue"],
              "largest gap": r["maximum_ridge_to_exact_gap"], "certificate without ridge": r["exact_certificate"], "lower bound": r["conservative_lower_certificate"]} for r in R]
save("table-B1-75-audits.csv", rows)
for ridge, p in (("0.0001", "0.00014"), ("0.001", "0.0014"), ("0.01", "0.014")):
    compare("Appendix B.4", f"Largest gap in a group, training on fixed features with the ridge {ridge}", p,
            max(float(r["maximum_ridge_to_exact_gap"]) for r in audits if r["split"] == "test" and r["model"].startswith("Frozen") and r["method"] != "diagnostic" and float(r["schur_ridge"]) == float(ridge)), W)

# ---------------------------------------------------------------- networks trained with the penalty, exchanged backgrounds (Appendix C.6)
choice = load("artifacts/prospective_v2/frozen_selection.json")["fg_lambda_choice"]["per_seed"]
tags = {s: choice[str(s)]["chosen_tag"] for s in SEEDS}
pen = {s: load(f"{RUNS}/{tags[s]}/shift_results.json") for s in SEEDS}
src = f"{RUNS}/*/shift_results.json"
compare("Appendix C.6", "Certificate on the validation data, ordinary training and with the penalty", "0.289 0.330",
        [st.mean(shift[s]["val_fisher_glass_certificate"] for s in SEEDS), st.mean(pen[s]["val_fisher_glass_certificate"] for s in SEEDS)], src)
compare("Appendix C.6", "Fall for the waterbirds on water with the penalty (percentage points)", "52.9",
        st.mean(100 * next(g for g in pen[s]["by_group"] if g["slice"] == "waterbird/water")["delta_nuisance"] for s in SEEDS), src)
compare("Appendix C.6", "Seeds for which no network with the penalty qualified", "2", sum(choice[str(s)]["fell_back"] for s in SEEDS), "artifacts/prospective_v2/frozen_selection.json")

# ---------------------------------------------------------------- strength of the penalty without group labels (Appendix C.6)
G = "artifacts/group_free_v2/aggregate.json"
pairs = {(r["candidate_policy"], r["baseline_policy"], r["metric"]): r["difference_candidate_minus_baseline"]["values"] for r in load(G)["paired_comparisons"]}
for k, name, p in (("test_accuracy", "Change of the average accuracy (percentage points)", "2.1 0.2 4.0"), ("test_worst_group_accuracy", "Change of the accuracy of the worst group (percentage points)", "-12.6 -21.6 -3.7")):
    m, h = student([100 * x for x in pairs["group_free", "matched_erm_lambda_0", k]])
    compare("Appendix C.6", name, p, [m, m - h, m + h], G)

# ---------------------------------------------------------------- averages of the original runs (Tables 1, C.1 and C.6, Sections 2 and 4)
REP = "reports/original_runs.md"
text = (ROOT / REP).read_text(encoding="utf-8")


def line(section, first):
    """numbers in the row of a table in the report that begins with the given word"""
    body = text.split("## " + section, 1)[1].split("\n## ", 1)[0]
    row = next(l for l in body.splitlines() if l.replace("*", "").startswith("| " + first + " |"))
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e-?\d+)?", row.replace("*", "").replace("+/-", " ").split("|", 2)[2])]


old = lambda place, what, printed, v, known=False: compare(place, what, printed, v, REP, "average", known)
v = line("Simulations with five seeds", "Accuracy")
old("Section 2, Appendix C.1", "Accuracy of the classifier that sees only the background (%)", "94.54", 100 * v[0])
old("Section 4, Appendix C.1", "Certificate", "1.22e-8 0.53e-8", line("Simulations with five seeds", "Fisher-Glass certificate"))
old("Section 4, Appendix C.1", "Certificate with the additional source", "0.01260 0.000001", line("Simulations with five seeds", "Reserve certificate"))
for g, b in (("1", "0.509"), ("2", "0.985"), ("4", "2.001")):
    old("Table C.1", f"Measured exponent for gamma = {g}", b, line("Simulations with other densities near zero", g)[1])
for k, b in (("1", "0.499 0.003"), ("2", "1.000 0.009"), ("3", "1.508 0.015")):
    old("Table C.1, Section 4", f"Measured exponent for {k} sources", b, line("Simulations with several sources", k))
C6 = (("ERM", "Ordinary", "77.2 0.1", "55.7 0.3", "1.969 0.007", "0.198 0.001"), ("JTT", "JTT", "77.4 0.1", "54.1 0.2", "2.167 0.004", "0.234 0.001"),
      ("Loss-CVaR", "Loss-CVaR", "78.2 0.1", "52.1 0.3", "2.427 0.041", "0.233 0.002"), ("Group DRO", "Group DRO", "80.9 0.3", "67.3 0.3", "1.143 0.021", "0.233 0.003"),
      ("Fisher-Glass", "Ordinary + Fisher-Glass", "80.4 0.2", "56.3 0.3", "1.866 0.025", "0.399 0.006"), ("Group DRO + FG", "Group DRO + Fisher-Glass", "80.6 0.9", "69.4 1.3", "0.855 0.082", "0.614 0.059"))
rows = []
for key, name, *printed in C6:
    v = line("Training on fixed features", key)
    for p, x, what in zip(printed, ([100 * v[0], 100 * v[1]], [100 * v[2], 100 * v[3]], v[4:6], v[6:8]), ("average accuracy (%)", "accuracy of the worst group (%)", "largest loss of a group", "certificate")):
        old("Table C.6, Table 1", f"{name}, {what}", p, x, known=key == "ERM")
    rows.append(dict(zip(("method", "average accuracy", "half width", "accuracy of the worst group", "half width ", "largest loss of a group", "half width  ", "certificate", "half width   "), [name] + v[:8])))
save("table-C6-training-on-fixed-features.csv", rows)
v, g = line("Training of all layers", "0.0001"), line("Training of all layers", "Group DRO")
old("Appendix C.6", "Penalty 1e-4: certificate without and with", "0.259 0.502", [g[3], v[6]])
old("Appendix C.6", "Penalty 1e-4: accuracy of the worst group without and with (%)", "53.2 57.7", [100 * g[1], 100 * v[2]])
old("Appendix C.6", "Penalty 1e-4: average accuracy without and with (%)", "85.4 79.5", [100 * g[0], 100 * v[0]])
old("Appendix C.6", "Penalty 1e-2: accuracy of the worst group (%)", "22.7", 100 * line("Training of all layers", "0.01")[2])
v = line("Known groups in CivilComments", "Overall accuracy")
old("Appendix C.3", "CivilComments, average accuracy (%)", "86.1", 100 * v[0])
old("Appendix C.3", "CivilComments, certificate", "0.500 0.001", line("Known groups in CivilComments", "Fisher-Glass certificate"))
old("Appendix C.3", "Waterbirds, average accuracy (%)", "77.1", 100 * line("Known groups in Waterbirds", "Overall accuracy")[0])
old("Appendix C.3", "Waterbirds, certificate", "0.165", line("Known groups in Waterbirds", "Fisher-Glass certificate")[0])
old("Appendix C.3", "Waterbirds, accuracy of the worst group (%)", "56.5", 100 * line("Known groups in Waterbirds", "Worst-group accuracy")[0])
a, b = line("Choice of examples, full shift", "1%")[:2]
old("Appendix C.6", "Gain in the worst group with 1% of new examples: product and loss alone (percentage points)", "4.5 3.3", [100 * a, 100 * b])

# ---------------------------------------------------------------- rounded values in the main text
near = lambda g, k: st.mean(val[s][g][k] for s in SEEDS)
for g, k, name, p in (("waterbird/land", "accuracy", "accuracy", "39"), ("waterbird/land", "projected_over_raw", "remaining share", "79"), ("waterbird/water", "projected_over_raw", "remaining share", "25"),
                      ("waterbird/water", "accuracy", "accuracy", "92"), ("landbird/land", "projected_over_raw", "remaining share", "59"), ("landbird/land", "accuracy", "accuracy", "99")):
    compare("Section 6", f"{NAMES[g]}, {name} (%)", p, 100 * near(g, k), f"{RUNS}/erm_lam0_seed*/selection.json")
low = [r for r in test if kind(r) == "Waterbirds, known groups"]
compare("Section 5", "Lowest certificate of all audits and its lower bound", "0.164 0.150", [min(float(r["exact_certificate"]) for r in test), min(float(r["conservative_lower_certificate"]) for r in test)], W)
compare("Section 5", "Audits with a positive lower bound", "75", sum(float(r["conservative_lower_certificate"]) > 0 for r in test), W)
gen = load("artifacts/prospective_v2/paired_generation.json")
compare("Appendix C.2", "Birds and images with new backgrounds", "5,794 23,176", [gen["n_source_images"], gen["n_generated"]], "artifacts/prospective_v2/paired_generation.json")
compare("Appendix C.6", "Images in the validation data", "1,199", sum(g["n"] for g in val[22].values()), f"{RUNS}/erm_lam0_seed22/selection.json")
run = load("artifacts/prospective_v2/training_index.json")["args"]
compare("Appendix C.2", "Training: epochs, first and last seed", "50 22 26", [run["epochs"], run["seeds"][0], run["seeds"][-1]], "artifacts/prospective_v2/training_index.json")
pro = load("artifacts/hidden_slice_corrected_v2/blind_protocol.json")["protocol"]
compare("Appendix B.5", "Search: data for the temperature (%), folds, restarts", "15 5 10", [100 * pro["calibration_fraction"], pro["crossfit_folds"], pro["gate"]["restarts"]], "artifacts/hidden_slice_corrected_v2/blind_protocol.json")

# known groups: accuracy of single groups and certificates for different nuisances (repetitions of the original runs)
DIAG = "artifacts/w2_audit/diagnostics/"
civil, water = load(DIAG + "civilcomments_seed_13.json"), load(DIAG + "waterbirds_seed_17.json")
acc = lambda d, n: 100 * next(g["accuracy"] for g in d["groups"] if n in g.values())
for d, n, name, p, s in ((civil, "muslim/y=0", "Nontoxic comments that mention Muslims", "60.1", "civilcomments_seed_13.json"), (civil, "black/y=0", "Nontoxic comments that mention Black people", "44.0", "civilcomments_seed_13.json"),
                         (water, "y=0/background=0", "Landbirds on land", "97.3", "waterbirds_seed_17.json"), (water, "y=1/background=0", "Waterbirds on land", "56.5", "waterbirds_seed_17.json")):
    compare("Appendix C.3", f"{name}, accuracy (%)", p, acc(d, n), DIAG + s)
assert civil["worst_group_by_inverse_fisher"]["accuracy"] == acc(civil, "muslim/y=0") / 100 and civil["worst_group_by_accuracy"]["accuracy"] == acc(civil, "black/y=0") / 100
assert water["worst_group_by_inverse_fisher"]["accuracy"] == acc(water, "y=0/background=0") / 100 and water["worst_group_by_accuracy"]["accuracy"] == acc(water, "y=1/background=0") / 100
KINDS = ("True labels", "Learned predictor", "Random", "No projection", "Too much projection", "Loss on test data")
rows = []
for d, name, s, printed in ((civil, "CivilComments", "civilcomments_seed_13.json", ("0.587", "0.499", "0.588", "0.588", "0.001", "0.060")), (water, "Waterbirds", "waterbirds_seed_17.json", ("0.266", "0.165", "0.482", "0.482", "0.012", "0.177"))):
    for k, p, r in zip(KINDS, printed, d["nuisance_ablation"]):
        compare("Table C.4", f"{name}, {k}", p, r["fisher_glass_certificate"], DIAG + s, known=name == "Waterbirds")
    rows.append({"data": name, **{k: r["fisher_glass_certificate"] for k, r in zip(KINDS, d["nuisance_ablation"])}})
save("table-C4-different-nuisances.csv", rows)

# ---------------------------------------------------------------- tables that stand only in the long version of the paper
LV = "Long version, "
q = lambda r: "waterbird/water" if "waterbird" in r["group"] else "landbird/land"
for g, name, printed in (("landbird/land", "LL", ("0.590 0.027", "0.779 0.028", "0.987 0.014", "0.987 0.014")), ("waterbird/water", "WW", ("0.248 0.015", "0.855 0.032", "0.273 0.016", "0.269 0.016"))):
    for f, p in zip(("uncentered_fraction", "centered_fraction", "predictive_fisher_fraction", "normalized_weight_comparator_fraction"), printed):
        compare(LV + "Table D.4", f"{name}, {f}", p, normal([float(r[f]) for r in M if r["group"] == g]), "reanalysis/matrix_constructions/per_seed_moments_and_fractions.csv")
D5 = {"22": "0.5570 0.2291 0.7430 0.8542 0.9817 0.2587", "23": "0.6048 0.2494 0.8098 0.8481 0.9920 0.2729", "24": "0.6356 0.2755 0.8132 0.8359 0.9620 0.3032", "25": "0.5803 0.2392 0.7514 0.9156 0.9998 0.2571", "26": "0.5716 0.2460 0.7779 0.8189 0.9998 0.2732"}
for s, p in D5.items():
    pick = {r["group"]: r for r in M if r["seed"] == s}
    compare(LV + "Table D.5", f"Seed {s}, shares of LL and WW in the three forms", p, [float(pick[g][f]) for f in ("uncentered_fraction", "centered_fraction", "predictive_fisher_fraction") for g in ("landbird/land", "waterbird/water")], "reanalysis/matrix_constructions/per_seed_moments_and_fractions.csv")
r = next(r for r in M if r["seed"] == "22" and r["group"] == "waterbird/water")
compare(LV + "Appendix D.2", "Seed 22, WW: squared average and variance of z", "2.094 0.0636", [float(r["mu_z"]) ** 2, float(r["cov_zz"])], "reanalysis/matrix_constructions/per_seed_moments_and_fractions.csv")
PA = {(r["cohort"], r["arm"], r["summary"]): r for r in table("reanalysis/four_way_swap/panel_a.csv")}
for c, a, printed in (("primary", "ERM", "1.142 0.012 0.500 0.010 0.442 0.011 0.289 0.014"), ("primary", "selected_FG", "0.730 0.086 0.484 0.047 0.435 0.043 0.330 0.043"), ("primary", "FG_minus_ERM", "-0.412 0.079 -0.016 0.046 -0.007 0.041 0.041 0.046"),
                      ("development", "ERM", "1.152 0.005 0.489 0.011 0.413 0.014 0.255 0.018"), ("development", "selected_FG", "0.754 0.118 0.519 0.065 0.433 0.057 0.303 0.082"), ("development", "FG_minus_ERM", "-0.398 0.118 0.030 0.063 0.020 0.066 0.048 0.095")):
    compare(LV + "Table D.6 (a)", f"{c}, {a}: A, P, H and C with half widths", printed, [float(PA[c, a, k][f]) for k in "APHC" for f in ("mean", "ci95_half_width")], "reanalysis/four_way_swap/panel_a.csv")
PB = {(r["cohort"], r["rule"]): r for r in table("reanalysis/four_way_swap/panel_b.csv")}
for rule, x, y in (("minimum_raw", "15.8 21.3", "16.9 23.2"), ("minimum_projected_largest_inverse_cvar_active", "-26.9 2.0", "-29.7 2.2"), ("largest_inverse_contribution", "26.7 1.8", "29.2 2.8")):
    for c, p in (("primary", x), ("development", y)):
        compare(LV + "Table D.6 (b)", f"{c}, {rule}", p, [float(PB[c, rule][f]) for f in ("mean", "ci95_half_width")], "reanalysis/four_way_swap/panel_b.csv")
PC = {(r["cohort"], r["summary"]): r for r in table("reanalysis/four_way_swap/panel_c.csv")}
for k, p in (("A", "-0.10 0.26 0.26 -0.13"), ("P", "-0.09 0.21 -0.03 -0.43"), ("H", "-0.15 0.21 -0.12 -0.40"), ("C", "0.15 -0.24 -0.03 -0.48")):
    compare(LV + "Table D.6 (c)", f"Rank correlations of {k}", p, [float(PC[c, k][f]) for c in ("primary", "development") for f in ("D_max_pp", "W_opp")], "reanalysis/four_way_swap/panel_c.csv")
big = {}
for r in table("reanalysis/four_way_swap/groups.csv"):
    if "erm" in r["tag"]:
        big.setdefault((r["cohort"], r["seed"]), []).append(float(r["inverse_share"]))
compare(LV + "Appendix D.2", "Share of the group with the largest inverse information (%), main and first runs", "38.3 40.6", [100 * st.mean(max(v) for (c, _), v in big.items() if c == k) for k in ("primary", "development")], "reanalysis/four_way_swap/groups.csv")
for v, name, printed in (("pooled_no_group", "All groups, no group columns", "9,398 0.199 0.016 0.035 0.096"), ("pooled_with_group", "All groups, with group columns", "9,398 0.199 0.001 -0.007 0.003"), ("selected_slice", "Selected group", "1,181 0.564 0.013 0.026 0.015")):
    compare(LV + "Table D.7", name, printed, [st.mean(part(v, k)) for k in ("n_rows", "base_rate", "heldout_loglik_gain_per_row", "delta_auprc", "delta_auroc")], "reanalysis/flip_prediction/paired_per_seed.csv")
for g, p in (("landbird/land", "1,122"), ("landbird/water", "805"), ("waterbird/land", "136"), ("waterbird/water", "299")):
    compare(LV + "Table D.3 (b)", f"{NAMES[g]}, images in the confident half", p, st.mean(out[s][g]["n_confident_correct_quantile"] for s in SEEDS), f"{RUNS}/erm_lam0_seed*/shift_results.json")
v = gen["visible_inpaint_fraction"]
compare(LV + "Appendix D.2", "Filled part of the visible area: average, 95th percentile, largest (%)", "4.13 8.45 20.37", [100 * v["mean"], 100 * v["p95"], 100 * v["max"]], "artifacts/prospective_v2/paired_generation.json")
compare(LV + "Appendix D.2", "The same average for the same and the opposite type (%)", "4.13 4.12", [100 * gen["visible_inpaint_by_arm"][k] for k in ("same", "opposite")], "artifacts/prospective_v2/paired_generation.json")
pairs = {(r["left"], r["right"], r["metric"]): r["paired_difference"]["values"] for r in agg["paired_comparisons"]}
for k, name, p in (("unweighted_fisher", "without p(1-p), with averages", "-0.034 -0.106 0.039"), ("centered_unweighted_fisher", "without p(1-p), without averages", "-0.071 -0.166 0.024")):
    m, h = student(pairs["erm_hidden_fisher", "erm_high_loss", k])
    compare(LV + "Table D.9 (b)", f"Found group minus high loss, {name}", p, [m, m - h, m + h], H)
gate = arm["erm_hidden_fisher"]["gate_stability"]
for name, p, x in (("Correlation between folds", "0.419 0.353 0.485", gate["score_correlation"]["values"]), ("Overlap between folds", "0.258 0.225 0.291", gate["top_overlap"]["values"]),
                   ("Effective number of test examples", "414 383 445", metric("erm_hidden_fisher", "effective_sample_size")), ("Share of the class", "0.083 0.077 0.089", metric("erm_hidden_fisher", "heldout_membership_mass"))):
    m, h = student(x)
    compare(LV + "Appendix D.4", name, p, [m, m - h, m + h], H)
J = [r["top_slice_jaccard"] for r in agg["selector_distinctness"]["per_seed"]]
compare(LV + "Appendix D.4", "Overlap with the group with a high loss, seeds 17, 18, 21 and average", "0.00222 0.00111 0 0.000666", [J[0], J[1], J[4], st.mean(J)], H)
S = [float(r["predictive_fisher_mean"]) for r in table("artifacts/hidden_slice_corrected_v2/sensitivity.csv") if r["selector"] == "high_loss"]
compare(LV + "Appendix D.4", "Group with a high loss, information for the three sizes, smallest and largest", "0.012 0.027", [min(S), max(S)], "artifacts/hidden_slice_corrected_v2/sensitivity.csv")
for k, g, name, p in (("erm_random_nuisance", "landbird/land", "Random direction, landbirds on land (%)", "94.4"), ("erm_high_loss", "landbird/water", "High loss, landbirds on water (%)", "58.4"), ("oracle_nuisance_probe", "landbird/land", "Classifier of the true backgrounds, landbirds on land (%)", "99.1")):
    compare(LV + "Appendix D.4", name, p, 100 * st.mean(arm[k]["composition"]["weighted_group_composition"][g]["values"]), H)
compare(LV + "Appendix D.4", "Classifier of the true backgrounds: information and loss", "0.003 0.000 0.009 0.004", student(metric("oracle_nuisance_probe", "predictive_fisher")) + student(metric("oracle_nuisance_probe", "slice_loss")), H)
E3 = (("erm_continuation", "Ordinary, continued", "76.3 0.7 57.3 1.3", "0.031 0.017 0.005 0.001", "97.0", None), ("loss_repair", "Lower the loss", "76.3 0.6 56.9 1.3", "0.023 0.017 0.005 0.002", "97.8", "3"), ("fisher_repair", "Raise the information", "76.3 0.7 57.3 1.3", "0.031 0.017 0.005 0.001", "97.0", "5"),
      ("combined_repair", "Both", "76.4 0.9 56.7 1.6", "0.031 0.017 0.005 0.001", "97.2", "4"), ("oracle_group_dro", "Group DRO, groups known", "80.0 0.3 64.8 0.9", "0.033 0.018 0.005 0.002", "95.9", None))
kept = {r["key"]: r["repair_no_op_seeds"] for r in table("artifacts/hidden_slice_corrected_v2/main_table.csv")}
for k, name, p, p2, p3, p4 in E3:
    compare(LV + "Table E.3", f"{name}, average accuracy and worst group (%)", p, student([100 * x for x in metric(k, "overall_accuracy")]) + student([100 * x for x in metric(k, "oracle_worst_group_accuracy")]), H)
    compare(LV + "Table E.3", f"{name}, loss and information of the group", p2, student(metric(k, "slice_loss")) + student(metric(k, "predictive_fisher")), H)
    compare(LV + "Table E.3", f"{name}, landbirds on land (%)", p3, 100 * st.mean(arm[k]["composition"]["weighted_group_composition"]["landbird/land"]["values"]), H)
    if p4:
        compare(LV + "Table E.3", f"{name}, seeds in which the original classifier was kept", p4, int(kept[k]), "artifacts/hidden_slice_corrected_v2/main_table.csv")
base = metric("erm_continuation", "oracle_worst_group_accuracy")
compare(LV + "Appendix E.3", "Change of the worst group by the three repairs (percentage points)", "-0.4 0.0 -0.6", [100 * st.mean(a - b for a, b in zip(metric(k, "oracle_worst_group_accuracy"), base)) for k in ("loss_repair", "fisher_repair", "combined_repair")], H)
pol = {r["key"]: r["metrics"] for r in load(G)["policies"]}
for k, name, p, p2 in (("matched_erm_lambda_0", "Original / no penalty", "75.5 74.3 76.6 55.7 53.3 58.2", "0.007 0.005 0.009"), ("fixed_0.03", "Always 0.03", "76.6 76.1 77.2 51.5 47.1 55.8", "0.007 0.004 0.010"),
                       ("group_free", "Lowest loss / without group labels", "77.5 76.5 78.6 43.1 33.1 53.1", "0.012 0.006 0.019"), ("group_supervised_val_comparator", "With group labels", "77.7 76.6 78.8 44.2 34.2 54.3", "0.011 0.005 0.018")):
    x, y, z = (pol[k][n] for n in ("test_accuracy", "test_worst_group_accuracy", "test_hidden_certificate"))
    compare(LV + "Table E.4", f"{name}, average accuracy and worst group with intervals (%)", p, [100 * a[b] for a in (x, y) for b in ("mean", "low", "high")], G)
    compare(LV + "Table E.4", f"{name}, information of the group", p2, [z[b] for b in ("mean", "low", "high")], G)
pairs2 = {(r["candidate_policy"], r["baseline_policy"], r["metric"]): r["difference_candidate_minus_baseline"]["values"] for r in load(G)["paired_comparisons"]}
m, h = student(pairs2["group_free", "matched_erm_lambda_0", "test_hidden_certificate"])
compare(LV + "Appendix E.3", "Without group labels, change of the information", "0.006 0.001 0.010", [m, m - h, m + h], G)
compare(LV + "Appendix E.3", "Strengths chosen for the seeds 22 to 26", "0.01 0.03 0.01 0.003 0.01", [choice[str(s)]["chosen_lambda"] for s in SEEDS], "artifacts/prospective_v2/frozen_selection.json")
compare(LV + "Appendix E.3", "Misclassified in front of the opposite type, with the penalty (%)", "57.7", st.mean(100 * next(g for g in pen[s]["by_group"] if g["slice"] == "waterbird/water")["flip_among_correct"] for s in SEEDS), src)
# audits: values in parentheses in Table B.1, certificates with the ridge, Table B.2
for name, p in (("CivilComments, known groups", "1.417 0.00133 0.00018"), ("Waterbirds, known groups", "0.178 0.00166 0.00071"), ("Training on fixed features", "0.192 0.00199 0.00062"), ("Training of all layers", "0.349 0.00300 0.00140")):
    R = [r for r in test if kind(r) == name]
    compare(LV + "Table B.1", f"{name}: lower value of the nuisance, upper value of the gap, difference of the certificates", p,
            [min(float(r["minimum_nuisance_eigenvalue_lcb"]) for r in R), max(float(r["maximum_ridge_to_exact_gap_ucb"]) for r in R), max(float(r["certificate_gap"]) for r in R)], W)
R = [r for r in test if kind(r) == "Waterbirds, known groups"]
compare(LV + "Appendix B.4", "Waterbirds, known groups: lower bound, certificate without and with the ridge", "0.1504 0.1639 0.1646", [st.mean(float(r[k]) for r in R) for k in ("conservative_lower_certificate", "exact_certificate", "ridge_certificate")], W)
R = [r for r in test if kind(r) == "CivilComments, known groups"]
compare(LV + "Appendix B.4", "CivilComments: average certificate with and without the ridge", "0.4993 0.4991", [st.mean(float(r[k]) for r in R) for k in ("ridge_certificate", "exact_certificate")], W)
for ridge, p in (("0.0001", "0.0001443 0.0001996"), ("0.001", "0.0014374 0.0019880"), ("0.01", "0.0138286 0.0191165")):
    R = [r for r in audits if r["split"] == "test" and r["model"].startswith("Frozen") and r["method"] != "diagnostic" and float(r["schur_ridge"]) == float(ridge)]
    compare(LV + "Appendix B.4", f"Largest gap and its upper value for the ridge {ridge}", p, [max(float(r["maximum_ridge_to_exact_gap"]) for r in R), max(float(r["maximum_ridge_to_exact_gap_ucb"]) for r in R)], W)
# Table B.2: newly trained models
Q = "artifacts/w2_audit/waterbirds_frozen_training.json"
fits = load(Q)["runs"]
three = ("fisher_glass_certificate", "exact_fisher_glass_certificate", "conservative_lower_certificate")
R = [r for r in fits if r["method"] == "fisher_glass" and r["lambda_fg"] == 0.03 and not r["selection"].startswith("selected")]
compare(LV + "Table B.2", "Fixed features, penalty 0.03: certificate with and without ridge, lower bound", "0.4002 0.3999 0.3663", [st.mean(r["test"][k] for r in R) for k in three], Q)
picked = []
for s in sorted({r["seed"] for r in fits}):
    C = [r for r in fits if r["seed"] == s and r["method"] == "group_dro_fisher_glass" and r["lambda_fg"] in (0.1, 0.3) and not r["selection"].startswith("selected")]
    best = max(r["val"]["worst_group_accuracy"] for r in C)
    picked.append(max((r for r in C if r["val"]["worst_group_accuracy"] >= best - 0.02), key=lambda r: r["val"]["fisher_glass_certificate"]))
compare(LV + "Table B.2", "Fixed features, Group DRO with a penalty of 0.1 or 0.3: the same three values", "0.6254 0.6252 0.5664", [st.mean(r["test"][k] for r in picked) for k in three], Q)
compare(LV + "Appendix B.4", "Penalties chosen for the seeds 17 to 21", "0.3 0.1 0.3 0.3 0.3", [r["lambda_fg"] for r in picked], Q)
R = [r for r in test if kind(r) == "Training of all layers" and r["method"] == "group_dro_fisher_glass" and float(r["lambda_fg"]) == 0.0001]
compare(LV + "Table B.2", "All layers, Group DRO with a penalty of 0.0001: the same three values", "0.5447 0.5442 0.4890", [st.mean(float(r[k]) for r in R) for k in ("ridge_certificate", "exact_certificate", "conservative_lower_certificate")], W)

# averages of the original runs
five = "Simulations with five seeds"
old(LV + "Table D.8 (a)", "Accuracy, accuracy at the fifth percentile (%)", "94.54 88.67", [100 * line(five, "Accuracy")[0], 100 * line(five, "Worst 5% accuracy")[0]])
old(LV + "Table D.8 (a)", "Loss-CVaR, exponent", "0.262 0.498 0.003", [line(five, "Loss-CVaR")[0]] + line(five, "Tail exponent beta"))
v = [line("Known groups in CivilComments", k) for k in ("Overall accuracy", "Worst-group accuracy", "Group loss-CVaR", "Fisher-Glass certificate")]
old(LV + "Table D.10", "CivilComments: accuracy, worst group, loss, certificate", "86.10 0.22 43.75 0.64 0.998 0.012 0.500 0.001", [100 * x for x in v[0] + v[1]] + v[2] + v[3])
v = [line("Known groups in Waterbirds", k)[0] for k in ("Overall accuracy", "Worst-group accuracy", "Group loss-CVaR", "Fisher-Glass certificate", "Inverse-loss p95")]
old(LV + "Table D.10", "Waterbirds: accuracy, worst group, loss, certificate, 95th percentile of the inverse", "77.11 56.54 1.741 0.165 5.90", [100 * v[0], 100 * v[1]] + v[2:])
for k, p in (("ERM", "4.86 0.02"), ("Group DRO", "4.10 0.06"), ("JTT", "4.13 0.01"), ("Loss-CVaR", "4.17 0.03"), ("Fisher-Glass", "2.46 0.04"), ("Group DRO + FG", "1.63 0.17")):
    old(LV + "Table E.1", f"{k}, 95th percentile of the inverse information", p, line("Training on fixed features", k)[8:10], known=k == "ERM")
for k, p in (("Group DRO", "85.4 53.2 0.925 0.259 3.68"), ("0.00005", "79.7 6.2 56.6 5.8 0.733 0.061 0.393 0.059 2.49 0.34"), ("0.0001", "79.5 10.2 57.7 8.3 0.733 0.110 0.502 0.166 2.10 0.58"), ("0.0003", "69.9 9.7 58.8 8.7 0.653 0.064 0.614 0.189 1.71 0.46"),
             ("0.001", "62.7 7.9 49.9 1.8 0.710 0.012 0.786 0.124 1.29 0.20"), ("0.003", "57.7 4.5 48.6 6.6 0.717 0.036 0.817 0.068 1.22 0.10"), ("0.01", "47.9 16.5 22.7 16.7 1.031 0.416 0.809 0.076 1.23 0.12")):
    v = line("Training of all layers", k)
    n = 2 if k == "Group DRO" else 4
    old(LV + "Table E.2", f"Penalty {k}: average and worst group (%), loss, certificate, 95th percentile", p, [100 * x for x in v[:n]] + v[n:])
for g, printed in (("0.25", ("4.05 0.0308 5.76 0.0411", "7.17 0.0366 7.63 0.0477", "8.88 0.0521 10.12 0.0590")), ("0.5", ("6.39 0.0205 4.36 0.0328", "5.61 0.0300 4.83 0.0446", "6.54 0.0417 8.57 0.0437")),
                   ("1", ("4.52 0.0317 3.27 0.0603", "6.85 0.0452 5.76 0.0581", "7.94 0.0606 7.01 0.0630")), ("1.5", ("7.48 0.0662 7.63 0.1018", "8.72 0.0826 9.81 0.1006", "9.97 0.1159 12.31 0.1137"))):
    for b, p in zip(("1%", "2%", "5%"), printed):
        a, c, d, e = line(f"Choice of examples, strength of the shift {g}", b)
        old(LV + "Table E.5 (a)", f"Shift {g}, {b}: worst group and certificate, product and loss alone", p, [100 * d, a, 100 * e, c])
body = text.split("## Choice of examples, other rules at full shift", 1)[1]
def other(b, name):
    l = next(l for l in body.splitlines() if l.startswith(f"| {b} | `{name}`"))
    a, c = [float(x) for x in l.split("|")[3:5]]
    return [100 * c, a]
for b, p in (("1%", "0.62 0.0045 5.45 0.0287 1.56 0.0012"), ("2%", "2.80 0.0098 6.54 0.0326 1.71 0.0073"), ("5%", "3.58 0.0340 6.07 0.0516 3.12 0.0230")):
    old(LV + "Table E.5 (b)", f"{b}: score alone, rank product, score times p(1-p)", p, other(b, "fg_tail_transverse_swap") + other(b, "fg_tail_rank_x_loss_rank_swap") + other(b, "fg_tail_x_uncertainty_swap"))

save("numbers.csv", ROWS)
runs = sum(r["from"] == "single runs" for r in ROWS)
near = sum(r["agrees"].startswith("differs") for r in ROWS)
print(f"{len(ROWS)} comparisons, {runs} with values from single runs and {len(ROWS) - runs} with averages: {len(ROWS) - len(BAD) - near} agree, {near} differ in the last digit (see tables/README.md), {len(BAD)} disagree")
for r in BAD:
    print("  differs:", r["place"], "|", r["what"], "| paper", r["paper"], "| calculated", r["calculated"])
raise SystemExit(1 if BAD else 0)
