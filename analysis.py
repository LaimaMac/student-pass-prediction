"""Predicting pass/fail on the UCI Student Performance (Portuguese) dataset.
Run: python analysis.py   (expects student-por.csv, ';'-separated, in this folder)
"""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score, accuracy_score,
                             confusion_matrix, recall_score, precision_score)

SEED = 42
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 200})
res = {}

# ---------- load ----------
df = pd.read_csv("student-por.csv", sep=";")
res["n_rows"], res["n_cols"] = df.shape
res["n_missing"] = int(df.isna().sum().sum())
res["n_duplicates"] = int(df.duplicated().sum())
df["pass"] = (df["G3"] >= 10).astype(int)          # target
res["pass_rate"] = float(df["pass"].mean())
res["n_fail"] = int((df["pass"] == 0).sum())

# ---------- Figure 1: EDA ----------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
df.groupby("failures")["pass"].agg(["mean", "size"]).plot(
    y="mean", kind="bar", ax=ax[0], legend=False, color="#4c72b0")
for i, (m, n) in enumerate(df.groupby("failures")["pass"].agg(["mean", "size"]).values):
    ax[0].text(i, m + .02, f"n={int(n)}", ha="center", fontsize=6)
ax[0].set(title="Pass rate by past failures", xlabel="past class failures", ylabel="pass rate", ylim=(0, 1.1))
ax[0].tick_params(axis="x", rotation=0)
df.groupby("studytime")["pass"].mean().plot(kind="bar", ax=ax[1], color="#55a868")
ax[1].set(title="Pass rate by weekly study time", xlabel="study time (1=<2h ... 4=>10h)", ylim=(0, 1.1), ylabel="")
ax[1].tick_params(axis="x", rotation=0)
ax[2].hist([df.loc[df["pass"] == 1, "absences"], df.loc[df["pass"] == 0, "absences"]],
           bins=range(0, 33, 4), label=["pass", "fail"], color=["#55a868", "#c44e52"], density=True)
ax[2].set(title="Absences (capped at 32)", xlabel="absences", ylabel="density"); ax[2].legend(fontsize=6)
plt.tight_layout(); plt.savefig("fig1_eda.pdf"); plt.close()

# ---------- preprocessing ----------
y = df["pass"]
X = df.drop(columns=["G1", "G2", "G3", "pass"])       # drop earlier grades -> no near-leakage
cat_cols = X.select_dtypes("object").columns.tolist()
res["n_cat"], res["n_num"] = len(cat_cols), X.shape[1] - len(cat_cols)
X = pd.get_dummies(X, columns=cat_cols, drop_first=True).astype(float)  # one-hot (binary -> 1 column)
res["n_features_after"] = X.shape[1]

# ---------- split ----------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
res["n_train"], res["n_test"] = len(Xtr), len(Xte)
res["test_fail"] = int((yte == 0).sum())

# ---------- tuning (CV on train only) ----------
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
scoring = "balanced_accuracy"
depths = list(range(1, 13))
gs_t = GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                    {"max_depth": depths, "min_samples_leaf": [1, 5, 10, 20]},
                    scoring=scoring, cv=cv).fit(Xtr, ytr)
gs_f = GridSearchCV(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                           random_state=SEED, n_jobs=-1),
                    {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5, 10],
                     "max_features": ["sqrt", 0.3]},
                    scoring=scoring, cv=cv).fit(Xtr, ytr)
res["tree_params"], res["tree_cv"] = gs_t.best_params_, float(gs_t.best_score_)
res["rf_params"], res["rf_cv"] = {k: (None if v is None else v) for k, v in gs_f.best_params_.items()}, float(gs_f.best_score_)

# CV curve vs depth (min_samples_leaf at best value) for figure
cvres = pd.DataFrame(gs_t.cv_results_)
curve = cvres[cvres.param_min_samples_leaf == gs_t.best_params_["min_samples_leaf"]].sort_values("param_max_depth")
# training score for the same grid
tr_scores = []
for d in depths:
    m = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, max_depth=d,
                               min_samples_leaf=gs_t.best_params_["min_samples_leaf"]).fit(Xtr, ytr)
    tr_scores.append(balanced_accuracy_score(ytr, m.predict(Xtr)))

# ---------- evaluate once on test ----------
models = {"Majority class": DummyClassifier(strategy="most_frequent").fit(Xtr, ytr),
          "Decision tree": gs_t.best_estimator_, "Random forest": gs_f.best_estimator_}
rows, preds = [], {}
for name, m in models.items():
    p = m.predict(Xte); preds[name] = p
    rows.append({"Model": name, "Accuracy": accuracy_score(yte, p),
                 "Bal. acc.": balanced_accuracy_score(yte, p),
                 "F1 (fail)": f1_score(yte, p, pos_label=0, zero_division=0),
                 "Recall (fail)": recall_score(yte, p, pos_label=0, zero_division=0),
                 "Prec. (fail)": precision_score(yte, p, pos_label=0, zero_division=0)})
tab = pd.DataFrame(rows).round(3); tab.to_csv("results_table.csv", index=False)
res["table"] = tab.to_dict("records")

# bootstrap CI for balanced accuracy difference (RF - tree) on test set
rng = np.random.default_rng(SEED); yt = yte.values; diffs = []
for _ in range(2000):
    i = rng.integers(0, len(yt), len(yt))
    if len(set(yt[i])) < 2: continue
    diffs.append(balanced_accuracy_score(yt[i], preds["Random forest"][i]) -
                 balanced_accuracy_score(yt[i], preds["Decision tree"][i]))
res["bootstrap_diff_ci"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
res["bootstrap_diff_mean"] = float(np.mean(diffs))

# repeated-split robustness (20 random stratified splits, tuned params fixed)
bt, bf = [], []
for s in range(20):
    a, b, c, d = train_test_split(X, y, test_size=.2, stratify=y, random_state=100 + s)
    bt.append(balanced_accuracy_score(d, DecisionTreeClassifier(class_weight="balanced", random_state=SEED, **gs_t.best_params_).fit(a, c).predict(b)))
    bf.append(balanced_accuracy_score(d, RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1, **gs_f.best_params_).fit(a, c).predict(b)))
res["rep_tree"] = [float(np.mean(bt)), float(np.std(bt))]
res["rep_rf"] = [float(np.mean(bf)), float(np.std(bf))]

# ---------- Figure 2: tuning curve + confusion matrices ----------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
ax[0].plot(depths, tr_scores, "o-", ms=3, label="train", color="#c44e52")
ax[0].errorbar(depths, curve["mean_test_score"], curve["std_test_score"], fmt="o-", ms=3,
               capsize=2, label="5-fold CV", color="#4c72b0")
ax[0].axvline(gs_t.best_params_["max_depth"], ls=":", c="gray")
ax[0].set(title="Tree: balanced acc. vs. depth", xlabel="max depth", ylabel="balanced accuracy"); ax[0].legend(fontsize=6)
for a, name in zip(ax[1:], ["Decision tree", "Random forest"]):
    cm = confusion_matrix(yte, preds[name], labels=[0, 1])
    a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    a.set(title=f"{name} (test)", xticks=[0, 1], yticks=[0, 1], xticklabels=["fail", "pass"], yticklabels=["fail", "pass"],
          xlabel="predicted", ylabel="true")
plt.tight_layout(); plt.savefig("fig2_eval.pdf"); plt.close()

# ---------- Figure 3: tree + importances ----------
tree = gs_t.best_estimator_
res["tree_depth_used"], res["tree_leaves"] = int(tree.get_depth()), int(tree.get_n_leaves())
fig = plt.figure(figsize=(7.2, 3.0))
a1 = fig.add_axes([0.0, 0.0, 0.62, 1.0])
shallow = DecisionTreeClassifier(class_weight="balanced", random_state=SEED, max_depth=3,
                                 min_samples_leaf=gs_t.best_params_["min_samples_leaf"]).fit(Xtr, ytr)
plot_tree(shallow, feature_names=X.columns, class_names=["fail", "pass"], filled=True, impurity=False,
          proportion=False, fontsize=5, ax=a1, rounded=True)
a1.set_title("Decision tree truncated at depth 3 (illustration)", fontsize=7)
a2 = fig.add_axes([0.80, 0.14, 0.19, 0.78])
imp = pd.Series(gs_f.best_estimator_.feature_importances_, index=X.columns).sort_values(ascending=False)
top = imp.head(10)[::-1]
a2.barh(top.index, top.values, color="#4c72b0"); a2.tick_params(labelsize=5.5)
a2.set_title("RF top-10 importances", fontsize=7)
plt.savefig("fig3_tree_importance.pdf"); plt.close()
res["rf_top10"] = {k: round(float(v), 3) for k, v in imp.head(10).items()}
timp = pd.Series(tree.feature_importances_, index=X.columns).sort_values(ascending=False)
res["tree_top5"] = {k: round(float(v), 3) for k, v in timp.head(5).items()}
res["shallow_tree_rules"] = None

# ---------- subgroup check (random forest & tree) on test set ----------
sub = {}
for attr, col in [("sex", "sex_M"), ("address", "address_U"), ("school", "school_MS")]:
    for name in ["Decision tree", "Random forest"]:
        for g in [0, 1]:
            mask = (Xte[col] == g).values
            yt_, p_ = yte.values[mask], preds[name][mask]
            sub[f"{attr}={g}|{name}"] = {"n": int(mask.sum()), "n_fail": int((yt_ == 0).sum()),
                "recall_fail": float(recall_score(yt_, p_, pos_label=0, zero_division=0)),
                "flag_rate": float((p_ == 0).mean()), "true_fail_rate": float((yt_ == 0).mean())}
res["subgroups"] = sub
# base-rate difference in full data
res["fail_rate_sex"] = df.groupby("sex")["pass"].apply(lambda s: 1 - s.mean()).round(3).to_dict()
res["fail_rate_school"] = df.groupby("school")["pass"].apply(lambda s: 1 - s.mean()).round(3).to_dict()
res["fail_rate_address"] = df.groupby("address")["pass"].apply(lambda s: 1 - s.mean()).round(3).to_dict()
res["fail_rate_failures"] = df.groupby("failures")["pass"].apply(lambda s: 1 - s.mean()).round(3).to_dict()
res["corr_pass_failures"] = float(df[["pass", "failures"]].corr().iloc[0, 1])

json.dump(res, open("results.json", "w"), indent=1, default=str)
print(tab.to_string(index=False))
print(json.dumps({k: v for k, v in res.items() if k not in ("table", "subgroups")}, indent=1, default=str))
for k, v in sub.items(): print(k, v)
