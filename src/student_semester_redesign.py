"""
student_semester_redesign.py
============================================================================
Person-period (student-semester / landmark) reshaping for the census-scale
Peruvian dropout-prediction study.

WHY THIS EXISTS
---------------
The reviewer's central objection is that the one-row-per-student design uses
`n_semesters` = TOTAL accumulated enrolment (n_i), which is nearly the outcome
itself, so the model may be classifying already-observed trajectories rather
than predicting dropout early enough to intervene.

This module rebuilds the dataset as a genuine prospective early-warning
problem: for each student i and each landmark t (end of their t-th enrolled
semester), it emits ONE row whose features use only information available
through t (in particular the RUNNING count n_i^(t), bounded by t), and whose
label says whether the student drops out within a fixed horizon AFTER t.

    Primary target      : H = 2  (dropout within the next 2 semesters)
    Sensitivity target  : H = 1  (dropout the next semester)
    Robustness target   : cumulative (dropout at any point after t)

LABEL CONVENTION (state this verbatim in the paper to avoid off-by-one doubt)
----------------------------------------------------------------------------
Let e = max(S_i) be the last enrolled calendar semester of a confirmed
dropout, and let c = the calendar semester of landmark t. A dropout falls
"within horizon H of landmark t" iff  c <= e <= c + H - 1, i.e. the student's
final enrolment is at most H-1 semesters after the decision point:
    H = 1 -> e = c        (this is the terminal semester)
    H = 2 -> e in {c, c+1}

CENSORING FRONTIER (this is what resolves the reviewer's censoring concern)
----------------------------------------------------------------------------
A row (i, t) is LABEL-COMPLETE only if the horizon outcome is unambiguously
determined from observed data:
  * positive: confirmed dropout with e <= c+H-1 AND e+2 <= T*  (2-semester
    non-return rule observed);
  * negative: the student is observed enrolled at or beyond c+H
    (max(S_i) >= c+H) -> they did NOT drop out within the horizon;
  * otherwise (last enrolment falls inside the horizon window but the
    2-semester non-return cannot be confirmed before the census close) the
    row is LABEL-INCOMPLETE and is either dropped (default, complete-case) or
    down-weighted via IPCW (see compute_ipcw_weights).

Because still-active ("censored") students contribute VERIFIED NEGATIVE rows
at early landmarks, the training population now resembles the deployment
population (mostly active students) -- directly answering the reviewer's
point that in real deployment many students look like censored cases.

EXPECTED INPUT SCHEMA
---------------------
Three tidy tables keyed by an anonymised person id (GUID_PERSONA):

1) enrollments : long, one row per (student, enrolled semester)
     columns: [id_col, semester_col]
     semester_col is either an int calendar index 1..T* (2020-I=1 ... 2025-II=12)
     or a code like "2020-I" (use semester_code_to_index()).

2) graduations : one row per graduate
     columns: [id_col, grad_semester_col]  (calendar index or code; the
     semester in which the graduation record is dated)

3) covariates  : one row per student, the static admission-time predictors
     columns: [id_col] + STATIC_COVARIATES

OUTPUT
------
A person-period DataFrame with, per (student, landmark):
  id_col, cohort_year, landmark_t, calendar_semester,
  n_semesters_t, gap_t, <static covariates>,
  y_h1, y_h2, y_cum, complete_h1, complete_h2, complete_cum
Downstream: filter to complete_h2 == True and train on y_h2 (primary), etc.

This file is REFERENCE code: run it on the real administrative extract in
your own secure environment. The __main__ block runs it on synthetic data so
you can verify behaviour before wiring in the real tables.
============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class Config:
    id_col: str = "GUID_PERSONA"
    semester_col: str = "semester"
    grad_semester_col: str = "grad_semester"

    t_star: int = 12                 # census close: 2020-I=1 ... 2025-II=12
    horizons: tuple[int, ...] = (1, 2)   # H=1 sensitivity, H=2 primary
    confirm_semesters: int = 2       # two-semester non-return rule
    max_landmark: int = 8            # cap landmarks at student-semester 8

    holdout_cohort_year: int = 2020  # label-complete hold-out cohort

    # The static admission-time predictors carried unchanged across landmarks.
    static_covariates: tuple[str, ...] = (
        "ENTRY_AGE", "COVID_COHORT", "IS_PRIVATE", "LICENSED",
        "MACROREGION", "ACADEMIC_LEVEL", "FIELD_OF_STUDY",
    )


# ---------------------------------------------------------------------------
# Calendar helpers
# ---------------------------------------------------------------------------
_ROMAN = {"I": 1, "II": 2}


def semester_code_to_index(code, base_year: int = 2020) -> int:
    """Map '2020-I'->1, '2020-II'->2, ..., '2025-II'->12. Passes ints through."""
    if isinstance(code, (int, np.integer)):
        return int(code)
    year_str, half = str(code).split("-")
    return (int(year_str) - base_year) * 2 + _ROMAN[half.strip()]


def index_to_cohort_year(idx: int, base_year: int = 2020) -> int:
    """Calendar index -> entry year (1,2->2020; 3,4->2021; ...)."""
    return base_year + (int(idx) - 1) // 2


# ---------------------------------------------------------------------------
# Core: person-period expansion
# ---------------------------------------------------------------------------
def build_person_period(
    enrollments: pd.DataFrame,
    graduations: pd.DataFrame,
    covariates: pd.DataFrame,
    config: Config = Config(),
) -> pd.DataFrame:
    """Reshape one-row-per-(student,semester) into one-row-per-(student,landmark)."""
    cfg = config

    # 1) Normalise semester encodings to integer calendar indices.
    enr = enrollments[[cfg.id_col, cfg.semester_col]].copy()
    enr["sem_idx"] = enr[cfg.semester_col].map(semester_code_to_index)

    grad_map: dict = {}
    if graduations is not None and len(graduations):
        g = graduations[[cfg.id_col, cfg.grad_semester_col]].copy()
        g["grad_idx"] = g[cfg.grad_semester_col].map(semester_code_to_index)
        grad_map = dict(zip(g[cfg.id_col], g["grad_idx"]))

    cov = covariates.set_index(cfg.id_col)

    # 2) For each student, the sorted set of enrolled calendar semesters S_i.
    enrolled_sets = (
        enr.groupby(cfg.id_col)["sem_idx"]
        .apply(lambda s: np.array(sorted(set(s.tolist()))))
    )

    T = cfg.t_star
    conf = cfg.confirm_semesters
    horizons = tuple(sorted(cfg.horizons))

    rows: list[dict] = []

    for sid, S in enrolled_sets.items():
        if sid not in cov.index:
            continue  # no covariates -> cannot score
        entry = int(S[0])
        e = int(S[-1])                       # last enrolled calendar semester
        S_set = set(int(x) for x in S)
        grad_idx = grad_map.get(sid, None)
        is_graduate = grad_idx is not None

        # --- student-level fate (mirrors the paper's outcome rules) ----------
        # confirmed dropout: no graduation AND >=2 consecutive absent
        # semesters after the last enrolment, both observed before T*.
        is_dropout = (
            (not is_graduate)
            and (e + conf <= T)
            and all((e + k) not in S_set for k in range(1, conf + 1))
        )
        # else: censored / still active (fate unknown beyond observation).

        static = {k: cov.at[sid, k] for k in cfg.static_covariates
                  if k in cov.columns}
        cohort_year = index_to_cohort_year(entry)

        # --- one landmark per enrolled semester up to the terminal point -----
        # risk set = enrolled that term; a student leaves the risk set once
        # they drop out or graduate, so we only iterate enrolled semesters <= e.
        for c in S:
            c = int(c)
            t = c - entry + 1                 # student-time landmark index
            if t > cfg.max_landmark:
                break
            if is_graduate and c > grad_idx:
                break                         # no rows after graduation

            # time-varying features available strictly through c
            in_window = [s for s in S_set if s <= c]
            n_t = len(in_window)              # running count n_i^(t) (<= t)
            span = max(in_window) - min(in_window) + 1
            gap_t = int(span > n_t)           # a prior stop-out-with-return

            row = {
                cfg.id_col: sid,
                "cohort_year": cohort_year,
                "landmark_t": t,
                "calendar_semester": c,
                "n_semesters_t": n_t,
                "gap_t": gap_t,
                **static,
            }

            # --- labels + completeness per horizon ---------------------------
            for H in horizons:
                if is_dropout:
                    # fate known; always label-complete (e+conf <= T holds)
                    y = int(e <= c + H - 1)
                    complete = True
                elif is_graduate:
                    y = 0
                    complete = True
                else:  # censored / still active
                    if e >= c + H:
                        y, complete = 0, True        # verified negative
                    else:
                        y, complete = np.nan, False   # horizon in unobserved tail
                row[f"y_h{H}"] = y
                row[f"complete_h{H}"] = complete

            # --- cumulative (robustness) label -------------------------------
            if is_dropout:
                row["y_cum"], row["complete_cum"] = 1, True
            elif is_graduate:
                row["y_cum"], row["complete_cum"] = 0, True
            else:
                row["y_cum"], row["complete_cum"] = np.nan, False

            rows.append(row)

    pp = pd.DataFrame(rows)
    # Tidy dtypes for the label / completeness columns.
    for H in horizons:
        pp[f"complete_h{H}"] = pp[f"complete_h{H}"].astype(bool)
    pp["complete_cum"] = pp["complete_cum"].astype(bool)
    return pp


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def summarize(pp: pd.DataFrame, config: Config = Config()) -> None:
    """Print sanity-check diagnostics for the person-period dataset."""
    n_students = pp[config.id_col].nunique()
    print(f"Person-period rows : {len(pp):,}")
    print(f"Unique students    : {n_students:,}")
    print(f"Rows per student   : {len(pp) / max(n_students, 1):.2f}")
    print()
    for H in sorted(config.horizons):
        m = pp[f"complete_h{H}"]
        pos = pp.loc[m, f"y_h{H}"].mean()
        print(f"H={H}: complete rows = {m.sum():,} "
              f"({m.mean():.1%}) | positive rate = {pos:.3f}")
    mc = pp["complete_cum"]
    print(f"cum: complete rows = {mc.sum():,} "
          f"({mc.mean():.1%}) | positive rate = {pp.loc[mc,'y_cum'].mean():.3f}")
    print()
    print("Positive rate for H=2 by landmark (complete rows only):")
    sub = pp[pp["complete_h2"]]
    tbl = sub.groupby("landmark_t")["y_h2"].agg(["mean", "size"])
    tbl.columns = ["pos_rate", "n"]
    print(tbl.to_string(float_format=lambda x: f"{x:.3f}"))
    print()
    print("Rows dropped by censoring frontier (H=2), by cohort:")
    drop = pp[~pp["complete_h2"]].groupby("cohort_year").size()
    keep = pp[pp["complete_h2"]].groupby("cohort_year").size()
    frontier = pd.DataFrame({"kept": keep, "dropped": drop}).fillna(0).astype(int)
    frontier["drop_pct"] = frontier["dropped"] / (
        frontier["kept"] + frontier["dropped"])
    print(frontier.to_string(float_format=lambda x: f"{x:.1%}"))


# ---------------------------------------------------------------------------
# Splits: preserve student-level 2020 hold-out; group-aware CV on development
# ---------------------------------------------------------------------------
def make_splits(
    pp: pd.DataFrame,
    target_horizon: int = 2,
    n_folds: int = 5,
    config: Config = Config(),
    random_state: int = 42,
):
    """Return (dev_df, holdout_df, fold_iterator).

    - Only label-complete rows for the chosen target are kept.
    - The 2020 entry cohort is held out ENTIRELY at the student level.
    - CV folds on the development set are GroupKFold by student id, so every
      row of a student stays in one fold (no row-level leakage).
    """
    from sklearn.model_selection import GroupKFold

    complete_col = f"complete_h{target_horizon}" if target_horizon in config.horizons \
        else "complete_cum"
    data = pp[pp[complete_col]].copy()

    is_holdout = data["cohort_year"] == config.holdout_cohort_year
    holdout_df = data[is_holdout].reset_index(drop=True)
    dev_df = data[~is_holdout].reset_index(drop=True)

    # GroupKFold.split signature is split(X, y=None, groups=...)
    def _fold_iterator() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        gkf = GroupKFold(n_splits=n_folds)
        groups = dev_df[config.id_col].values
        for tr, va in gkf.split(dev_df, groups=groups):
            yield tr, va

    return dev_df, holdout_df, _fold_iterator


# ---------------------------------------------------------------------------
# Optional IPCW weights (Kaplan-Meier of the censoring distribution)
# ---------------------------------------------------------------------------
def compute_ipcw_weights(
    pp: pd.DataFrame,
    target_horizon: int = 2,
    config: Config = Config(),
) -> pd.Series:
    """Inverse-probability-of-censoring weights for label-complete rows.

    Baseline (marginal) KM estimate of remaining uncensored as a function of
    student-time landmark t. Swap in a covariate-dependent censoring model
    (e.g. Cox on the censoring hazard) for a more refined adjustment; the
    interface returns one weight per row, aligned to pp.index.

    Rows that are not label-complete for the target receive weight 0.
    """
    complete_col = f"complete_h{target_horizon}" if target_horizon in config.horizons \
        else "complete_cum"
    w = pd.Series(0.0, index=pp.index)

    # Per landmark, P(label-complete) approximates P(uncensored at horizon).
    p_uncensored = (
        pp.groupby("landmark_t")[complete_col].mean().clip(lower=1e-3)
    )
    complete_mask = pp[complete_col].values
    lm = pp["landmark_t"].values
    w_vals = np.where(complete_mask, 1.0 / p_uncensored.reindex(lm).values, 0.0)
    return pd.Series(w_vals, index=pp.index)


# ---------------------------------------------------------------------------
# Synthetic data for testing (NOT for analysis) + demo
# ---------------------------------------------------------------------------
def _generate_synthetic(n_students: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    enr_rows, grad_rows, cov_rows = [], [], []
    for sid in range(n_students):
        entry = int(rng.integers(1, 11))          # entry 2020-I .. 2024-II
        max_dur = 12 - entry + 1
        # realised persistence: heavier tails so we get dropouts at all stages
        dur = int(min(max_dur, 1 + rng.geometric(0.28)))
        sems = list(range(entry, entry + dur))
        # occasional internal gap-with-return
        if dur >= 4 and rng.random() < 0.15:
            sems.remove(sems[len(sems) // 2])
        for s in sems:
            enr_rows.append({"GUID_PERSONA": sid, "semester": s})
        # fate
        fate = rng.random()
        last = sems[-1]
        if fate < 0.35 and last <= 12:            # graduate
            grad_rows.append({"GUID_PERSONA": sid, "grad_semester": last})
        # else dropout or censored decided by the labelling logic itself
        cov_rows.append({
            "GUID_PERSONA": sid,
            "ENTRY_AGE": float(rng.normal(21, 4)),
            "COVID_COHORT": int(entry <= 4),
            "IS_PRIVATE": int(rng.random() < 0.75),
            "LICENSED": int(rng.random() < 0.93),
            "MACROREGION": int(rng.integers(0, 5)),
            "ACADEMIC_LEVEL": int(rng.integers(0, 3)),
            "FIELD_OF_STUDY": int(rng.integers(0, 5)),
        })
    return (pd.DataFrame(enr_rows), pd.DataFrame(grad_rows),
            pd.DataFrame(cov_rows))


if __name__ == "__main__":
    cfg = Config()
    enrollments, graduations, covariates = _generate_synthetic()

    pp = build_person_period(enrollments, graduations, covariates, cfg)
    print("=" * 70)
    print("PERSON-PERIOD DATASET (synthetic demo)")
    print("=" * 70)
    summarize(pp, cfg)

    print()
    print("=" * 70)
    print("SPLITS (target = H2)")
    print("=" * 70)
    dev, hold, folds = make_splits(pp, target_horizon=2, config=cfg)
    print(f"dev rows     : {len(dev):,}  ({dev[cfg.id_col].nunique():,} students)")
    print(f"holdout rows : {len(hold):,}  ({hold[cfg.id_col].nunique():,} students, "
          f"cohort {cfg.holdout_cohort_year})")
    for k, (tr, va) in enumerate(folds(), 1):
        tr_ids = set(dev.iloc[tr][cfg.id_col])
        va_ids = set(dev.iloc[va][cfg.id_col])
        leak = tr_ids & va_ids
        print(f"  fold {k}: train={len(tr):,} val={len(va):,} "
              f"| student overlap = {len(leak)} (must be 0)")

    print()
    w = compute_ipcw_weights(pp, target_horizon=2, config=cfg)
    print(f"IPCW weights: nonzero={int((w > 0).sum()):,} "
          f"mean(nonzero)={w[w > 0].mean():.3f}")
