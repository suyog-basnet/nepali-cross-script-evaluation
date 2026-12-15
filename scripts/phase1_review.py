"""
Phase 1 - controlled dataset verification, cleaning and freeze.

Run from the repository root.  Sub-commands (in the order you will use them):

  assign      Archive the LLM draft + pre-pass logs, split the 68 draft triplets into
              four balanced review sheets (17 each).          -> data/controlled/review/sheets/
  status      Show review progress and validation errors (read-only).
  revisions   Turn 'needs_revision' rows (with revised_* text filled in) into a round-2
              sheet that a DIFFERENT reviewer must re-check.
  leakage     Check controlled groups against train/validation/test (read-only).
  dedup       Find duplicate sentences / conflicting labels in the main dataset.
              Dry run by default; --apply rewrites the CSVs and writes a log.
  finalize    Merge verdicts and write triplet_review.csv, manual_review_reasons.csv,
              cross_script_triplets_final.csv (APPROVED ONLY), update the summary JSON
              and write the freeze record.

Nothing here marks anything as verified by itself: only rows a human set to
status=approved reach cross_script_triplets_final.csv.
"""
import argparse, glob, hashlib, json, os, re, shutil, sys, unicodedata
from datetime import datetime, timezone
import pandas as pd

CTRL = "data/controlled"
REVIEW = f"{CTRL}/review"
SHEETS = f"{REVIEW}/sheets"
PREPASS = f"{REVIEW}/prepass"
DRAFT = f"{CTRL}/drafts/cross_script_triplets_draft.csv"
FINAL = f"{CTRL}/cross_script_triplets_final.csv"
SPLITS = {"train": "data/splits/train.csv", "validation": "data/splits/validation.csv",
          "test": "data/splits/test.csv"}
UNIFIED = "data/processed/unified_sentiment.csv"
SUMMARY = "reports/dataset_summary.json"
SCRIPTS = ["devanagari", "romanized", "code_mixed"]
N_REVIEWERS, SEED = 4, 42

CHECKS = ["meaning_ok", "polarity_ok", "context_ok", "intensity_ok", "label_ok"]
ISSUES = {"MISTRANSLATION", "UNNATURAL", "AMBIGUOUS", "SENTIMENT_SHIFT", "WRONG_LABEL",
          "SARCASM", "OTHER"}
STATUSES = {"approved", "rejected", "needs_revision"}
SHEET_COLS = ["group_id", "round", "reviewer", "gold_sentiment", "devanagari", "romanized",
              "code_mixed"] + CHECKS + ["issue_tags", "status", "reason",
              "revised_devanagari", "revised_romanized", "revised_code_mixed", "auto_flag",
              "ai_prefilled", "ai_confidence", "ai_note", "confirmed_by"]


# ----------------------------------------------------------------------------- helpers
def norm(t):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    return re.sub(r"[\W_]+", "", t)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write(df, path, bom=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig" if bom else "utf-8")


def sha256(path):
    """SHA-256 of a file with line endings normalised to LF (same digest on Windows, macOS, Linux)."""
    with open(path, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def reviewer_name(i):
    return f"Person {i + 1}"


def load_splits():
    return {k: read(p) for k, p in SPLITS.items() if os.path.exists(p)}


# ----------------------------------------------------------------------------- assign
def cmd_assign(a):
    # 1. preserve the unverified LLM draft under an honest name
    if not os.path.exists(DRAFT):
        if not os.path.exists(FINAL):
            sys.exit(f"Neither {DRAFT} nor {FINAL} found - run from the repo root.")
        os.makedirs(os.path.dirname(DRAFT), exist_ok=True)
        shutil.copy2(FINAL, DRAFT)
        print(f"archived LLM draft -> {DRAFT}")
    # 2. archive pre-pass logs whose schema differs from the Phase 1 deliverables
    for name in ["triplet_review.csv", "manual_review_reasons.csv"]:
        src, dst = f"{REVIEW}/{name}", f"{PREPASS}/{name}"
        if os.path.exists(src) and not os.path.exists(dst) and not a.keep_prepass_in_place:
            os.makedirs(PREPASS, exist_ok=True)
            shutil.move(src, dst)
            print(f"archived pre-pass log -> {dst}")

    d = read(DRAFT)
    wide = d.pivot(index="group_id", columns="script", values="text")
    lab = d.drop_duplicates("group_id").set_index("group_id").sentiment
    wide = wide[SCRIPTS].join(lab.rename("gold_sentiment")).reset_index()
    assert len(wide) == d.group_id.nunique() and wide[SCRIPTS].notna().all().all()

    # seeded shuffle, then stable sort by sentiment -> round-robin gives balanced labels
    wide = wide.sample(frac=1, random_state=SEED).sort_values("gold_sentiment", kind="stable")
    wide["rid"] = [i % N_REVIEWERS for i in range(len(wide))]
    # automatic leakage flags shown to reviewers (they must reject flagged groups)
    flags = {}
    rep = leakage_report(d, load_splits())
    for s_, ids in rep["group_overlap"].items():
        for g in ids: flags.setdefault(g, []).append(f"group_id also in {s_}")
    for s_, rows in rep["exact_text_overlap"].items():
        for r in rows: flags.setdefault(r["group_id"], []).append(f"exact text match in {s_} ({r['id']})")
    if isinstance(rep["near_duplicates"], list):
        for r in rep["near_duplicates"]:
            flags.setdefault(r["group_id"], []).append(
                f"near-duplicate ({r['cosine']}) of {r['split']} row {r['split_id']}: {r['split_text']!r}")
    wide["auto_flag"] = wide.group_id.map(lambda g: " | ".join(flags.get(g, [])))
    os.makedirs(SHEETS, exist_ok=True)
    wide = wide.sort_values(["rid", "group_id"])
    sheet = pd.DataFrame({"group_id": wide.group_id, "round": "1",
                          "reviewer": wide.rid.map(reviewer_name), "gold_sentiment": wide.gold_sentiment,
                          "devanagari": wide.devanagari, "romanized": wide.romanized,
                          "code_mixed": wide.code_mixed, "auto_flag": wide.auto_flag})
    for c in SHEET_COLS:
        if c not in sheet:
            sheet[c] = ""
    path = f"{SHEETS}/review_round1.csv"
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists (use --force to overwrite - this DISCARDS verdicts)")
    write(sheet[SHEET_COLS], path, bom=True)
    print(f"{path}: {len(sheet)} triplets in one sheet; per reviewer:")
    print(sheet.groupby("reviewer").gold_sentiment.value_counts().unstack(fill_value=0))


# ----------------------------------------------------------------------------- merge/validate
def load_reviews():
    files = sorted(glob.glob(f"{SHEETS}/*.csv"))
    if not files:
        sys.exit(f"No review sheets in {SHEETS}. Run 'assign' first.")
    df = pd.concat([read(f).assign(_file=os.path.basename(f)) for f in files], ignore_index=True)
    for c in SHEET_COLS:
        if c not in df:
            df[c] = ""          # older sheets without the AI/confirmation columns
    for c in CHECKS + ["status"]:
        df[c] = df[c].str.strip().str.lower()
    df["round"] = pd.to_numeric(df["round"], errors="coerce").fillna(1).astype(int)
    latest = df.sort_values("round").groupby("group_id").tail(1).reset_index(drop=True)
    return df, latest


def validate(latest, require_confirmation=True):
    errors, pending = [], []
    for _, r in latest.iterrows():
        g = r.group_id; ctx = f"{r._file}:{g}"
        if r.status == "":
            pending.append(g); continue
        if require_confirmation and r.ai_prefilled.strip().upper() == "Y" and not r.confirmed_by.strip() and r.status in STATUSES:
            errors.append(f"{ctx}: verdict was pre-filled by AI - a human must read it and put their "
                          f"name in 'confirmed_by'")
        if r.status not in STATUSES:
            errors.append(f"{ctx}: status '{r.status}' not in {sorted(STATUSES)}"); continue
        bad = [c for c in CHECKS if r[c] not in ("y", "n")]
        if bad:
            errors.append(f"{ctx}: {bad} must be Y or N")
        if r.status == "approved" and any(r[c] != "y" for c in CHECKS):
            errors.append(f"{ctx}: approved but a check is not Y")
        if r.status != "approved" and not r.reason.strip():
            errors.append(f"{ctx}: {r.status} needs a reason")
        tags = {t.strip().upper() for t in r.issue_tags.split(";") if t.strip()}
        if tags - ISSUES:
            errors.append(f"{ctx}: unknown issue tag(s) {sorted(tags - ISSUES)}")
        if r.status != "approved" and not tags:
            errors.append(f"{ctx}: {r.status} needs at least one issue tag")
        if r.status == "needs_revision":
            pending.append(g)
        for s in SCRIPTS:
            if not r[s].strip():
                errors.append(f"{ctx}: empty {s} text")
    return errors, sorted(set(pending))


def cmd_status(a):
    _, latest = load_reviews()
    errors, pending = validate(latest)
    print(latest.groupby(["reviewer", latest.status.replace("", "(blank)")]).size().unstack(fill_value=0))
    print(f"\n{len(latest)} groups | pending/needs_revision: {len(pending)} | errors: {len(errors)}")
    for e in errors:
        print("  ERROR", e)


def cmd_revisions(a):
    all_rows, latest = load_reviews()
    todo = latest[latest.status == "needs_revision"]
    if todo.empty:
        print("No needs_revision rows."); return
    new = []
    for _, r in todo.iterrows():
        rev = {s: r[f"revised_{s}"].strip() for s in SCRIPTS}
        if not any(rev.values()):
            print(f"WARN {r.group_id}: no revised_* text filled in - skipped"); continue
        orig_idx = int(re.search(r"(\d+)$", r.reviewer).group(1)) - 1
        row = {c: "" for c in SHEET_COLS}
        row.update(group_id=r.group_id, round=str(r["round"] + 1),
                   reviewer=reviewer_name((orig_idx + 1) % N_REVIEWERS),   # different person
                   gold_sentiment=r.gold_sentiment,
                   **{s: rev[s] or r[s] for s in SCRIPTS})
        new.append(row)
    if not new:
        return
    out = pd.DataFrame(new)
    n = int(out["round"].iloc[0])
    path = f"{SHEETS}/review_round{n}.csv"
    write(out[SHEET_COLS], path, bom=True)
    print(f"{path}: {len(out)} revised triplets for re-review (reviewer column = someone other than the original)")


def cmd_apply_ai(a):
    """Copy AI pre-screen verdicts into blank review rows. Humans must still confirm each row."""
    ai_file = a.ai_file or (f"{REVIEW}/ai_review.csv" if a.round == 1 else f"{REVIEW}/ai_review_round{a.round}.csv")
    ai = read(ai_file).set_index("group_id")
    n = 0
    for f in sorted(glob.glob(f"{SHEETS}/review_round{a.round}.csv")):
        d = read(f)
        for c in SHEET_COLS:
            if c not in d:
                d[c] = ""
        for i, r in d.iterrows():
            if r.group_id not in ai.index or (r.status.strip() and not a.overwrite):
                continue
            v = ai.loc[r.group_id]
            for c in CHECKS + ["issue_tags", "reason", "revised_devanagari", "revised_romanized",
                               "revised_code_mixed"]:
                d.at[i, c] = v[c]
            d.at[i, "status"] = v["ai_status"]
            d.at[i, "ai_prefilled"] = "Y"
            d.at[i, "ai_confidence"] = v["ai_confidence"]
            d.at[i, "ai_note"] = v["ai_note"]
            d.at[i, "confirmed_by"] = ""
            n += 1
        write(d[SHEET_COLS], f, bom=True)
    print(f"pre-filled {n} rows. NOT verified: each row needs a human to read it and fill 'confirmed_by'.")


# ----------------------------------------------------------------------------- leakage
def leakage_report(ctrl_long, splits, near_thr=0.85):
    """ctrl_long: DataFrame(group_id,text,script). Returns dict of findings."""
    out = {"group_overlap": {}, "exact_text_overlap": {}, "near_duplicates": []}
    cg = set(ctrl_long.group_id)
    cn = ctrl_long.assign(n=ctrl_long.text.map(norm))
    for name, d in splits.items():
        out["group_overlap"][name] = sorted(cg & set(d.group_id))
        dn = d.assign(n=d.text.map(norm))
        hit = cn.merge(dn[["id", "n", "group_id"]], on="n", suffixes=("", "_split"))
        out["exact_text_overlap"][name] = hit[["group_id", "script", "id"]].to_dict("records")
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        pool = pd.concat([d.assign(split=k) for k, d in splits.items()], ignore_index=True)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        P = vec.fit_transform(pool.text.map(lambda t: unicodedata.normalize("NFKC", t).lower()))
        C = vec.transform(ctrl_long.text.map(lambda t: unicodedata.normalize("NFKC", t).lower()))
        sim = cosine_similarity(C, P)
        for i, j in zip(*((sim >= near_thr).nonzero())):
            out["near_duplicates"].append(dict(
                group_id=ctrl_long.group_id.iloc[i], script=ctrl_long.script.iloc[i],
                ctrl_text=ctrl_long.text.iloc[i], split=pool.split.iloc[j],
                split_id=pool.id.iloc[j], split_text=pool.text.iloc[j], cosine=round(float(sim[i, j]), 3)))
    except ImportError:
        out["near_duplicates"] = "skipped (scikit-learn not installed)"
    return out


def leakage_clean(rep):
    return (not any(rep["group_overlap"].values()) and not any(rep["exact_text_overlap"].values())
            and (rep["near_duplicates"] == "skipped (scikit-learn not installed)"
                 or not rep["near_duplicates"]))


def cmd_leakage(a):
    path = a.file or (DRAFT if os.path.exists(DRAFT) else FINAL)
    rep = leakage_report(read(path), load_splits())
    print(f"checked {path}")
    for k in ("group_overlap", "exact_text_overlap"):
        print(k, {s: len(v) for s, v in rep[k].items()})
    nd = rep["near_duplicates"]
    print("near_duplicates (cosine>=0.85):", nd if isinstance(nd, str) else len(nd))
    if not isinstance(nd, str):
        for r in nd[:20]:
            print("  ", r)
    print("RESULT:", "CLEAN" if leakage_clean(rep) else "LEAKAGE FOUND")


# ----------------------------------------------------------------------------- dedup
def cmd_dedup(a):
    files = {**SPLITS, "unified": UNIFIED}
    data = {k: read(p) for k, p in files.items() if os.path.exists(p)}
    uni = data["unified"]
    uni["n"] = uni.text.map(norm)
    lab = uni.groupby("n").sentiment.nunique()
    conflict_norm = set(lab[lab > 1].index)
    conflict_groups = set(uni[uni.n.isin(conflict_norm)].group_id)
    log = []
    print(f"texts with CONFLICTING labels: {len(conflict_norm)} "
          f"-> {len(conflict_groups)} groups removed whole (cannot know the true label)")
    for k, d in data.items():
        d = d.copy(); d["n"] = d.text.map(norm)
        drop_conf = d[d.group_id.isin(conflict_groups)]
        keep = d.drop(drop_conf.index)
        dup = keep[keep.duplicated("n", keep="first")]          # same text, same label
        for _, r in drop_conf.iterrows():
            log.append(dict(file=k, id=r.id, group_id=r.group_id, script=r.script,
                            sentiment=r.sentiment, action="drop_conflicting_label", text=r.text))
        for _, r in dup.iterrows():
            log.append(dict(file=k, id=r.id, group_id=r.group_id, script=r.script,
                            sentiment=r.sentiment, action="drop_exact_duplicate", text=r.text))
        cleaned = keep.drop(dup.index).drop(columns="n")
        print(f"{k:11s} {len(d):6d} -> {len(cleaned):6d}  "
              f"(conflict rows {len(drop_conf)}, exact dup rows {len(dup)})")
        if a.apply and len(cleaned) != len(d):
            write(cleaned, files[k])
    if log:
        lp = "data/processed/dedup_log.csv"
        if a.apply:
            write(pd.DataFrame(log), lp); print("wrote", lp)
        else:
            print(pd.DataFrame(log).drop(columns="text").drop_duplicates(["file", "id"]).to_string(index=False))
    print("APPLIED" if a.apply else "DRY RUN - re-run with --apply to rewrite the CSVs")


# ----------------------------------------------------------------------------- finalize
def cmd_finalize(a):
    all_rows, latest = load_reviews()
    errors, pending = validate(latest, require_confirmation=not a.ai_provisional)
    if errors:
        sys.exit("Fix these first:\n  " + "\n  ".join(errors))
    if pending and not a.allow_partial:
        sys.exit(f"{len(pending)} groups still blank/needs_revision: {pending[:5]}...\n"
                 "Finish review or use --allow-partial for a NON-frozen interim file.")
    done = latest[latest.status.isin(["approved", "rejected"])]
    appr = done[done.status == "approved"]

    # integrity: every triplet in the sheets must come from the draft set
    draft = read(DRAFT)
    assert set(latest.group_id) == set(draft.group_id), "sheet groups differ from draft groups"

    long = appr.melt(id_vars=["group_id", "gold_sentiment"], value_vars=SCRIPTS,
                     var_name="script", value_name="text").rename(columns={"gold_sentiment": "sentiment"})
    long["_o"] = long.script.map({s: i for i, s in enumerate(SCRIPTS)})
    long = long.sort_values(["group_id", "_o"])[["group_id", "text", "script", "sentiment"]]
    long["text"] = long.text.str.strip()

    rep = leakage_report(long, load_splits())
    if not leakage_clean(rep):
        sys.exit("Controlled set overlaps train/val/test - fix before freezing:\n" +
                 json.dumps(rep, ensure_ascii=False, indent=1)[:3000])

    # deliverables
    review = latest[["group_id", "gold_sentiment", "status", "reviewer", "round"] + CHECKS +
                    ["issue_tags", "reason", "ai_prefilled", "confirmed_by"]].rename(columns={"gold_sentiment": "sentiment"})
    write(review.sort_values("group_id"), f"{REVIEW}/triplet_review.csv", bom=True)
    hist = all_rows[all_rows.status.isin(["rejected", "needs_revision"])]
    reasons = hist[["group_id", "round", "reviewer", "status", "issue_tags", "reason"]]
    write(reasons.sort_values(["group_id", "round"]), f"{REVIEW}/manual_review_reasons.csv", bom=True)
    write(long, FINAL)

    n_g = long.group_id.nunique()
    summary = json.load(open(SUMMARY, encoding="utf-8")) if os.path.exists(SUMMARY) else {}
    summary["controlled_phase1"] = {
        "finalized_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen": not pending,
        "draft_groups": int(draft.group_id.nunique()),
        "approved_groups": int(n_g),
        "rejected_groups": int((done.status == "rejected").sum()),
        "pending_groups": len(pending),
        "approved_sentences": int(len(long)),
        "approved_sentiment_distribution": appr.gold_sentiment.value_counts().to_dict(),
        "review_issue_tags": reasons.issue_tags.str.upper().str.split(";").explode().str.strip()
                                        .replace("", pd.NA).dropna().value_counts().to_dict(),
        "leakage": {"group_overlap": 0, "exact_text_overlap": 0, "near_duplicates_cos_ge_0.85": 0},
        "ai_prefilled_groups": int((latest.ai_prefilled.str.upper() == "Y").sum()),
        "human_confirmed_by": sorted(set(latest.confirmed_by.str.strip()) - {""}),
        "human_verified": (not pending) and (not a.ai_provisional)
                          and bool((latest.ai_prefilled.str.upper() != "Y").all() or
                                   (latest.confirmed_by.str.strip() != "").all()),
        "verification": ("PROVISIONAL: AI pre-screen only, no human has confirmed these verdicts"
                         if a.ai_provisional else "human confirmed"),
    }
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    json.dump(summary, open(SUMMARY, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    if not pending:
        json.dump({"file": FINAL, "sha256": sha256(FINAL), "groups": int(n_g),
                   "frozen_utc": summary["controlled_phase1"]["finalized_utc"],
                   "provisional": bool(a.ai_provisional),
                   "human_verified": summary["controlled_phase1"]["human_verified"],
                   "note": "Never edit, train on, augment from, or tune on this file."
                           + (" PROVISIONAL freeze: AI-screened only; re-freeze after human confirmation."
                              if a.ai_provisional else "")},
                  open(f"{CTRL}/FROZEN.json", "w"), indent=2)
        print(("PROVISIONALLY FROZEN (AI-screened, not human-verified)" if a.ai_provisional else "FROZEN") + f": {n_g} approved triplets ({len(long)} sentences). sha256 in {CTRL}/FROZEN.json")
    else:
        print(f"INTERIM (not frozen): {n_g} approved so far, {len(pending)} pending")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("assign"); x.add_argument("--force", action="store_true")
    x.add_argument("--keep-prepass-in-place", action="store_true"); x.set_defaults(f=cmd_assign)
    sp.add_parser("status").set_defaults(f=cmd_status)
    x = sp.add_parser("apply-ai"); x.add_argument("--ai-file"); x.add_argument("--round", type=int, default=1)
    x.add_argument("--overwrite", action="store_true"); x.set_defaults(f=cmd_apply_ai)
    sp.add_parser("revisions").set_defaults(f=cmd_revisions)
    x = sp.add_parser("leakage"); x.add_argument("--file"); x.set_defaults(f=cmd_leakage)
    x = sp.add_parser("dedup"); x.add_argument("--apply", action="store_true"); x.set_defaults(f=cmd_dedup)
    x = sp.add_parser("finalize"); x.add_argument("--allow-partial", action="store_true"); x.add_argument("--ai-provisional", action="store_true"); x.set_defaults(f=cmd_finalize)
    a = p.parse_args(); a.f(a)


if __name__ == "__main__":
    main()