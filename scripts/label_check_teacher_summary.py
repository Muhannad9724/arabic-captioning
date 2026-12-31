"""Compare a person's check of 20 captions with the AI error labels of the second evaluation (FINDINGS.md 3.22).

"Person finds a mistake" after seeing the AI's answer: the verdict decides. "agree" keeps the AI's answer. "disagree"
on a caption the AI marked, with a first answer "no", rejects the mark (their notes say the caption is fine);
any other "disagree" means the person sees a mistake.
Usage: python scripts/label_check_teacher_summary.py
"""
import pandas as pd

D, V = "human_eval/label_check_teacher/", "results/eval_sample_v3_teacher/"
TYPES = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]


def read(p):
    return pd.read_csv(p, dtype={"item_id": str}).set_index("item_id")


s = read(D + "sample.csv")
s = s[s.part == 1].join(read(D + "answers_2026-12-31.csv")).join(read(V + "key.csv").method)
s["ai"] = s[TYPES].max(axis=1)
s["person"] = [r.ai if r.verdict == "agree" else int(r.first_answer == "yes") for r in s.itertuples()]
print("First answer (AI hidden), rows = AI marked a mistake:\n", pd.crosstab(s.ai, s.first_answer))
print("After seeing the AI:\n", pd.crosstab(s.ai, s.person))
print("By method:\n", s.groupby(["method", "ai"]).person.agg(["size", "sum"]))
print(s.loc[s.verdict == "disagree", ["method", "ai", "case_only", "person", "note"]].to_string())
up, miss = s[s.ai == 1].person.mean(), s[s.ai == 0].person.mean()
print("Rough picture if these shares held for every method:", {m: round(100 * (r * up + (1 - r) * miss)) for m, r in (("A", .28), ("C100", .26), ("Cteacher", .43))})
