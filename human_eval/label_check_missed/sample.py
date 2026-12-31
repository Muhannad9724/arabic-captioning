"""Draw 60 captions where the AI marked NO mistake (20 per method), to estimate how often it misses mistakes.

60 different photos, seed 43, shuffled. Leaves out the captions already checked in human_eval/label_check_teacher/ (part 1).
Output: human_eval/label_check_missed/sample.csv (no method names; the key is results/eval_sample_v3_teacher/key.csv).
"""
import numpy as np
import pandas as pd

V, T = "results/eval_sample_v3_teacher/", ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]


def read(p):
    return pd.read_csv(p, dtype={"item_id": str}).set_index("item_id")


lab = read(V + "labels_final.csv").join(read(V + "blind_items.csv")).join(read(V + "key.csv").method)
seen = read("human_eval/label_check_teacher/sample.csv")
ok = lab[(lab[T].max(axis=1) == 0) & ~lab.index.isin(seen[seen.part == 1].index)]
rng = np.random.default_rng(43)
pick, used = [], set()
for m in ["Cteacher", "A", "C100"]:   # smallest pool first
    pool = ok[(ok.method == m) & ~ok.photo_no.isin(used)]
    got = pool.iloc[rng.choice(len(pool), 20, replace=False)]
    used |= set(got.photo_no)
    pick.append(got)
s = pd.concat(pick)
s = s.iloc[rng.permutation(len(s))]
s[["photo_no", "image", "decided_by"]].to_csv("human_eval/label_check_missed/sample.csv")
print(s.method.value_counts().to_dict(), s.photo_no.nunique(), "photos")
