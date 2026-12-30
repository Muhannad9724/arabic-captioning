"""Ask the teacher again for the few captions with broken words: a foreign letter joined to Arabic letters,
letters that are neither Arabic nor English, or an English word (small letters) that is not a quoted sign
(and "Rapids", found by reading the list).
The first version of the file is kept as results/teacher_gemma4_31b_prompt2_train_raw.csv.
Usage: python scripts/fix_teacher_captions.py [--dry-run]
"""
import re, shutil, sys
from pathlib import Path
import pandas as pd
import teacher_captions as t

F = Path("results/teacher_gemma4_31b_prompt2_train.csv"); RAW = F.with_name(F.stem + "_raw.csv")
AR = "\u0600-\u06FF"


def broken(c):
    no_quotes = re.sub(r'["«“][^"»”]*["»”]|\([^)]*\)', " ", c)
    foreign = [x for x in c if x.isalpha() and not re.match(f"[{AR}A-Za-z]", x)]
    return bool(foreign or re.search(f"[{AR}][A-Za-z]|[A-Za-z][{AR}]", c) or re.search(r"(?<![A-Za-z])[a-z]+|\bRapids\b", no_quotes))


if __name__ == "__main__":
    d = pd.read_csv(F)
    bad = d[d.caption.map(broken)]
    print(len(bad), "to ask again;", d.caption.str.contains("[A-Za-z]").sum(), "with English letters in total")
    for x in bad.caption: print(" *", x)
    if "--dry-run" in sys.argv:
        for x in d.caption[d.caption.str.contains("[A-Za-z]") & ~d.caption.map(broken)]: print(" kept:", x)
        raise SystemExit
    if not RAW.exists():
        shutil.copy(F, RAW)
    client = t.Client("us-east-1")
    for i in bad.index:
        for _ in range(6):
            row = t.ask(client, d.image[i], "low")
            if row["stop"] == "stop" and row["caption"] and not broken(row["caption"]):
                for k in t.FIELDS: d.at[i, k] = row[k]
                break
        print(" ->", d.caption[i], "" if not broken(d.caption[i]) else "STILL BROKEN")
    d.to_csv(F, index=False)
