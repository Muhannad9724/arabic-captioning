"""Arabic text normalization, used ONLY before computing scores.

Both the model's captions and the reference captions go through the same function,
so small spelling differences do not count as mistakes.
Rules follow the Flickr8k-Rev paper (Alsayed et al., 2023).
"""
import re

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")  # harakat, tanween, shadda, sukun
TATWEEL = "\u0640"                                                       # the stretching character ـ
NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")                             # anything that is not an Arabic letter or space


def normalize_arabic(text: str) -> str:
    text = DIACRITICS.sub("", text)        # 1. remove diacritics:     علَى  -> على
    text = text.replace(TATWEEL, "")        # 2. remove tatweel:         جميـــل -> جميل
    text = re.sub("[أإآ]", "ا", text)        # 3. unify alef forms:       أحمر  -> احمر
    text = text.replace("ى", "ي")           # 4. alef maqsura -> yaa:    على   -> علي
    text = text.replace("ة", "ه")           # 5. taa marbuta -> haa:     مدرسة -> مدرسه
    text = NON_ARABIC.sub(" ", text)        # 6. drop numbers, Latin letters, punctuation
    text = re.sub(r"\s+", " ", text).strip()  # 7. collapse repeated spaces
    return text


if __name__ == "__main__":
    # Self-test: each pair must become identical after normalization.
    tests = [
        ("أحمر", "احمر"),
        ("مدرسة", "مدرسه"),
        ("علَى الطاولةِ", "علي الطاوله"),
        ("كلبٌ جميـــل", "كلب جميل"),
        ("رجل، يركب دراجة!", "رجل يركب دراجه"),
        ("طفل يلعب  في   الحديقة 2", "طفل يلعب في الحديقه"),
    ]
    all_ok = True
    for raw, expected in tests:
        got = normalize_arabic(raw)
        ok = got == expected
        all_ok &= ok
        print(("PASS" if ok else "FAIL"), "|", repr(raw), "->", repr(got))
    print("\nAll tests passed." if all_ok else "\nSome tests FAILED.")