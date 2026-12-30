# Error-labelling guide (blind)

You label Arabic captions of photos. Each photo has 3 captions written by different systems,
in random order. You do not know which system wrote which caption; do not try to find out.

Judge each caption **only against the photo** (not against other captions, not against any reference).
Give each error type 1 (present) or 0 (absent). A caption can have several errors.

| column | 1 means |
|---|---|
| `hallucination` | names a person, animal or object that is **not in the photo** (or a clearly wrong one, e.g. "cat" for a dog) |
| `wrong_action` | the main action/verb is wrong (e.g. "running" when the dog is sitting). 0 if the caption has no action |
| `wrong_attribute` | a wrong colour, number, gender, age or clothing item for something that is in the photo |
| `grammar` | an Arabic grammar or wording mistake: gender/number agreement, wrong case ending, broken idiom, word-by-word translation that a native speaker would not write, incomplete sentence |
| `dialect_or_foreign` | uses dialect instead of Modern Standard Arabic, or contains English/Latin letters or another language |

Rules
- Be strict but fair: small vagueness ("a person" for a man) is **not** an error. Missing details are **not** errors.
- If you are unsure whether something is in the photo, label 0.
- `note`: a few words explaining every 1 (in English), e.g. "says ball, no ball visible". Empty if all 0.

Output: a CSV with columns
`item_id,hallucination,wrong_action,wrong_attribute,grammar,dialect_or_foreign,note`
with one row for every `item_id` in `blind_items.csv` (300 rows).
