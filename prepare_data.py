"""Step 1, chunk 3: combine the caption files and the official split into one table."""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)


def read_captions(path, source_name):
    """Read a Flickr8k-style file: 'image.jpg#N<TAB>caption' on each line."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue  # skip empty or broken lines
            key, caption = line.split("\t", 1)
            image, cap_idx = key.split("#")
            rows.append({"image": image, "cap_idx": int(cap_idx),
                         "caption": caption.strip(), "source": source_name})
    return pd.DataFrame(rows)


def read_split(path):
    """Read one of the official split files: one image name per line."""
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


# 1. Load both caption sets
rev = read_captions(RAW / "flickr8k-rev.txt", "rev")        # main captions (native-corrected)
mt = read_captions(RAW / "Flickr8k.arabic.full.txt", "mt")  # older captions (machine-translated)
captions = pd.concat([rev, mt], ignore_index=True)

# 2. Load the official split
train = read_split(RAW / "Flickr_8k.trainImages.txt")
dev = read_split(RAW / "Flickr_8k.devImages.txt")
test = read_split(RAW / "Flickr_8k.testImages.txt")

# 3. Safety check: no image may be in two splits (prevents data leakage)
assert not (train & dev), "Some images are in both train and dev!"
assert not (train & test), "Some images are in both train and test!"
assert not (dev & test), "Some images are in both dev and test!"
print("Leakage check passed: train, dev and test share no images.")

# 4. Label each caption with its image's split
def which_split(image):
    if image in train:
        return "train"
    if image in dev:
        return "dev"
    if image in test:
        return "test"
    return "unused"  # a few Flickr8k images are in no official split

captions["split"] = captions["image"].apply(which_split)

# 5. Report the counts
print("\nCaptions per dataset and split:")
print(captions.pivot_table(index="split", columns="source",
                           values="caption", aggfunc="count", fill_value=0))
print("\nImages per split:")
print(captions.groupby("split")["image"].nunique())

# 6. Save the table, plus a small sample to read by eye
captions.to_csv(OUT / "captions.csv", index=False, encoding="utf-8")
sample_image = sorted(test)[0]
captions[captions["image"] == sample_image].to_csv(
    OUT / "sample_one_image.csv", index=False, encoding="utf-8")
print(f"\nSaved {len(captions)} rows to {OUT / 'captions.csv'}")
print(f"Saved all captions of one test image to {OUT / 'sample_one_image.csv'}")