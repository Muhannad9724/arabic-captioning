# Arabic Image Captioning Using Vision–Language Models

Master's deep learning course project.

**Question:** does fine-tuning a vision–language model on Arabic captions work better than translating its English captions, or than asking it
for Arabic directly?

**Answer:** yes, but the best model depends on the measure. Fine-tuning on Flickr8k captions gives the best scores and the fewest errors.
People most often preferred the model fine-tuned on Gemma captions.

## Methods

All four methods use the same model, Qwen3-VL-4B.

| Method | How it works |
|---|---|
| Translation (TranslateGemma 12B) | Write an English caption, then translate it into Arabic |
| Direct inference | Ask for an Arabic caption, without training |
| LoRA fine-tuning (Flickr8k captions) | Train on human-revised Arabic captions |
| LoRA fine-tuning (Gemma captions) | Train on longer Arabic captions written by a larger model, Gemma 4 31B |

## Results

| Method | CIDEr | BERTScore | Chosen as best by people |
|---|---|---|---|
| Translation (TranslateGemma 12B) | 0.591 | 0.765 | 21% |
| Direct inference | 0.571 | 0.777 | 9% |
| LoRA fine-tuning (Flickr8k captions) | **1.398** | **0.859** | 17% |
| LoRA fine-tuning (Gemma captions) | 0.411 | 0.736 | **39%** |

Scores: 1,000 test photos. People's choice: three raters, 100 test photos, method hidden; 15% of the answers were "about the same".

## Main findings

1. **Fine-tuning on Flickr8k captions gives by far the best scores.** 25% of the training data is enough to double CIDEr (1.248).
2. **People prefer a different model than the scores do.** The Gemma-tuned model has the lowest scores but was chosen most often.
3. **The preferred model is not the most accurate.** About 50% of its captions have an error, compared with 40% for translation (TranslateGemma)
   and 19% for the Flickr8k-tuned model.
4. **Direct inference is the simplest method and the weakest.** People chose it least often, and it made the most errors in our first error analysis.

## Limits

- One of the three raters is an author. With the two outside raters only, the Gemma-tuned model's lead over translation (TranslateGemma) is not
  statistically clear.
- The raters often disagreed with each other.
- The error rates are estimates: AI models labelled 100 photos, and one author checked a part of the labels.
- The translation model was changed after the first test results were known.

Details are in [FINDINGS.md](FINDINGS.md).

## Quick start

```bash
git clone https://github.com/Muhannad9724/arabic-captioning.git && cd arabic-captioning
pip install -r requirements.txt
python caption.py photo.jpg --method B     # Arabic caption by direct inference; needs a 24 GB GPU
```

The data and the trained models are not included. [REPRODUCE.md](REPRODUCE.md) explains how to get the data, train the models and repeat every result.

## Documents

| File | Content |
|---|---|
| [REPRODUCE.md](REPRODUCE.md) | All commands, step by step |
| [FINDINGS.md](FINDINGS.md) | Detailed results, tests and limits |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Log of every run |
| [DATA.md](DATA.md) | Data sources and licences |
