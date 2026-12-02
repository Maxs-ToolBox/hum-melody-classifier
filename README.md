# Which song is this? Classifying hummed and whistled melodies

A closed-set query-by-humming classifier: given a 10-second clip of someone humming or whistling, predict which of
eight songs it is. Built for the Machine Learning module (ECS7020P) of my MSc in Data Science & AI at Queen Mary
University of London.

The focus is honest evaluation. Every test speaker is unseen during training and tuning, so the model is scored on
whether it recognises the **tune**, not the **voice**.

## Result

| | Score |
|---|---:|
| Test accuracy on 29 unseen speakers (311 segments) | **33.1%** |
| Cross-validated balanced accuracy (speaker-grouped) | 32.1% |
| Chance (8 songs) | 12.5% |

About 2.6× chance. The close match between cross-validation and test accuracy indicates no leakage between splits.
Per-class recall ranges from 19% (*Feeling*) to 50% (*Happy*); see [`results/metrics.json`](results/metrics.json).

## Pipeline

```
recording ──► 10 s windows (50% overlap) ──► fused features (751-d) ──► variance filter ──► standardise ──► PCA ──► RBF SVM
```

- **Data:** the MLEnd Hums & Whistles II sample: 800 recordings from 187 speakers, eight songs, giving 2,246 segments.
- **Features per segment:** 26 MFCCs (normalised within the segment) with first and second deltas, each summarised by
  mean, std, median, IQR, min, max and quartiles; spectral centroid, bandwidth, flatness and roll-off; 12-bin chroma.
- **Speaker-disjoint splits:** 70/15/15 by speaker, so no voice appears in more than one split.
- **Tuning:** grid search over PCA variance kept and SVM `C`, using `GroupKFold` grouped by speaker and scored on
  balanced accuracy, with class weights for the mild class imbalance.
- **Reproducibility:** fixed seeds and a versioned feature cache, so re-runs skip extraction and give identical splits.

## Running it

```bash
pip install -r requirements.txt
cd src
python train.py
```

The first run downloads the dataset (~800 WAV files) into `data/`, extracts features (several minutes) and caches them.
Later runs load the cache. Settings live in [`src/config.py`](src/config.py); `DATA_ROOT`, `OUTPUT_DIR` and
`REBUILD_CACHE=1` can be set as environment variables. The trained model, label encoder and metrics are written to
`outputs/`.

```
src/
  config.py     all settings
  features.py   segmentation and fused feature extraction
  data.py       download, cached feature extraction, speaker-disjoint splits
  train.py      grouped cross-validation, test evaluation, saving artefacts
results/
  metrics.json  metrics from the reported run
```

## What limits it, and what would help

The main limitation is what the features capture. MFCCs mostly describe **timbre**, which identifies the speaker
rather than the song. Summary statistics discard the **order** of notes, which is the melody. And chroma depends on
**key**, while people hum the same song in different keys and whistle an octave or more higher. The most promising
next steps:

1. **Vote across segments** to classify whole recordings, not individual windows.
2. **Pitch-contour features:** track pitch with pYIN or CREPE, convert to semitones relative to the median, and
   compare contours with dynamic time warping or interval statistics. This is key- and octave-invariant by construction.
3. **Key-invariant chroma**, and an ablation without MFCCs to test the timbre hypothesis.
4. **Pretrained audio embeddings** (e.g. MERT, CLAP) with a linear classifier.

## Notes

Originally developed as a Colab notebook and refactored into modules; the logic, features and settings are
unchanged. Dataset: MLEnd Hums & Whistles II (sample of 800), Queen Mary University of London.
