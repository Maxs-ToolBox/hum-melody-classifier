# Which song is this? Classifying hummed and whistled melodies

A closed-set query-by-humming classifier: given a recording of someone humming or whistling, predict which of eight
songs it is. Built for the Machine Learning module (ECS7020P) of my MSc in Data Science & AI at Queen Mary University
of London, then extended afterwards.

The focus is honest evaluation. Every test speaker is unseen during training and tuning, so the model is scored on
whether it recognises the **tune**, not the **voice**.

## Result

| | Original (timbre features) | Current (melody features) |
|---|---:|---:|
| Test accuracy per 10 s segment, 29 unseen speakers (311 segments) | 33.1% | **47.3%** |
| Test accuracy per recording, voting across segments (124 recordings) | n/a | **54.0%** |
| Cross-validated balanced accuracy (speaker-grouped) | 32.1% | 48.6% |
| Chance (8 songs) | 12.5% | 12.5% |

The current model is about 4.3× chance per recording. Cross-validation and test accuracy agree closely, which
indicates no leakage between splits. Per-song recall ranges from 29% (*Feeling*) to 76% (*Necessities*); see
[`results/metrics.json`](results/metrics.json).

## What changed, and why

The original model used MFCCs plus spectral and chroma statistics. I suspected that it was mostly recognising **voices
rather than songs**, for three reasons. MFCCs describe timbre, which identifies the speaker. Summary statistics
discard the order of notes, which is the melody. And chroma depends on key, while people hum the same song in
different keys and whistle an octave or more higher.

So I replaced the features with ones that are **key- and octave-invariant by construction**:

- **Pitch contour (113-d).** Pitch is tracked with pYIN, converted to semitones and re-centred on the segment's
  median, so key and octave drop out. Features are the distribution of relative pitch, a relative pitch-class
  profile, the histogram of note-to-note intervals, up/down interval bigrams, note rate, and the contour itself
  resampled to 32 points to keep note order.
- **Key-invariant chroma (101-d).** Chroma is rotated so the strongest pitch class sits at a fixed position. On top of
  that, the 2D Fourier transform magnitude of 4-second chromagram patches is unchanged by shifts in key and time.
- **Recording-level voting.** Each recording yields 1–6 overlapping segments. The model averages the segment
  probabilities and predicts once per recording.

### Ablation

Every feature set below goes through the same pipeline, tuning and speaker split
([`src/experiments.py`](src/experiments.py), full numbers in [`results/experiments.json`](results/experiments.json)):

| Features | Dims | CV bal. acc | Test (segment) | Test (recording vote) | Hum | Whistle |
|---|---:|---:|---:|---:|---:|---:|
| Original: MFCC + spectral + chroma | 751 | 31.1% | 32.8% | 32.3% | 34.6% | 30.9% |
| MFCC only | 702 | 29.4% | 29.6% | 30.6% | 31.5% | 27.5% |
| Spectral + key-dependent chroma | 49 | 24.0% | 23.8% | 22.6% | 29.6% | 17.4% |
| Key-invariant chroma | 101 | 41.4% | 39.5% | 46.8% | 35.2% | 44.3% |
| Pitch contour | 113 | 43.5% | 36.3% | 45.2% | 40.1% | 32.2% |
| **Contour + key-invariant chroma (current)** | 214 | **48.6%** | **47.3%** | **54.0%** | **48.8%** | **45.6%** |
| Contour + key-invariant chroma + spectral | 239 | 47.5% | 45.3% | 49.2% | 47.5% | 43.0% |
| Original + contour + key-invariant chroma | 965 | 44.6% | 43.1% | 46.0% | 45.1% | 40.9% |
| DTW 15-NN on whole-recording contours | n/a | 57.7% (val) | n/a | 41.9% | n/a | n/a |

The table shows:

- **The timbre hypothesis holds.** Adding the original MFCC features to the melody features makes accuracy *worse*
  (47.3% → 43.1%). Timbre adds speaker information that does not transfer to new voices.
- **Key invariance matters most for whistling.** The same chroma made key-invariant goes from 17% to 44% on whistles.
  The two new feature groups complement each other: the contour helps hums more, the invariant chroma helps whistles.
- **Voting helps only when segments carry song information.** It adds about 7 points to the melody model but nothing
  to the original model, whose errors are consistent within a recording because they follow the voice.
- **Whole-recording DTW is fragile.** It looked strong on validation but generalised worst. People likely hum
  different sections or lengths of the song, so aligning whole recordings fails.

Caveats: 124 test recordings give roughly ±4–5 points of uncertainty on recording-level numbers, and choosing among
eight feature sets on one test set is slightly optimistic. Cross-validation independently ranks the same feature set
first, and its estimate (48.6%) is within 1.3 points of the test score.

## Pipeline

```
recording ──► pYIN pitch + chroma (per recording, cached)
          ──► 10 s windows (50% overlap) ──► contour + key-invariant chroma (214-d)
          ──► variance filter ──► standardise ──► PCA ──► RBF SVM ──► average probabilities per recording
```

- **Data:** the MLEnd Hums & Whistles II sample: 800 recordings from 187 speakers, eight songs, giving 2,246 segments.
- **Speaker-disjoint splits:** 70/15/15 by speaker, so no voice appears in more than one split.
- **Tuning:** grid search over PCA variance kept and SVM `C`, using `GroupKFold` grouped by speaker and scored on
  balanced accuracy, with class weights for the mild class imbalance.
- **Reproducibility:** fixed seeds, pinned library versions and cached features, so re-runs skip extraction and give
  identical splits and scores.

## Running it

```bash
pip install -r requirements.txt
cd src
python train.py          # current model: trains, evaluates, saves to outputs/
python experiments.py    # ablation table above
```

The first run downloads the dataset (~800 WAV files) into `data/`, then extracts the original features and the pitch
and chroma frames. This takes about 10–15 minutes on a laptop, and the results are cached. Later runs take a few
minutes. Settings live in [`src/config.py`](src/config.py); `DATA_ROOT`, `OUTPUT_DIR` and `REBUILD_CACHE=1` can be set
as environment variables.

```
src/
  config.py       all settings
  data.py         download, cached feature extraction, speaker-disjoint splits
  features.py     segmentation and the original MFCC + spectral + chroma features
  melody.py       pYIN pitch contours and key-invariant chroma
  train.py        grouped cross-validation, test evaluation with voting, saving artefacts
  experiments.py  ablation study across feature sets, plus DTW nearest neighbours
results/
  metrics.json      metrics for the current model
  experiments.json  ablation results
```

## Next steps

1. **Better note transcription.** Replace pYIN plus rounding with CREPE, and use proper note onsets, so interval
   features are less noisy (*Feeling* is still at 29% recall).
2. **Subsequence alignment.** Instead of whole-recording DTW, align each recording against song templates with
   open-begin/open-end DTW, so partial or offset hums still match.
3. **Pretrained audio embeddings** (e.g. MERT, CLAP) with a linear classifier, compared against these hand-built
   features.

## Notes

Originally developed as a Colab notebook and refactored into modules. The first commit is the original coursework
model, and the melody features and voting were added afterwards. Dataset: MLEnd Hums & Whistles II (sample of 800),
Queen Mary University of London.
