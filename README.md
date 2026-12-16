# Deepfake Checker

Checks images and audio for signs of deepfakes and gives a likelihood from
**1% to 99%**.

- **Images:** a Vision Transformer (ViT) model checks each face in the picture.
- **Audio:** a wav2vec2 model spots AI and cloned voices, and a splice check
  looks for signs a recording was cut and joined.

Both models come from Hugging Face and can be fine-tuned on your own examples.

## Setup

1. Install Visual Studio 2022 with the **Python development** workload
   (Python 3.10 or newer).
2. Open **DeepfakeChecker.sln** and accept the offer to create a virtual
   environment from `requirements.txt`.

The first check downloads the two models (a few hundred MB). After that they
work offline.

## Checking files

Press **F5** to open the window, then drag in an image or audio file.

Or from the terminal:

```bash
python check.py photo.jpg voice.wav    # specific files
python check.py some_folder            # every image and audio file inside
```

## How the score works

| Score | Verdict |
|---|---|
| 75-99% | LIKELY FAKE |
| 40-74% | UNSURE |
| 1-39% | LIKELY REAL |

- **Images:** the most suspicious face decides the score. If no face is
  found, the whole picture is used.
- **Audio:** the chance it's an AI voice *or* spliced. The splice check looks
  for sudden jumps in background noise or tone, clicks at cut points, dead
  silence, and recordings that are only partly AI.
- It never shows 0% or 100%, because no detector can be certain.

## Datasets

Use these only once your ethics clearance covers them. You accept each
licence and download the dataset yourself.

| Dataset | For | Who's in it | Licence |
|---|---|---|---|
| [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) | images (main) | real: Flickr photos from NVIDIA's FFHQ; fake: StyleGAN faces of no real person | CC BY-NC-SA 4.0 |
| [DFDC](https://www.kaggle.com/competitions/deepfake-detection-challenge/data) | images (second test) | paid actors who agreed to be deepfaked | research only |
| [ASVspoof 2019 LA](https://datashare.ed.ac.uk/handle/10283/3336) | audio | VCTK volunteers who agreed to share recordings | ODC-By |

The people in FFHQ's photos shared them under Creative Commons but didn't
agree to be in a face dataset. NVIDIA removes photos on request.

Import a dataset by pointing at the folder you unzipped it into:

```bash
python -m training.import_140k D:/140k
python -m training.import_asvspoof D:/LA
python -m training.import_dfdc D:/dfdc --per-class 0    # test only
```

Each importer takes an even mix of real and fake files for training
(`data/image`, `data/audio`) and holds a separate set back for testing
(`data/benchmark/`). Nothing is in both.

## Training and measuring accuracy

```bash
python -m training.benchmark image     # accuracy before
python -m training.train_image         # fine-tune
python -m training.benchmark image     # accuracy after
```

Use `audio` / `train_audio` for audio. Fine-tuning saves the new model to
`my_models/` only if it does better than before, and the checker uses it
automatically. Training is much faster with an NVIDIA GPU.

The benchmark reports how often the checker is right, how many fakes it
catches, how many real files it wrongly flags, and AUC (1.0 is perfect, 0.5 is
guessing). It only measures the kind of fakes in the dataset, so a good score
on StyleGAN faces doesn't mean it catches every kind of fake.

## Project layout

```
app.py, check.py               start the window / the command-line version
deepfake_checker/
    image_checker.py           image model
    faces.py                   face cropping (OpenCV)
    audio_checker.py           voice model
    splice_check.py            splice detection
    likelihood.py              1-99% scoring
    cli.py, gui.py             command line and window
    labels.py, config.py       shared helpers
training/                      importers, fine-tuning, benchmark
tests/                         tests (pytest)
```

## Tests

```bash
pip install -r requirements/dev.txt
pytest
```

Or use **Test > Test Explorer > Run All** in Visual Studio. The tests use
stand-in models, so they run in seconds.

## Limitations

No detector is 100% reliable. New generators can fool these models, and heavy
compression, filters or background music can cause false alarms. Treat the
score as one clue, not proof.

## Acknowledgements

Structure assisted by Claude AI.
