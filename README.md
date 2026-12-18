# Bilingual Image Caption Generation in English and Bangla

Give it a photo, and it writes one sentence about it in **English**, **Bangla (বাংলা)** or both, using a pretrained CNN encoder with an **LSTM** or a **Transformer** decoder.

**Live demo:** https://bilingual-captions.onrender.com
**Model files (ONNX):** https://huggingface.co/hugSakib/bilingual-captions-onnx

University project for CSE 466 · Python Project Development · Fall 2026 · Section 3 · Group 01.

---

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[ResNet-50<br/>pretrained on ImageNet, frozen]
    B -->|7x7 grid: 49 regions x 2048| D[Transformer decoder<br/>3 layers, 8 heads, cross-attention]
    B -->|mean of the 49 regions: 2048| C[LSTM decoder<br/>1 layer, 512]
    C --> E[Beam search, k = 3]
    D --> E
    E --> F[English caption]
    E --> G[Bangla caption]
```

1. **Encoder (the "eyes").** A ResNet-50 pretrained on ImageNet turns the photo into 49 regions of 2,048 numbers each. It is frozen, so its features are computed once and saved.
2. **Decoders (the "mouth").** Trained from scratch on our captions, one per language:
   * **LSTM** (Show and Tell style): the averaged image vector becomes its starting memory.
   * **Transformer**: before each word it uses attention to choose which of the 49 regions matter. This can be shown as a heatmap.
3. **Decoding.** Beam search keeps the 3 best partial sentences at each step (length-normalised); greedy decoding is also reported.

## Data

| | |
|---|---|
| Photos | **Flickr8k**: 8,091 photos, 5 English captions each |
| Bangla captions | **BAN-Cap**: a Bangla caption for every Flickr8k caption |
| Split | Official Flickr8k split by photo: **6,000 train / 1,000 validation / 1,000 test** |
| Text | English: lowercase letters only. Bangla: Unicode NFC, punctuation removed. Vocabulary = words used at least 5 times in training captions (English 2,533, Bangla 3,110) |

The photos and captions are **not** in this repository (size and their own terms of use). See "Run it yourself".

## Results

Test set: 1,000 photos the models never saw, compared with the 5 human captions of each photo. Higher is better.

| Model (beam 3) | Language | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | **CIDEr** |
|---|---|---|---|---|---|---|
| Transformer | English | 0.615 | 0.193 | 0.196 | 0.453 | **0.493** |
| LSTM | English | 0.609 | 0.196 | 0.193 | 0.449 | 0.472 |
| Nearest-photo baseline | English | 0.437 | 0.084 | 0.150 | 0.344 | 0.246 |
| Transformer | Bangla | 0.506 | 0.104 | n/a | 0.361 | **0.322** |
| LSTM | Bangla | 0.477 | 0.090 | n/a | 0.349 | 0.295 |
| Nearest-photo baseline | Bangla | 0.297 | 0.034 | n/a | 0.235 | 0.141 |

METEOR is reported for English only, because its synonym data exists only for English. The baseline copies the caption of the most similar training photo.

**Repeated runs.** Every model was trained 3 times with different seeds (42, 1, 2). CIDEr, mean ± standard deviation over the 3 runs:

| | English | Bangla |
|---|---|---|
| Transformer | **0.492 ± 0.002** | **0.323 ± 0.009** |
| LSTM | 0.457 ± 0.014 | 0.295 ± 0.005 |

The Transformer beats the LSTM in **3 of 3 runs in both languages** (average gap +0.035 English, +0.029 Bangla).

### Why Bangla scores lower

Same photos, same image features, same settings; only the language changes.

* **More unknown words:** 6.6% of the words in Bangla test captions are outside the vocabulary, against 3.0% in English.
* **Many word forms:** one Bangla word appears in many forms (for example 12 forms of কুকুর, "dog"), and each form is learned from fewer examples.
* **Spelling variants** matter little: merging 4 common variants changes CIDEr only from 0.322 to 0.324.

### Limitations

* The decoders learned language from only 6,000 photos, mostly people and dogs outdoors. Unfamiliar scenes get generic or invented captions, especially in Bangla.
* The models write fewer distinct captions and use fewer distinct words than people (for example 856 different captions for 1,000 English test photos).
* Bangla captions can repeat phrases.

## Repository

```
notebooks/
  Bilingual_Image_Captioning.ipynb   the whole project in one notebook (Parts 0 to 11)
  archive/                           the earlier step-by-step notebooks
app/                                 Flask web app (see app/README.md)
render.yaml                          deployment blueprint for Render
requirements.txt                     packages for the notebook
```

## Run it yourself

### The notebook

1. Put the data in `data/`:
   * `data/Images/` with the Flickr8k photos
   * `data/BAN-Cap_captiondata.csv`
   * the official split files are downloaded automatically if `data/flickr8k_splits/` is missing
2. Install and run:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   Open `notebooks/Bilingual_Image_Captioning.ipynb` and run all cells.
3. The first run extracts the image features and trains the four models (several hours on a CPU). Later runs reuse the saved files in `data/processed/` and `checkpoints/`. The switches in Part 0 (`REBUILD_FEATURES`, `RETRAIN`, `REGENERATE_CAPTIONS`, `RUN_SEEDS`) redo any step. The notebook also runs on Kaggle.

### The web app

See [`app/README.md`](app/README.md). In short:

```bash
cd app
pip install -r requirements.txt
flask --app app run          # http://127.0.0.1:5000
```

The deployed app uses **ONNX Runtime** instead of PyTorch: the trained models are exported to ONNX, which cuts the server's memory from about 720 MiB to about 400 MiB so it fits a free 512 MB instance. The ONNX version gives the same captions as PyTorch on all 1,000 test photos. Uploaded photos are processed in memory and never stored.

### Run in Codespaces

1. On GitHub: **Code > Codespaces > Create codespace on main**.
2. Wait for setup to finish. It installs the server packages (no PyTorch) and downloads the ONNX models (about 281 MB) from Hugging Face into `app/models`, pinned to the commit in `app/Dockerfile`. This takes a few minutes.
3. In the terminal, run:
   ```bash
   app/run_demo.sh
   ```
4. Open the **Caption app** port (5000) from the **Ports** tab, or from the pop-up that appears.

## Built with

Python, PyTorch, torchvision, NumPy, pandas, Matplotlib, pycocoevalcap, Jupyter, Flask, ONNX Runtime, Docker, Render, Hugging Face Hub, Kaggle.

## References

* M. Hodosh, P. Young, J. Hockenmaier. *Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics.* JAIR, 2013. (Flickr8k)
* M. F. Khan, S. M. Sadiq-Ur-Rahman Shifath, M. S. Islam. *BAN-Cap: A Multi-Purpose English-Bangla Image Descriptions Dataset.* LREC, 2022.
* K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR, 2016. (ResNet)
* O. Vinyals, A. Toshev, S. Bengio, D. Erhan. *Show and Tell: A Neural Image Caption Generator.* CVPR, 2015.
* A. Vaswani et al. *Attention Is All You Need.* NeurIPS, 2017.
* R. Vedantam, C. L. Zitnick, D. Parikh. *CIDEr: Consensus-based Image Description Evaluation.* CVPR, 2015.

The datasets keep their own terms of use. The published model files are for non-commercial, educational use (CC BY-NC 4.0).
