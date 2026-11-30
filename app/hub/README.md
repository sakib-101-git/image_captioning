---
license: cc-by-nc-4.0
language:
  - en
  - bn
pipeline_tag: image-to-text
library_name: onnx
tags:
  - image-captioning
  - bangla
  - onnx
---

# Bilingual image captions (English and Bangla), ONNX

Small image captioning models that describe a photo in one sentence, in English or in Bangla (বাংলা).
They were trained for a university course project (CSE 466, Python Project Development, Fall 2026)
and are published here so the course's demo web app can download them. They are for
**non-commercial, educational use only** (CC BY-NC 4.0).

## What is in this repository

| File | What it does |
|---|---|
| `encoder.onnx` | ResNet-50 (torchvision, ImageNet weights, frozen, without its last two layers). Photo `(1, 3, 224, 224)` to a 7x7 grid of 2048 features `(1, 49, 2048)` and their mean `(1, 2048)` |
| `transformer_en.onnx`, `transformer_bn.onnx` | Transformer decoder (3 layers, 512 wide, 8 heads). Words so far `(B, T)` and the grid `(B, 49, 2048)` to scores for the next word `(B, V)`, plus where the last layer looked `(B, T, 49)` |
| `lstm_en_init.onnx`, `lstm_bn_init.onnx` | LSTM decoder, start: mean features `(B, 2048)` to the first memory `h, c` `(1, B, 512)` |
| `lstm_en_step.onnx`, `lstm_bn_step.onnx` | LSTM decoder, one step: last word `(B,)`, `h`, `c` to scores for the next word, new `h`, `c` |
| `{model}_{lang}.json` | Vocabulary (`itos`, word ids 0 to 3 are `<pad>`, `<start>`, `<end>`, `<unk>`) and the longest caption (`max_words`) |
| `metrics.json` | Test scores (below) |

All files are float32. Photos are resized to 224x224 (bilinear), scaled to 0..1 and normalised with the
ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
Captions are decoded with beam search (3 beams, length-normalised) or greedily, one word at a time.

## Training data

- English: the captions of **Flickr8k** (6,000 training photos, 5 captions each).
- Bangla: **BAN-Cap**, Bangla captions written for the same Flickr8k photos.

Only the encoder was pretrained (ImageNet). The decoders were trained from scratch on the data above.
The photos and captions keep their own terms of use; they are not included here.

## Test scores

1,000 Flickr8k test photos the models never saw, beam search with 3 beams.
"Nearest photo" is a baseline that copies the caption of the most similar training photo.

| Model | Language | BLEU-4 | ROUGE-L | CIDEr |
|---|---|---|---|---|
| Transformer | English | 0.193 | 0.453 | 0.493 |
| LSTM | English | 0.196 | 0.449 | 0.472 |
| Nearest photo | English | 0.084 | 0.344 | 0.246 |
| Transformer | Bangla | 0.104 | 0.361 | 0.322 |
| LSTM | Bangla | 0.090 | 0.349 | 0.295 |
| Nearest photo | Bangla | 0.034 | 0.235 | 0.141 |

## Limitations

- Trained on only 6,000 photos, mostly people and dogs outdoors. Other subjects get vague or wrong captions.
- Bangla captions are weaker than English ones and can repeat phrases.
- The models can repeat biases in the training captions (for example, guessing gender or age from looks).
- Not suitable for any use where a wrong description could cause harm, such as describing photos for
  people who rely on the caption.

## License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may share and adapt these models for
non-commercial, educational purposes, with credit. No commercial use.
