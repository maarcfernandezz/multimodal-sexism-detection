# Multimodal sexism detection in memes (EXIST 2026)

Our participation in the **EXIST 2026** shared task on sexism identification in memes
(Tasks 2.1–2.3, English and Spanish). We compare four approaches of increasing complexity, from
a TF-IDF baseline to a model that fuses text, image and **physiological signals** recorded from
annotators (eye tracking, heart rate and EEG).

*University project (Data Science degree, UPV · Natural Language and Reasoning lab, 2026) — team of two.*

## Tasks

| Task | Question | Type |
|---|---|---|
| 2.1 | Is the meme sexist? | Binary |
| 2.2 | What is the source's intention (direct / judgemental)? | Multiclass |
| 2.3 | Which type of sexism (ideological, stereotyping, objectification, sexual violence, misogyny)? | Multilabel |

Data: 3,984 training memes (1,979 ES + 2,005 EN), 1,053 test memes, plus 108 sensor features per meme
(24 eye-tracking, 4 heart-rate, 80 EEG). Both hard and soft (annotator-distribution) predictions were produced.

## Models

| Notebook | Model |
|---|---|
| `01_classical_ml` | TF-IDF + Logistic Regression |
| `03_text_visual_fusion` | XLM-RoBERTa (text) + CLIP (image), late fusion, fine-tuned |
| `05_vlm_zeroshot` | Qwen2-VL-7B zero-shot prompting |
| `07_sensor_fusion` | XLM-RoBERTa + CLIP + EEG / eye-tracking / heart-rate features |

## Results

F1-macro on an 80/20 validation split of the training set:

| Model | Task 2.1 | Task 2.2 | Task 2.3 |
|---|---|---|---|
| Majority-class baseline | 0.373 | 0.202 | 0.097 |
| TF-IDF + LR | **0.652** | **0.443** | **0.372** |

The transformer models were trained on the full training set on a Colab T4 GPU. We only have training accuracy for them
(≈0.66–0.71 on Task 2.1), so they are not directly comparable to the table above. Evaluating them on the same
validation split is the next step. The ablation showed that adding CLIP image features gave the largest gain over text alone.

## Run it

The EXIST 2026 dataset is distributed by the organisers under their own terms and is not included.
Request it from the EXIST 2026 organisers, place it in `EXIST 2026 Memes Dataset/`, then:

```bash
pip install -r requirements.txt
python evaluate_local.py
```

The transformer notebooks were run on Google Colab (GPU). Notebook outputs were cleared so that the repository does not redistribute dataset images.

## Structure

```
src/data_loader.py      load EXIST JSON, build hard/soft labels for the three subtasks
src/sensor_features.py  108 ET + HR + EEG features: imputation and scaling
src/submission.py       write predictions in the official EXIST format
evaluate_local.py       80/20 local evaluation and comparison with baselines
notebooks/              one notebook per approach
docs/report.pdf         project report
```

## Stack

Python · PyTorch · Hugging Face Transformers · XLM-RoBERTa · CLIP · Qwen2-VL · scikit-learn · PEFT
