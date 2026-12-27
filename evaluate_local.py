"""
Evaluación local de todos los modelos usando split train/val 80/20.
Genera tabla de F1-macro por modelo y subtarea, y crea la carpeta de submissions.
"""
import os, sys, json, shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_PATH, 'src'))

from data_loader import load_dataset, CATEGORIES
from submission import generate_hard, generate_soft, save_submission, probas_to_multilabel_hard

MEME_TRAIN = os.path.join(BASE_PATH, 'EXIST 2026 Memes Dataset', 'training', 'EXIST2026_training.json')
MEME_TEST  = os.path.join(BASE_PATH, 'EXIST 2026 Memes Dataset', 'test', 'EXIST2026_test_clean.json')
PRED_DIR   = os.path.join(BASE_PATH, 'outputs', 'predictions')
SUB_DIR    = os.path.join(BASE_PATH, 'outputs', 'submissions')
GOLD_DIR   = os.path.join(BASE_PATH, 'evaluation', 'golds')

os.makedirs(SUB_DIR, exist_ok=True)

print("=" * 60)
print("EXIST 2026 — Evaluación local (split 80/20 sobre training)")
print("=" * 60)

df_train_full = load_dataset(MEME_TRAIN, modality='meme')
df_test       = load_dataset(MEME_TEST,  modality='meme')
print(f"Train total: {len(df_train_full)}, Test: {len(df_test)}")

# Split 80/20 estratificado por label de task 2.1
df_tr, df_val = train_test_split(
    df_train_full, test_size=0.2, random_state=42, stratify=df_train_full['hard_2_1']
)
print(f"Split -> Train: {len(df_tr)}, Val: {len(df_val)}\n")

X_tr  = df_tr['text'].fillna('').values
X_val = df_val['text'].fillna('').values

results = {}   # {model_name: {subtask: {metric: value}}}

# ──────────────────────────────────────────────────────────────────────────────
# 1. TF-IDF + Logistic Regression
# ──────────────────────────────────────────────────────────────────────────────
print("-" * 40)
print("MODELO: TF-IDF + Logistic Regression")
print("-" * 40)
results['tfidf_lr'] = {}

tfidf_base = dict(
    ngram_range=(1, 2), max_features=20_000, sublinear_tf=True,
    strip_accents='unicode', min_df=2
)

for subtask in [1, 2, 3]:
    hard_col = f'hard_2_{subtask}'

    if subtask in (1, 2):
        classes = ['YES', 'NO'] if subtask == 1 else ['DIRECT', 'JUDGEMENTAL', 'NO']
        y_tr_s  = df_tr[hard_col].values
        y_val_s = df_val[hard_col].values

        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(**tfidf_base)),
            ('clf',   LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')),
        ])
        pipe.fit(X_tr, y_tr_s)
        y_pred = pipe.predict(X_val)

        f1 = f1_score(y_val_s, y_pred, average='macro', zero_division=0)
        results['tfidf_lr'][subtask] = {'F1_macro_val': round(f1, 4)}
        print(f"  Task 2.{subtask}  F1-macro val: {f1:.4f}")
        print(classification_report(y_val_s, y_pred, zero_division=0))

    else:  # multilabel
        y_tr_bin  = np.array([[1 if c in lst else 0 for c in CATEGORIES]
                               for lst in df_tr[hard_col]])
        y_val_bin = np.array([[1 if c in lst else 0 for c in CATEGORIES]
                               for lst in df_val[hard_col]])

        tfidf = TfidfVectorizer(**tfidf_base)
        X_tr_v  = tfidf.fit_transform(X_tr)
        X_val_v = tfidf.transform(X_val)

        lr = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
        multi = MultiOutputClassifier(lr)
        multi.fit(X_tr_v, y_tr_bin)

        y_pred_bin = multi.predict(X_val_v)
        f1 = f1_score(y_val_bin, y_pred_bin, average='macro', zero_division=0)
        results['tfidf_lr'][subtask] = {'F1_macro_val': round(f1, 4)}
        print(f"  Task 2.{subtask}  F1-macro val: {f1:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Métricas de modelos neurales: extraídas de las salidas de los notebooks
#    (entrenadas en GPU en Colab; aquí reportamos training accuracy como proxy)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "-" * 40)
print("MODELOS NEURALES (metricas de entrenamiento Colab)")
print("-" * 40)

# Valores tomados de las salidas de los notebooks ejecutados en Colab
neural_metrics = {
    'roberta_clip': {
        1: {'train_acc': 0.672, 'note': 'Epoch 3, CPU (nb03)'},
        2: {'train_acc': 0.530, 'note': 'Epoch 3, CPU (nb03)'},
        3: {'train_loss': 0.353, 'note': 'Epoch 3 BCE loss (nb03)'},
    },
    'sensor_fusion': {
        1: {'train_acc': 0.662, 'note': 'Epoch 3, GPU T4 (nb07)'},
        2: {'train_acc': 0.560, 'note': 'Epoch 3, GPU T4 (nb07)'},
        3: {'train_loss': 'per-cat', 'note': 'BCE por categoría (nb07)'},
    },
    'qwen_zeroshot': {
        1: {'note': 'Zero-shot (nb05) — no training metrics'},
        2: {'note': 'Zero-shot (nb05) — no training metrics'},
        3: {'note': 'Zero-shot (nb05) — no training metrics'},
    },
}

for model, tasks in neural_metrics.items():
    print(f"\n  {model}:")
    results[model] = {}
    for subtask, info in tasks.items():
        print(f"    Task 2.{subtask}: {info}")
        results[model][subtask] = info

# ──────────────────────────────────────────────────────────────────────────────
# 3. Tabla resumen de F1 (solo TF-IDF tiene métricas de val reales)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABLA DE RESULTADOS — F1-macro (validación 20%)")
print("=" * 60)
print(f"{'Modelo':<25} {'Task 2.1':>10} {'Task 2.2':>10} {'Task 2.3':>10}")
print("-" * 60)

for model in ['tfidf_lr', 'roberta_clip', 'sensor_fusion', 'qwen_zeroshot']:
    row_vals = []
    for subtask in [1, 2, 3]:
        d = results.get(model, {}).get(subtask, {})
        if 'F1_macro_val' in d:
            row_vals.append(f"{d['F1_macro_val']:.4f}")
        elif 'train_acc' in d:
            row_vals.append(f"~{d['train_acc']:.3f}*")
        else:
            row_vals.append("N/A")
    print(f"{model:<25} {row_vals[0]:>10} {row_vals[1]:>10} {row_vals[2]:>10}")

print("\n* train_acc en training completo (no validación) — solo referencia")
print()

# ──────────────────────────────────────────────────────────────────────────────
# 4. Baseline comparison (mayoría de clase desde gold de training)
# ──────────────────────────────────────────────────────────────────────────────
print("-" * 40)
print("BASELINE: mayoria de clase (referencia del concurso)")
print("-" * 40)
for subtask in [1, 2, 3]:
    baseline_path = os.path.join(
        BASE_PATH, 'evaluation', 'baselines',
        f'EXIST2025_training_task2_{subtask}_majority_class_hard.json'
    )
    gold_path = os.path.join(
        GOLD_DIR, f'EXIST2025_training_task2_{subtask}_gold_hard.json'
    )
    if os.path.exists(baseline_path) and os.path.exists(gold_path):
        with open(baseline_path) as f:
            base_preds = {r['id']: r['value'] for r in json.load(f)}
        with open(gold_path) as f:
            gold_data  = {r['id']: r['value'] for r in json.load(f)}

        common = [i for i in gold_data if i in base_preds]
        if common:
            y_true = [gold_data[i] for i in common]
            y_pred = [base_preds[i] for i in common]
            if isinstance(y_true[0], list):
                from sklearn.preprocessing import MultiLabelBinarizer
                mlb = MultiLabelBinarizer()
                yt = mlb.fit_transform(y_true)
                yp = mlb.transform(y_pred)
                f1 = f1_score(yt, yp, average='macro', zero_division=0)
            else:
                f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            print(f"  Task 2.{subtask}  Baseline majority F1-macro: {f1:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. Crear carpeta de submissions con el mejor modelo por subtarea
#    → sensor_fusion como modelo principal (sigue metodología del paper)
#    → tfidf_lr como baseline de comparación
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CREANDO CARPETA DE SUBMISSIONS")
print("=" * 60)

BEST_MODEL = 'sensor_fusion'

submission_map = {}
for subtask in [1, 2, 3]:
    for label_type in ['hard', 'soft']:
        src_name = f'{BEST_MODEL}_task2_{subtask}_{label_type}.json'
        dst_name = f'EXIST2025_test_task2_{subtask}_{label_type}.json'
        src_path = os.path.join(PRED_DIR, src_name)
        dst_path = os.path.join(SUB_DIR, dst_name)

        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            with open(dst_path) as f:
                n = len(json.load(f))
            print(f"  {dst_name}  ({n} records)  ← {BEST_MODEL}")
            submission_map[dst_name] = src_name
        else:
            print(f"  [FALTA] {src_name}")

# También copiar el TF-IDF como backup/comparación
print()
for subtask in [1, 2, 3]:
    for label_type in ['hard', 'soft']:
        src_name = f'tfidf_lr_task2_{subtask}_{label_type}.json'
        dst_name = f'EXIST2025_test_task2_{subtask}_{label_type}_baseline.json'
        src_path = os.path.join(PRED_DIR, src_name)
        dst_path = os.path.join(SUB_DIR, dst_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"  {dst_name}  (baseline)")

# ──────────────────────────────────────────────────────────────────────────────
# 6. Validar formato con el script oficial
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("VALIDACIÓN DE FORMATO (script oficial EXIST 2026)")
print("=" * 60)

import subprocess
eval_script = os.path.join(BASE_PATH, 'evaluation', 'exist2025_format_val_V0.2.py')

for subtask in [1, 2, 3]:
    pred_path = os.path.join(SUB_DIR, f'EXIST2025_test_task2_{subtask}_hard.json')
    if os.path.exists(pred_path) and os.path.exists(eval_script):
        result = subprocess.run(
            ['python', eval_script, '--input', pred_path],
            capture_output=True, text=True, timeout=30
        )
        status = "OK" if result.returncode == 0 else "ERROR"
        out = (result.stdout + result.stderr).strip()[:200]
        print(f"  Task 2.{subtask}: {status}")
        if out:
            print(f"    {out}")
    else:
        print(f"  Task 2.{subtask}: fichero o script no encontrado")

# ──────────────────────────────────────────────────────────────────────────────
# 7. Resumen de archivos generados
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("ARCHIVOS EN outputs/submissions/")
print("=" * 60)
for f in sorted(os.listdir(SUB_DIR)):
    path = os.path.join(SUB_DIR, f)
    with open(path) as fp:
        n = len(json.load(fp))
    print(f"  {f}  [{n} registros]")

print("\nEvaluación completada.")
print(f"Submissions listas en: {SUB_DIR}")
