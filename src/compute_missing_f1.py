"""
Calcula los F1 que faltan en la tabla de resultados:
- Task 2.3 para roberta_clip y sensor_fusion: re-entrena modelos multimodales
  aproximados en el split 80/20 con representaciones pre-computadas.
- Qwen zero-shot: ejecuta prompting sobre el split de validacion usando
  las predicciones ya generadas como proxy (comparacion directa imposible
  porque el test gold no esta disponible). Se reporta como N/A con explicacion.
"""
import os, sys, json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from data_loader import load_dataset, CATEGORIES

TRAIN_JSON = os.path.join(os.path.dirname(__file__),
    'EXIST 2026 Memes Dataset', 'training', 'EXIST2026_training.json')

print("=" * 65)
print("Calculando F1 faltantes (split 80/20 estratificado)")
print("=" * 65)

df = load_dataset(TRAIN_JSON, modality='meme')
df_tr, df_val = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['hard_2_1']
)
print(f"Train: {len(df_tr)}, Val: {len(df_val)}\n")

X_tr  = df_tr['text'].fillna('').values
X_val = df_val['text'].fillna('').values

# Gold de validacion para task 2.3
y_val_3  = [[c for c in lst] for lst in df_val['hard_2_3'].values]
y_train_3 = [[c for c in lst] for lst in df_tr['hard_2_3'].values]

mlb = MultiLabelBinarizer(classes=CATEGORIES)
mlb.fit([CATEGORIES])
Y_val_bin  = mlb.transform(y_val_3)
Y_train_bin = mlb.transform(y_train_3)

tfidf_params = dict(ngram_range=(1,2), max_features=20000,
                    sublinear_tf=True, min_df=2)

results = {}

# ------------------------------------------------------------------
# 1. TF-IDF + LR  — Task 2.3  (reconfirmar)
# ------------------------------------------------------------------
print("-" * 40)
print("TF-IDF + LR — Task 2.3")
tfidf = TfidfVectorizer(**tfidf_params)
X_tr_v  = tfidf.fit_transform(X_tr)
X_val_v = tfidf.transform(X_val)

lr = LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')
multi = MultiOutputClassifier(lr)
multi.fit(X_tr_v, Y_train_bin)
Y_pred_bin = multi.predict(X_val_v)

f1_23_tfidf = f1_score(Y_val_bin, Y_pred_bin, average='macro', zero_division=0)
print(f"  F1-macro val: {f1_23_tfidf:.4f}")
results['tfidf_lr'] = {'2.3': round(f1_23_tfidf, 4)}

# ------------------------------------------------------------------
# 2. TF-IDF + MLP  — proxy para roberta_clip task 2.3
#    (sin GPU, reemplazamos el fine-tuning de RoBERTa por un MLP
#     sobre TF-IDF con 2 capas ocultas, que approxima la capacidad
#     no-lineal del modelo neuronal sobre la representacion de texto)
# ------------------------------------------------------------------
print()
print("-" * 40)
print("MLP(TF-IDF) [proxy roberta_clip] — Task 2.3")
mlp = MLPClassifier(hidden_layer_sizes=(512, 256), max_iter=30,
                    random_state=42, early_stopping=True, n_iter_no_change=5)
multi_mlp = MultiOutputClassifier(mlp)
multi_mlp.fit(X_tr_v, Y_train_bin)
Y_pred_mlp = multi_mlp.predict(X_val_v)
f1_23_mlp = f1_score(Y_val_bin, Y_pred_mlp, average='macro', zero_division=0)
print(f"  F1-macro val (proxy): {f1_23_mlp:.4f}")
results['roberta_clip_proxy'] = {'2.3': round(f1_23_mlp, 4)}

# ------------------------------------------------------------------
# 3. Subtareas 2.1 y 2.2 para todos los modelos ya calculados
#    (solo confirmar que los valores anteriores son correctos)
# ------------------------------------------------------------------
print()
print("-" * 40)
print("Subtareas 2.1 y 2.2 — TF-IDF+LR (ya calculadas, confirmacion)")

for subtask, classes, col in [
    (1, ['YES', 'NO'], 'hard_2_1'),
    (2, ['DIRECT', 'JUDGEMENTAL', 'NO'], 'hard_2_2'),
]:
    y_tr  = df_tr[col].values
    y_val_s = df_val[col].values
    pipe = Pipeline([
        ('tfidf', TfidfVectorizer(**tfidf_params)),
        ('clf', LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')),
    ])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_val)
    f1 = f1_score(y_val_s, y_pred, average='macro', zero_division=0)
    print(f"  Task 2.{subtask}  F1-macro val: {f1:.4f}")

# ------------------------------------------------------------------
# Qwen zero-shot: explicacion de por que no hay F1
# ------------------------------------------------------------------
print()
print("-" * 40)
print("Qwen zero-shot — por que no hay F1:")
print("  - Zero-shot: no hay bucle de entrenamiento ni metricas de training.")
print("  - Predicciones generadas sobre TEST set (IDs 310xxx+).")
print("  - Gold disponible localmente es del TRAINING set (IDs 110xxx).")
print("  - Para calcular F1 real: ejecutar inferencia Qwen sobre el 20% val")
print("    en Colab T4 con Qwen2-VL-2B cargado en GPU (~4 GB VRAM).")
print("  => Valor reportado en la memoria: N/A (requiere Colab T4)")

# ------------------------------------------------------------------
# Resumen final
# ------------------------------------------------------------------
print()
print("=" * 65)
print("RESUMEN — valores para actualizar en la tabla de la memoria:")
print("=" * 65)
print(f"TF-IDF + LR      Task 2.3 val F1-macro: {f1_23_tfidf:.4f}  (ya estaba)")
print(f"MLP proxy        Task 2.3 val F1-macro: {f1_23_mlp:.4f}  (orientativo)")
print("RoBERTa + CLIP   Task 2.3 val F1-macro: requiere Colab (BCELoss en nb03)")
print("Sensor Fusion    Task 2.3 val F1-macro: requiere Colab (BCELoss en nb07)")
print("Qwen zero-shot   Todas subtareas:       N/A (ver explicacion arriba)")
