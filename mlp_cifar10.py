"""
mlp_cifar10.py
Treina 5 classificadores MLP no CIFAR-10, salva:
 - matrizes de confusão (PNG)
 - relatórios de classificação (CSV)
 - summary_metrics.csv com accuracy/precision/recall/f1
Ajuste EPOCHS/BATCH_SIZE se necessário.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import pandas as pd

# Diretório de saída
OUTDIR = "results"
os.makedirs(OUTDIR, exist_ok=True)

class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

# Carregar CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

# Normalizar e achatar (MLP trabalha com vetores)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
input_dim = int(np.prod(x_train.shape[1:]))
x_train_flat = x_train.reshape((x_train.shape[0], input_dim))
x_test_flat = x_test.reshape((x_test.shape[0], input_dim))

y_train_ohe = keras.utils.to_categorical(y_train, 10)
y_test_ohe = keras.utils.to_categorical(y_test, 10)

# Configurações dos 5 modelos
models_configs = [
    {"name":"Model_A_1hidden_512_relu", "layers":[512], "activation":"relu"},
    {"name":"Model_B_2hidden_512_256_relu", "layers":[512,256], "activation":"relu"},
    {"name":"Model_C_2hidden_256_128_tanh", "layers":[256,128], "activation":"tanh"},
    {"name":"Model_D_3hidden_512_256_128_relu", "layers":[512,256,128], "activation":"relu"},
    {"name":"Model_E_2hidden_512_512_sigmoid", "layers":[512,512], "activation":"sigmoid"}
]

def build_mlp(input_dim, hidden_layers, activation, dropout=0.25):
    model = models.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for units in hidden_layers:
        model.add(layers.Dense(units, activation=activation))
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation='softmax'))
    return model

# Hiperparâmetros (ajuste se precisar)
EPOCHS = 6       # aumente para 20-50 se tiver tempo e recursos
BATCH_SIZE = 256

results = []

for cfg in models_configs:
    print(f"\n=== Treinando {cfg['name']} ===")
    model = build_mlp(input_dim, cfg["layers"], cfg["activation"], dropout=0.3)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train_flat, y_train_ohe, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1, verbose=2)
    
    # Avaliação
    test_loss, test_acc = model.evaluate(x_test_flat, y_test_ohe, verbose=0)
    y_pred_proba = model.predict(x_test_flat, batch_size=512, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Matriz de confusão e métricas
    cm = confusion_matrix(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    acc = accuracy_score(y_test, y_pred)
    
    # Salvar matriz de confusão (PNG)
    fig, ax = plt.subplots(figsize=(6,6))
    cax = ax.matshow(cm)
    ax.set_title(f'Confusion Matrix - {cfg["name"]}', pad=20)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(class_names, rotation=45, ha='left')
    ax.set_yticklabels(class_names)
    plt.colorbar(cax)
    fig.tight_layout()
    figpath = os.path.join(OUTDIR, f'{cfg["name"]}_confusion.png')
    fig.savefig(figpath)
    plt.close(fig)
    
    # Salvar modelo (opcional)
    model_path = os.path.join(OUTDIR, f'{cfg["name"]}.h5')
    model.save(model_path)
    
    # Salvar relatório por classe (CSV)
    rep = classification_report(y_test, y_pred, target_names=class_names, zero_division=0, output_dict=True)
    rep_df = pd.DataFrame(rep).transpose()
    rep_csv = os.path.join(OUTDIR, f'{cfg["name"]}_classification_report.csv')
    rep_df.to_csv(rep_csv)
    
    results.append({
        "name": cfg["name"],
        "layers": "-".join(map(str,cfg["layers"])),
        "activation": cfg["activation"],
        "accuracy": float(acc),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "confusion_path": figpath,
        "model_path": model_path,
        "report_csv": rep_csv
    })

# Salvar resumo
results_df = pd.DataFrame(results)
summary_csv = os.path.join(OUTDIR, 'summary_metrics.csv')
results_df.to_csv(summary_csv, index=False)

print("\nTreinamento finalizado. Resultados salvos em:", OUTDIR)
print(results_df[["name","accuracy","precision_macro","recall_macro","f1_macro"]].to_string(index=False))