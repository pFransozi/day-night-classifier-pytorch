# Day vs Night Classifier (PyTorch) — BDD100K + Toy Dataset

Projeto de prática em visão computacional para **classificação binária Day vs Night**, com foco em **reprodutibilidade** e **análise baseada em evidências**.

O repositório inclui:
- **Baseline explicável**: classificação por luminância global (brightness)
- **CNN leve**: **MobileNetV3-Small**
  - opção `torchvision` (modelo oficial)
  - opção `scratch` (implementação própria)
- **Avaliação completa**: métricas, **confusion matrix**, **error analysis** (top erros “confiantes”)
- **Learning curve**: desempenho vs tamanho do conjunto de treino
- Suporte a dois datasets:
  - `day_night_images` (toy dataset, fácil de validar pipeline)
  - `BDD100K` (mais robusto, rótulos via `attributes.timeofday`)

---

## Estrutura do repositório

```
.
├── data/
│   ├── raw/
│   │   ├── bdd100k/
│   │   └── day_night_images/
│   ├── splits_bdd100k.csv
│   └── splits_dayandnight.csv
├── results/
│   ├── checkpoints/
│   ├── figures/
│   └── metrics/
├── src/
│   ├── baseline_brightness.py
│   ├── dataset.py
│   ├── eval.py
│   ├── learning_curve.py
│   ├── mobilenetv3_small_scratch.py
│   ├── models.py
│   ├── prepare_splits.py
│   ├── prepare_splits_bdd100k.py
│   ├── report.py
│   ├── train.py
│   └── utils.py
├── requirements.txt
└── README.md
```

---

## Setup

Crie um ambiente virtual e instale dependências:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Datasets

### 1) Toy dataset: `data/raw/day_night_images/`
Dataset simples separado em `train/` e `test/`, e dentro de cada um com as classes `day/` e `night/`.  
Útil para validar rapidamente pipeline, gráficos e sanity checks.

### 2) BDD100K: `data/raw/bdd100k/`
Usa o atributo `attributes.timeofday` para rotular:
- `daytime` → `day (0)`
- `night` → `night (1)`

Para manter o problema estritamente binário, valores como `dawn/dusk` e `undefined` são excluídos.

Layout típico esperado (pode variar conforme o download):
```
data/raw/bdd100k/
  images/100k/train/*.jpg
  images/100k/val/*.jpg
  labels/
    bdd100k_labels_images_train.json
    bdd100k_labels_images_val.json
```

---

## Gerar CSV de splits

O pipeline trabalha com CSV contendo `path`, `label`, `split` (e campos auxiliares quando aplicável).

### Toy dataset → `data/splits_dayandnight.csv`
```bash
python -m src.prepare_splits   --data-root data/raw/day_night_images   --out-csv data/splits_dayandnight.csv
```

### BDD100K → `data/splits_bdd100k.csv`
```bash
python -m src.prepare_splits_bdd100k   --raw-root data/raw/bdd100k   --out-csv data/splits_bdd100k.csv
```

---

## Treinamento (MobileNetV3-Small)

O `train.py` aceita:

- `--csv` caminho do CSV (default: `data/splits.csv`)
- `--epochs` (default: `3`)
- `--lr` (default: `1e-4`)
- `--batch` (default: `32`)
- `--img_size` (default: `224`)
- `--seed` (default: `42`)
- `--device` (`auto`, `cpu`, `cuda`)
- `--model` `torchvision` ou `scratch`
- `--pretrained` (usar pesos ImageNet; recomendado para `torchvision`)
- `--freeze_backbone` (congela backbone e treina só o head)
- `--tag` sufixo para nomear artefatos de saída

### Treino recomendado (BDD100K, transfer learning)
```bash
python -m src.train   --csv data/splits_bdd100k.csv   --model torchvision   --pretrained   --epochs 3   --batch 32   --lr 1e-4   --tag bdd100k_tl
```

### Treino rápido (congelando backbone)
```bash
python -m src.train   --csv data/splits_bdd100k.csv   --model torchvision   --pretrained   --freeze_backbone   --epochs 3   --batch 32   --lr 1e-3   --tag bdd100k_head
```

### Treino usando implementação scratch
```bash
python -m src.train   --csv data/splits_bdd100k.csv   --model scratch   --epochs 5   --batch 32   --lr 1e-3   --tag bdd100k_scratch
```

Artefatos de saída (geralmente):
- `results/checkpoints/` (checkpoint do melhor modelo)
- `results/metrics/` (métricas do treino/val/test)

---

## Baseline (Brightness)

Baseline explicável baseado em luminância global. Útil para entender o quanto o problema é resolvível por um “sinal simples” antes de deep learning.

BDD100K:
```bash
python -m src.baseline_brightness --csv data/splits_bdd100k.csv
```

Toy dataset:
```bash
python -m src.baseline_brightness --csv data/splits_dayandnight.csv
```

Saídas típicas:
- `results/metrics/*brightness*.json`
- `results/figures/confusion_*brightness*.png`
- `results/figures/errors_*brightness*.png`

---

## Avaliação e Error Analysis

Gera métricas e figuras (confusion matrix e grid de erros).

BDD100K:
```bash
python -m src.eval --csv data/splits_bdd100k.csv
```

Toy dataset:
```bash
python -m src.eval --csv data/splits_dayandnight.csv
```

Saídas típicas:
- `results/figures/confusion_*.png`
- `results/figures/errors_*.png`
- `results/metrics/eval_*.json`

**Error analysis** costuma revelar casos ambíguos como:
- noite com iluminação artificial intensa (parece dia)
- dia subexposto / sombras densas (parece noite)
- transições (amanhecer/entardecer) e cenários extremos

---

## Learning Curve

Executa treinos com subconjuntos do treino e mede desempenho no teste, gerando a curva “tamanho do treino vs desempenho”.

BDD100K:
```bash
python -m src.learning_curve --csv data/splits_bdd100k.csv
```

Toy dataset:
```bash
python -m src.learning_curve --csv data/splits_dayandnight.csv
```

Saídas típicas:
- `results/figures/learning_curve*.png`
- `results/metrics/learning_curve*.csv` ou `.json`

---

## Relatório

O script `report.py` é usado para consolidar resultados:

```bash
python -m src.report --csv data/splits_bdd100k.csv
```

---