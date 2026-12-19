# Cat YuNet

Detector leve de cabeças de gatos (`cat_head`) baseado na arquitetura **YuNet-N**, com treinamento, avaliação e exportação implementados em paralelo em **PyTorch** e **TensorFlow/Keras**, além de pipelines de inferência em **ONNX** e **TFLite (FP32 e INT8)**.

## Visão Geral

- **Tarefa:** Detecção de objetos de classe única (`cat_head`)
- **Arquitetura:** `YuNetNDetector` (`YuNetBackbone` + `TFPN` + `YuNetHead`)
- **Entrada:** Imagem RGB `320×320` normalizada em `[0, 1]`
- **Saídas:** Mapas de predição `cls`, `bbox` e `obj` em 3 escalas (strides `8`, `16` e `32`)
- **Tamanho do modelo:** ~73,6k parâmetros (~166 KB quantizado em TFLite INT8 / ~304 KB em ONNX)

## Estrutura do Projeto

```text
Cat Yunet/
├── cat-dataset/                 # Download e preparação do dataset Kaggle (crawford/cat-dataset)
│   ├── cat-dataset-kaggle.ipynb # Notebook de download e validação dos dados
│   ├── kaggle-cat-dataset/      # Imagens organizadas em CAT_00..CAT_06
│   └── cat-labels/              # Anotações em formato YOLO (.txt: class cx cy w h)
├── Cat Yunet - v1/              # Implementação e treino em PyTorch
│   ├── YuNet_n_detect.py        # Arquitetura YuNet-N, dataset e augmentations
│   ├── YuNet_n_detect_utils.py  # YuNetYoloCriterion, pós-processamento (NMS) e avaliação mAP
│   ├── YuNet_n_classify.py      # Variante de classificador reutilizando o YuNetBackbone
│   ├── Cat Yunet - v1.ipynb     # Notebook completo de treino e avaliação
│   ├── best_yunet_n_detector.pt # Pesos treinados (366 KB)
│   └── metrics.csv              # Histórico de métricas por época
├── TF - Cat Yunet - v1/         # Port completo para TensorFlow/Keras + exportação TFLite
│   ├── YuNet_n_detect.py        # Arquitetura YuNet-N em Keras (NHWC)
│   ├── YuNet_n_detect_utils.py  # Loss, NMS, avaliação COCO mAP e utilitários
│   ├── YuNet_n_classify.py      # Classificador em Keras
│   ├── TF - Cat Yunet - v1.ipynb# Treino, avaliação e exportação TFLite (FP32 e INT8)
│   ├── best_yunet_n_detector.weights.h5
│   ├── yunet_n_detector_fp32.tflite
│   ├── yunet_n_detector_int8.tflite
│   └── metrics.csv
├── inference-teste/             # Exportação ONNX e inferência em imagens externas
│   ├── export_onnx.py           # Converte best_yunet_n_detector.pt -> best_yunet_n_detector.onnx
│   ├── onnx_inference.py        # Inferência via ONNX Runtime (CPU) nas imagens em images/
│   ├── main.ipynb               # Inferência interativa com PyTorch
│   ├── best_yunet_n_detector.pt
│   ├── best_yunet_n_detector.onnx
│   ├── images/                  # Imagens de entrada para teste
│   └── results/                 # Imagens com bounding boxes desenhadas
└── libfacedetection.train/      # Clone do repositório oficial YuNet (referência)
```

## Dataset e Treinamento

- **Fonte:** `crawford/cat-dataset` (Kaggle), com 9.936 imagens anotadas no formato YOLO (`0 cx cy w h` normalizado).
- **Split:** 7.988 treino | 1.004 validação | 944 teste.
- **Hiperparâmetros principais (v1):**
  - Resolução: `320×320`
  - Épocas: `10` | Batch size: `4`
  - Otimizador: `AdamW` (`lr = 1e-3`, `min_lr = 1e-7`, `weight_decay = 1e-4`) com `CosineAnnealingLR` / `CosineDecay`
  - Regularização: `dropout_p = 0.10`, augmentations fotométricas conservadoras (`ConservativePhotometricAugmentation`) e geométricas (Albumentations)
  - Loss: `YuNetYoloCriterion`

## Resultados (Conjunto de Teste)

| Modelo / Formato | mAP@50:95 | mAP@50 | mAP@75 | Tamanho do Arquivo |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch (`.pt`) | `0.6899` | `0.9684` | `0.8264` | 366,1 KB |
| TensorFlow (`.weights.h5`) | `0.6726` | `0.9668` | `0.8212` | 618,5 KB |
| TFLite FP32 (`.tflite`) | `0.6726` | `0.9668` | `0.8212` | 317,3 KB |
| TFLite INT8 (`.tflite`) | `0.6702` | `0.9671` | `0.8243` | 165,9 KB |
| ONNX (`.onnx`, exportado do PyTorch) | — | — | — | 303,8 KB |

### Curvas de Treinamento (PyTorch)

| Loss (Treino vs. Validação) | Validação mAP@50 |
| :---: | :---: |
| ![Curva de Loss](Cat%20Yunet%20-%20v1/loss_curve.png) | ![Curva de mAP50](Cat%20Yunet%20-%20v1/map50_curve.png) |

### Detecções no Conjunto de Teste (`threshold = 0.40`)

![Detecções no conjunto de teste](Cat%20Yunet%20-%20v1/test_detections_threshold_040.png)

### Exemplos de Inferência (ONNX em Imagens Externas)

| Exemplo 1 | Exemplo 2 | Exemplo 3 |
| :---: | :---: | :---: |
| ![Inferência ONNX 1](inference-teste/results/HU3a4xtb0AA-Bpy.jpeg.png) | ![Inferência ONNX 2](inference-teste/results/HU6m3y0XYAEGdoU.jpeg.png) | ![Inferência ONNX 3](inference-teste/results/HU-QZaEWYAAFvAB.jpeg.png) |

## Como Usar

### 1. Preparar o Dataset
Execute o notebook `cat-dataset/cat-dataset-kaggle.ipynb` para baixar e validar as imagens e os arquivos de labels.

### 2. Treinar e Avaliar
- **PyTorch:** abra e execute `Cat Yunet - v1/Cat Yunet - v1.ipynb`.
- **TensorFlow/Keras + TFLite:** abra e execute `TF - Cat Yunet - v1/TF - Cat Yunet - v1.ipynb` (gera também os arquivos `yunet_n_detector_fp32.tflite` e `yunet_n_detector_int8.tflite`).

### 3. Exportar para ONNX e Rodar Inferência
A partir da pasta `inference-teste/`:

```bash
# Exportar checkpoint PyTorch para ONNX (opset 17, entrada 1x3x320x320)
python export_onnx.py

# Rodar inferência com ONNX Runtime nas imagens em inference-teste/images/
python onnx_inference.py
```

Os resultados visualizados são salvos em `inference-teste/results/`.
