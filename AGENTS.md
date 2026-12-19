# AGENTS.md

Guia de contexto e convenções para agentes atuando neste repositório (**Cat YuNet**).

## Resumo do Repositório

Este workspace contém um projeto de detecção de cabeças de gatos (`cat_head`, 1 classe, entrada `320×320`) baseado na arquitetura **YuNet-N**, mantido em duas implementações paralelas — **PyTorch** e **TensorFlow/Keras** — além de scripts de exportação/inferência em **ONNX** e **TFLite**.

## Mapa de Diretórios

- `Cat Yunet - v1/`: Implementação de referência em **PyTorch** (NCHW).
  - `YuNet_n_detect.py`: `ConvDPUnit`, `ConvHead`, `Conv4LayerBlock`, `YuNetBackbone`, `TFPN`, `YuNetHead`, `YuNetNDetector`, dataset e augmentations.
  - `YuNet_n_detect_utils.py`: `YuNetYoloCriterion`, decodificação/pós-processamento (`postprocess_yunet_outputs`, NMS) e avaliação mAP.
  - `YuNet_n_classify.py`: Classificador simples sobre `YuNetBackbone`.
  - `Cat Yunet - v1.ipynb`: Pipeline principal de treino (10 épocas) e avaliação.
- `TF - Cat Yunet - v1/`: Port correspondente em **TensorFlow/Keras** (NHWC).
  - `YuNet_n_detect.py` e `YuNet_n_detect_utils.py`: Espelham a lógica e hiperparâmetros da versão PyTorch com camadas serializáveis `@tf.keras.utils.register_keras_serializable(package="YuNet")`.
  - `TF - Cat Yunet - v1.ipynb`: Treino, avaliação e exportação TFLite (`yunet_n_detector_fp32.tflite` e `yunet_n_detector_int8.tflite`).
- `inference-teste/`: Exportação ONNX e testes de inferência standalone.
  - `export_onnx.py`: Importa `YuNetNDetector` de `../Cat Yunet - v1` via `sys.path` e exporta `best_yunet_n_detector.onnx` (opset 17, entrada `images` `[1, 3, 320, 320]`, 9 saídas `cls/bbox/obj` nos strides `8, 16, 32`).
  - `onnx_inference.py`: Roda inferência com `onnxruntime` usando `postprocess_yunet_outputs` de `../Cat Yunet - v1` e salva imagens anotadas em `results/`.
  - `main.ipynb`: Teste de inferência em PyTorch.
- `cat-dataset/`: Imagens (`kaggle-cat-dataset/`) e anotações YOLO (`cat-labels/`, formato `class_id cx cy w h` normalizado).
- `libfacedetection.train/`: Clone upstream de referência da arquitetura YuNet original.

## Convenções e Regras de Trabalho

1. **Paridade PyTorch ↔ TensorFlow:**
   - Ao alterar arquitetura, pré-processamento, loss (`YuNetYoloCriterion`), pós-processamento (`postprocess_yunet_outputs`) ou hiperparâmetros em `Cat Yunet - v1/`, verifique se a mudança também deve ser refletida em `TF - Cat Yunet - v1/` (respeitando NCHW em PyTorch vs. NHWC em TensorFlow).
2. **Contrato de Entrada/Saída do Modelo:**
   - Entrada: RGB `320×320` escalada para `[0, 1]` (`float32`).
   - Saídas: tupla `(cls_preds, bbox_preds, obj_preds)` com 3 tensores cada (strides `8`, `16`, `32`). No ONNX, as saídas são nomeadas `cls_8`, `cls_16`, `cls_32`, `bbox_8`, `bbox_16`, `bbox_32`, `obj_8`, `obj_16`, `obj_32`.
   - Qualquer alteração nos nomes ou ordem das saídas exige atualizar `inference-teste/export_onnx.py`, `inference-teste/onnx_inference.py` e o `TFLiteExportModule` em `TF - Cat Yunet - v1/TF - Cat Yunet - v1.ipynb`.
3. **Dependência entre Pastas:**
   - `inference-teste/export_onnx.py` e `inference-teste/onnx_inference.py` adicionam `../Cat Yunet - v1` ao `sys.path`. Não renomeie `Cat Yunet - v1/` nem mova `YuNet_n_detect.py` / `YuNet_n_detect_utils.py` sem atualizar esses imports.
4. **Diretórios Somente Leitura / Não Modificar:**
   - Não edite `libfacedetection.train/` (referência externa) nem `inference-teste/venv/` (ambiente virtual).
   - Não modifique ou apague arquivos de dados em `cat-dataset/kaggle-cat-dataset/` ou `cat-dataset/cat-labels/` sem solicitação explícita.
   - Evite sobrescrever checkpoints treinados (`.pt`, `.weights.h5`, `.onnx`, `.tflite`) e gráficos de runs anteriores sem confirmação.
5. **Idioma:**
   - Documentação e comentários voltados ao usuário podem ser escritos em português (pt-BR); identificadores de código e nomes de classes/funções seguem inglês.
