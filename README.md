# Classificação de Pneumonia em Radiografias Torácicas utilizando CNNs e Transfer Learning

**Amanda Arruda Melo Silva**  
Introdução à Aprendizagem Profunda 2026.2  
Centro de Informática (CIn) - Universidade Federal de Pernambuco (UFPE)

## Sobre o projeto

O objetivo deste trabalho é classificar radiografias torácicas em duas classes (NORMAL e PNEUMONIA) utilizando Redes Neurais Convolucionais (CNNs) e Transfer Learning. A arquitetura escolhida foi a EfficientNet-B0, inicializada com pesos pré-treinados e ajustada por Fine-Tuning para a tarefa de classificação binária.

Além do treinamento, o projeto inclui análise exploratória dos dados, deduplicação, validação cruzada, análise de erros, avaliação da calibração e visualização de mapas de ativação com Grad-CAM.

## Dataset

A base utilizada contém 5.856 radiografias torácicas.

| Conjunto | Imagens |
| --- | ---: |
| Treinamento | 5.232 |
| Teste | 624 |
| Total | 5.856 |

| Classe | Antes da deduplicação | Após a deduplicação |
| --- | ---: | ---: |
| NORMAL (0) | 1.349 | 1.217 |
| PNEUMONIA (1) | 3.883 | 3.816 |
| Total | 5.232 | 5.033 |

Os dados são do dataset [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), associado ao trabalho de Kermany et al. (2018).

## Metodologia

1. **Análise exploratória:** distribuição das classes e comparação de dimensões e intensidades das imagens em amostras de treino e teste.
2. **Deduplicação:** remoção de 26 duplicatas exatas por MD5 e de 173 imagens por agrupamento com pHash (distância de Hamming ≤ 4). A comparação MD5 entre o treino deduplicado e o teste não identificou arquivos em comum.
3. **Validação cruzada:** StratifiedGroupKFold com cinco folds, utilizando os identificadores dos clusters de pHash. Após a deduplicação, cada grupo possui uma imagem; os identificadores não correspondem a pacientes.
4. **Pré-processamento:** leitura em escala de cinza, conversão para três canais, resize para 256 × 256 e normalização do ImageNet. No treino, são aplicados flip horizontal, pequenos deslocamentos, variações de escala, rotações de até 5° e ajustes de brilho e contraste. Na validação, não há augmentations.
5. **Treinamento:** Fine-Tuning de todos os parâmetros da EfficientNet-B0, com seleção do checkpoint de maior ROC-AUC na validação de cada fold.
6. **Avaliação:** agregação das predições Out-of-Fold (OOF), curva ROC, matriz de confusão, análise de erros, Brier Score e Reliability Diagram.
7. **Interpretabilidade:** Grad-CAM na camada `conv_head`, utilizando o checkpoint do fold 0 para visualizar exemplos de verdadeiros e falsos positivos e negativos. Os mapas não são necessariamente produzidos pelo modelo responsável pela predição OOF exibida.
8. **Inferência:** Test-Time Augmentation (TTA) com imagem original, flip horizontal e flip vertical. As probabilidades das três versões são promediadas por modelo e combinadas em um ensemble dos cinco folds, ponderado pelo ROC-AUC de validação de cada fold.

### Arquitetura e configuração experimental

| Parâmetro | Configuração |
| --- | --- |
| Arquitetura | EfficientNet-B0 |
| Modelo timm | `tf_efficientnet_b0_ns` |
| Pré-treinamento | ImageNet / Noisy Student |
| Parâmetros | 4.008.829 |
| Entrada | 3 × 256 × 256 |
| Saída | 1 logit (sigmoid na inferência) |
| Loss | BCEWithLogitsLoss |
| pos_weight | 0.3189 (N_NORMAL / N_PNEUMONIA) |
| Otimizador | AdamW |
| Learning Rate inicial | 0.001 |
| Weight Decay | 0.0001 |
| Batch Size | 32 |
| DataLoader workers | 4 |
| Épocas | Até 12 por fold |
| Early Stopping | Patience = 5 |
| Scheduler | ReduceLROnPlateau (factor = 0.5, patience = 2) |
| Folds | 5 |
| Seed | 42 |
| Métrica de seleção | ROC-AUC |

## Resultados

### Validação cruzada

| Fold | ROC-AUC |
| --- | ---: |
| 0 | 0.99975 |
| 1 | 0.99984 |
| 2 | 0.99951 |
| 3 | 0.99978 |
| 4 | 0.99986 |
| **Média ± desvio padrão** | **0.99975 ± 0.00012** |

### Avaliação Out-of-Fold

| Métrica | Resultado |
| --- | ---: |
| ROC-AUC | 0.99953 |
| Acurácia | 99,09% |
| Precisão* | 99,63% |
| Sensibilidade (Recall)* | 99,16% |
| Especificidade* | 98,85% |
| F1-Score* | 99,40% |
| Brier Score | 0.0070 |

\* Métricas derivadas da matriz de confusão registrada no notebook.

### Matriz de confusão (threshold = 0.5)

| Classe real / Predição | NORMAL | PNEUMONIA |
| --- | ---: | ---: |
| NORMAL | 1.203 | 14 |
| PNEUMONIA | 32 | 3.784 |

Das 5.033 imagens, 4.987 foram classificadas corretamente. Foram identificados 24 casos de baixa confiança, com probabilidades entre 0.35 e 0.65.

### Inferência no conjunto de teste

O ensemble com TTA gerou probabilidades para as 624 imagens de teste. Foram obtidas 444 predições acima de 0.5 (PNEUMONIA) e 180 iguais ou abaixo de 0.5 (NORMAL). As probabilidades foram exportadas para `submission.csv`.

Essas contagens não representam métricas de desempenho, pois os rótulos do teste não estão disponíveis no formato utilizado.

## Como executar

O notebook foi desenvolvido em Python com PyTorch no Google Colab, utilizando GPU CUDA.

1. Abra `Pneumonia_Detection_with_Deep_Learning_Amanda_Arruda.ipynb` no Google Colab.
2. Selecione um ambiente com GPU.
3. Execute a célula de instalação das dependências:

```bash
pip install -q timm albumentations==1.4.6 opencv-python-headless imagehash grad-cam
```

O notebook também utiliza PyTorch, NumPy, Pandas, Matplotlib, Seaborn, Pillow, tqdm e scikit-learn.

4. Monte o Google Drive e organize a versão dos dados utilizada nos experimentos conforme a estrutura esperada pelo código:

```text
/content/drive/MyDrive/chest-xray-pneumonia/
├── train.csv
├── test.csv
├── train/
│   └── train/
│       ├── NORMAL/
│       └── PNEUMONIA/
└── test_images/
    └── test_images/
```

O `train.csv` deve conter as colunas `id` (nome do arquivo) e `label` (0 ou 1). O `test.csv` deve conter a coluna `id`. A versão pública de referência do Kaggle não possui diretamente essa mesma organização; para utilizá-la, seria necessário adaptar a estrutura e os CSVs.

5. Execute as células sequencialmente. O treinamento salva os melhores checkpoints na pasta `models/`, com nomes no formato `tf_efficientnet_b0_ns_fold{fold}_best.pth`. A inferência completa requer os cinco checkpoints e os AUCs de validação correspondentes.

### Organização do notebook

| Seção | Conteúdo |
| --- | --- |
| 0 | Setup |
| 1 | Paths e leitura dos CSVs |
| 2 | EDA — Análise Exploratória dos Dados |
| 3 | Deduplicação: MD5 exato + pHash |
| 4 | StratifiedGroupKFold |
| 5 | Transformações no treino, validação e TTA |
| 6 | Dataset CXR |
| 7 | Backbone — EfficientNet B0 |
| 8 | Loop de treinamento |
| 9 | Treinamento EfficientNet-B0 em todos os folds |
| 10 | Resumo |
| 11 | Curvas de treinamento |
| 12 | Análise OOF (Out-of-Fold) |
| 13 | Análise de erros |
| 14 | Calibração — Brier Score e Reliability Diagram |
| 15 | Interpretabilidade — Grad-CAM |
| 16 | Inferência com TTA |
| 17 | Geração do arquivo de submissão |

## Limitações

Os grupos de pHash não garantem independência por paciente. Os checkpoints são selecionados pelo desempenho nos mesmos folds utilizados para a avaliação OOF; portanto, essas métricas não equivalem a uma avaliação em teste independente. O Brier Score e o Reliability Diagram avaliam as probabilidades produzidas, sem aplicar um método adicional de calibração. O efeito isolado do TTA, incluindo o flip vertical, não foi avaliado.

## Referências

- Kermany et al. (2018). [Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning](https://doi.org/10.1016/j.cell.2018.02.010). Cell.
- Tan e Le (2019). [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946). ICML.
- Xie et al. (2020). [Self-Training with Noisy Student Improves ImageNet Classification](https://arxiv.org/abs/1911.04252). CVPR.
- Loshchilov e Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). ICLR.
- Guo et al. (2017). [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). ICML.
- Selvaraju et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391). ICCV.
