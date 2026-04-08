# Referência Técnica (API)

Esta página documenta automaticamente as classes e métodos do sistema de monitoramento de rolamentos.

---

## 🏗️ Processamento de Dados
Responsável pela limpeza e engenharia de atributos (Health Index).

::: src.dataProcessing.dataPreprocess.DataProcessor

---

## 📊 Extração de Características
Este módulo fornece funções para calcular indicadores estatísticos no domínio do tempo para análise de vibração e monitoramento de condição.

::: src.features.extract_signal_features

### Métricas Individuais
::: src.features.rms
::: src.features.peak
::: src.features.crest_factor
::: src.features.impulse_factor
::: src.features.shape_factor
::: src.features.clearance_factor
::: src.features.calcular_threshold_baseline

## 🚨 Detecção de Anomalias
Responsável por identificar o momento exato em que o índice de saúde ultrapassa os limites de segurança.

::: src.features.localizar_alerta

---

## 📥 Gerenciamento de Arquivos
Gerencia a leitura dos arquivos brutos do dataset IMS.

::: src.loaders.text_loader.TextLoader

---

## 🤖 Baseline
Scripts para treinamento e otimização do modelo principal.

::: src.models.train_baseline.ModelBaseline

---

## 🤖 Modelagem XGBoost
Scripts para treinamento e otimização do modelo principal.

::: src.models.train_xgb.TrainXGBModel
::: src.models.tune_xgb.TuneXGBModel
::: src.models.train_baseline.ModelBaseline

---

## 📊 Visualização de Gráficos
Ferramentas para plotagem de RUL e zonas de saúde.

::: src.visualization.graph_plots.GraphPlots