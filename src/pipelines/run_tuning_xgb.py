import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from src.config.config import DATA_PROCESSED, MODELS_TUNED, MODELS_METRICS, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE
from src.models.tune_xgb import tune_xgb, save_best_model, save_best_params
from src.models.evaluate import save_metrics


def main():
    """
    Executa o pipeline de otimização de hiperparâmetros para o modelo XGBoost.

    Este script é o ponto central para o ajuste fino (tuning) do modelo. Ele realiza:
    1. O carregamento das features estruturadas do 'Bearing Dataset'.
    2. A divisão dos dados em treino e teste para validação da generalização.
    3. A execução do GridSearchCV para encontrar a melhor combinação de parâmetros.
    4. O cálculo de métricas de erro (MAE, RMSE) e coeficiente de determinação (R2).
    5. A exportação dos melhores parâmetros (JSON), do modelo (PKL) e das métricas.

    As configurações de caminhos e hiperparâmetros base são importadas do módulo `src.config`.
    """

    # Carregamento dos dados processados
    df = pd.read_csv(DATA_PROCESSED / "bearing_features.csv")

    # Definição das variáveis preditoras e do alvo (RUL)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Divisão consistente do dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Início do processo de Tuning (Busca por melhores parâmetros)
    grid = tune_xgb(X_train, y_train)

    # Extração do melhor modelo encontrado pela busca em grelha
    best_model = grid.best_estimator_
    preds = best_model.predict(X_test)

    # Consolidação das métricas de performance no conjunto de teste
    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
        "R2": float(r2_score(y_test, preds))
    }

    # Garantia de existência dos diretórios de saída
    MODELS_TUNED.mkdir(parents=True, exist_ok=True)
    MODELS_METRICS.mkdir(parents=True, exist_ok=True)

    # Persistência dos artefatos do experimento
    save_best_model(best_model, MODELS_TUNED / "best_xgb_model.pkl")
    save_best_params(grid.best_params_, "best_xgb_params.json")
    save_metrics(metrics, MODELS_METRICS / "tuning_xgb_metrics.json")

    print("Tuning do XGBoost concluído com sucesso.")
    print(f"Melhores Parâmetros: {grid.best_params_}")
    print(f"Métricas: {metrics}")


if __name__ == "__main__":
    main()
