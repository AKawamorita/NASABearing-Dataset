import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.config import DATA_PROCESSED, MODELS_BASELINE, MODELS_METRICS, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE
from src.models.train_baseline import train_random_forest, evaluate_regression, save_model
from src.models.evaluate import save_metrics


def main():
    """
    Executa o pipeline completo de treino, avaliação e exportação do modelo baseline.

    Este script realiza as seguintes etapas:
    1. Carregamento dos dados processados (features extraídas dos rolamentos).
    2. Divisão do dataset em conjuntos de treino e teste baseada em configurações globais.
    3. Treinamento de um regressor Random Forest como marco inicial de performance.
    4. Avaliação quantitativa do modelo através de métricas de regressão.
    5. Persistência do modelo treinado e dos resultados das métricas em disco.

    Raises:
        FileNotFoundError: Caso o arquivo 'bearing_features.csv' não seja encontrado no diretório processado.
    """

    # Carregamento do dataset estruturado
    df = pd.read_csv(DATA_PROCESSED / "bearing_features.csv")

    # Separação de variáveis independentes (X) e alvo (y)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Divisão treino/teste garantindo reprodutibilidade via RANDOM_STATE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Treinamento do modelo de referência
    model = train_random_forest(X_train, y_train, random_state=RANDOM_STATE)
    
    # Extração de métricas (MAE, RMSE, R2) e predições
    metrics, preds = evaluate_regression(model, X_test, y_test)

    # Criação dos diretórios de saída caso não existam
    MODELS_BASELINE.mkdir(parents=True, exist_ok=True)
    MODELS_METRICS.mkdir(parents=True, exist_ok=True)

    # Salvamento dos artefatos do experimento
    save_model(model, MODELS_BASELINE / "random_forest.pkl")
    save_metrics(metrics, MODELS_METRICS / "baseline_metrics.json")

    print("Baseline treinado com sucesso.")
    print(metrics)


if __name__ == "__main__":
    main()