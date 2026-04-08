import json
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV

from src.config.config import MODELS_TUNED

class TuneXGBModel :

    """
    Executa a otimização de hiperparâmetros para o modelo XGBoostRegressor.

    Utiliza a técnica de GridSearchCV para encontrar a combinação ideal de 
    parâmetros que minimiza o erro de predição do RUL.
    """
    @staticmethod
    def tune_xgb(x_train, y_train, cv=3, scoring="neg_mean_absolute_error"):
        """
        Realiza a busca em grelha (Grid Search) sobre o espaço de parâmetros definido.

        Testa combinações de n_estimators, max_depth, learning_rate e subsample.

        Args:
            x_train (pd.DataFrame): Dados de treino.
            y_train (pd.Series): Alvo de treino.
            cv (int): Número de dobras para a validação cruzada (Cross-Validation).
            scoring (str): Métrica de avaliação para a escolha do melhor modelo.

        Returns:
            GridSearchCV: O objeto do Grid Search após o ajuste aos dados.
        """
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )

        param_grid = {
            "n_estimators": [100, 150, 200],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0]
        }

        grid = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            verbose=2,
            n_jobs=-1
        )

        grid.fit(x_train, y_train)
        return grid

    @staticmethod
    def save_best_params(best_params, path):
        """
        Exporta os melhores parâmetros encontrados pelo Grid Search para um JSON.

        Args:
            best_params (dict): Dicionário retornado por grid.best_params_.
            path (str): Nome/Caminho da pasta de saída.
        """
        path_params = MODELS_TUNED / path
        with open(path_params, "w", encoding="utf-8") as f:
            json.dump(best_params, f, indent=4)

    