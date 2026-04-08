import json
import joblib
from xgboost import XGBRegressor

from src.config.config import MODELS_TUNED, MODELS

class TrainXGBModel :

    """
    Orquestra o treino do modelo final XGBoost utilizando hiperparâmetros otimizados.

    Esta classe lida com o carregamento de configurações de grelha (grid search),
    treino do regressor e a persistência do modelo em disco.
    """
    @staticmethod
    def train_xgb(X_train, y_train, random_state=42):
        """
        Treina o XGBRegressor com os melhores parâmetros guardados em JSON.

        Args:
            X_train (pd.DataFrame): Matriz de características para treino.
            y_train (pd.Series): Vetor alvo (RUL).
            random_state (int): Semente para garantir reprodutibilidade.

        Returns:
            XGBRegressor: O modelo treinado pronto para predição.
        """        
        param_grid = TrainXGBModel.load_best_params(MODELS_TUNED / "best_xgb_params.json")
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1
        )

        model = XGBRegressor(
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
                **param_grid)

        model.fit(X_train, y_train)
        return model



    @staticmethod
    def load_best_params(path):
        """
        Carrega os melhores hiperparâmetros de um ficheiro JSON.

        Args:
            path (Path/str): Caminho para o diretorio de parâmetros.

        Returns:
            dict: Dicionário com as configurações do modelo.
        """
        path_params = MODELS_TUNED / path
        with open(path_params, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def save_best_model(model, path):
        """
        Salva o modelo treinado em formato binário (.pkl ou .joblib).

        Args:
            model: Objeto do modelo treinado.
            path (str): Caminho de destino para gravação.
        """
        path_params = MODELS / path
        joblib.dump(model, path_params)

    @staticmethod
    def load_best_model(path):
        """
        Carrega um modelo previamente salvo.

        Args:
            path (str): Caminho do diretorio do modelo.

        Returns:
            object: Modelo carregado.
        """
        return joblib.load(path)