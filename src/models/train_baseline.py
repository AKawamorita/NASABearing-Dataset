
from sklearn.linear_model import Ridge
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

class ModelBaseline:
    """
    Gerencia o treinamento e avaliação de modelos de baseline para regressão de RUL.

    Esta classe encapsula a criação de modelos Ridge e RandomForest para estabelecer 
    marcos de comparação de performance.
    """

    @staticmethod
    def train_ridge (x_train, y_train, random_state=42):
        """
        Treina um modelo de regressão linear Ridge (L2 Regularization).

        Args:
            x_train (pd.DataFrame ou np.array): Dados de treino.
            y_train (pd.Series ou np.array): Variável alvo (RUL).
            random_state (int): Semente para reprodutibilidade.

        Returns:
            sklearn.linear_model.Ridge: O modelo treinado.
        """
        model = Ridge(
                    alpha=1.0,
                    random_state=random_state)
        model.fit(x_train, y_train)
        return model        

    @staticmethod
    def train_random_forest(x_train, y_train, random_state=42):
        """
        Treina um modelo de floresta aleatória (Random Forest Regressor).

        Args:
            x_train (pd.DataFrame ou np.array): Dados de treino.
            y_train (pd.Series ou np.array): Variável alvo (RUL).
            random_state (int): Semente para reprodutibilidade.

        Returns:
            sklearn.ensemble.RandomForestRegressor: O modelo treinado.
        """
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        model.fit(x_train, y_train)
        return model
    
    @staticmethod
    def evaluate_regression(model, x_test, y_test):
        """
        Calcula as principais métricas de erro para modelos de regressão.

        Args:
            model: O modelo treinado para avaliação.
            x_test (pd.DataFrame ou np.array): Dados de teste.
            y_test (pd.Series ou np.array): Valores reais de teste.

        Returns:
            tuple: (dict, np.array) contendo o dicionário de métricas (MAE, RMSE, R2) 
                e o array de predições.
        """
        preds = model.predict(x_test)

        metrics = {
            "MAE": float(mean_absolute_error(y_test, preds)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
            "R2": float(r2_score(y_test, preds))
        }
        return metrics, preds
    
    @staticmethod
    def save_model(model, path):
        """
        Serializa o modelo em um arquivo físico usando joblib.

        Args:
            model: Objeto do modelo a ser salvo.
            path (str): Caminho completo do arquivo de destino (ex: 'model.pkl').

        Returns:
            None
        """
        joblib.dump(model, path)


        