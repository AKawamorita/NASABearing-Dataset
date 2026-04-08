import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class EvaluateModels :

    """
    Fornece ferramentas para avaliação quantitativa de modelos de regressão.

    Calcula métricas estatísticas padrão para medir a precisão das predições 
    em relação aos valores reais de RUL.
    """

    def regression_metrics(self,y_true, y_pred):
        """
        Calcula MAE, RMSE e R² para um conjunto de predições.

        Args:
            y_true (np.array): Valores reais do conjunto de teste.
            y_pred (np.array): Valores previstos pelo modelo.

        Returns:
            dict: Dicionário contendo as métricas formatadas como float.
        """
        return {
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": float(r2_score(y_true, y_pred))
        }


    def save_metrics(self,metrics, path):
        """
        Guarda os resultados das métricas num ficheiro JSON para documentação.

        Args:
            metrics (dict): Dicionário de métricas gerado por regression_metrics.
            path (str): Caminho para guardar o ficheiro.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4)
    