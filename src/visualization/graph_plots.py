
import numpy as np
import matplotlib.pyplot as plt

from src.config.config import HEALTHY_THRESHOLD, WARNING_THRESHOLD, HI_FEATURES

class GraphPlots:
    """
    Classe usada para visualização de métricas de manutenção preditiva.

    Esta classe centraliza as funções de plotagem para análise de Remaining Useful Life (RUL),
    índices de saúde (Health Index) e importância de variáveis (Feature Importance), 
    focadas em modelos XGBoostRegressor.
    """

    @staticmethod
    def plot_health_index(y_test, xgb_pred
                          ,label_graph="RUL Predito - XGBoost"
                          ,label_X="Amostras no conjunto de teste"
                          ,label_Y="RUL"):
        """
        Gera um gráfico comparativo entre os valores reais e as predições de RUL.

        Este gráfico permite visualizar a aderência do modelo XGBoostRegressor 
        aos dados de degradação reais ao longo do conjunto de teste.

        Args:
            y_test (pd.Series ou np.array): Valores reais (Ground Truth) do conjunto de teste.
            xgb_pred (np.array): Valores previstos pelo modelo XGBoostRegressor.
            label_graph (str, opcional): Título principal do gráfico.
            label_X (str, opcional): Rótulo do eixo X.
            label_Y (str, opcional): Rótulo do eixo Y.

        Returns:
            None: Exibe o gráfico diretamente via Matplotlib.
        """

        plt.figure(figsize=(12, 6))
        plt.plot(y_test.values, label="RUL Real")
        plt.plot(xgb_pred, label=label_graph)
        plt.title(label_graph)
        plt.xlabel(label_X)
        plt.ylabel(label_Y)
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_health_zones(
            df, 
            run_id, 
            time_col="time_index", 
            hi_col="Health_Index",
            label_title = "Health Index with Warning Zones",
            label_healthy_zone = "Healthy zone",
            label_warning_zone = "Warning zone",
            label_critical_zone = "Critical zone",
            label_y = "Health Index"):
        
        """
        Plota o Health Index de um equipamento específico destacando as zonas de criticidade.

        As zonas são divididas por cores tons pasteis (Verde, Amarelo, Vermelho) para indicar o estado
        de operação do ativo baseado em limiares pré-definidos.

        Args:
            df (pd.DataFrame): DataFrame contendo os dados históricos.
            run_id (str ou int): Identificador único do equipamento ou sensor (ex: 'Bearing 1_1').
            time_col (str, opcional): Nome da coluna de tempo ou índice. Padrão é "time_index".
            hi_col (str, opcional): Nome da coluna do índice de saúde. Padrão é "Health_Index".
            label_title (str, opcional): Título do gráfico.
            label_healthy_zone (str, opcional): Legenda para a zona saudável (> 0.7).
            label_warning_zone (str, opcional): Legenda para a zona de atenção (0.4 - 0.7).
            label_critical_zone (str, opcional): Legenda para a zona crítica (< 0.4).
            label_y (str, opcional): Rótulo do eixo Y.

        Returns:
            None: Exibe o gráfico com preenchimento de áreas coloridas (axhspan).
        """
        
        temp = df[df["run_id"] == run_id].copy()

        plt.figure(figsize=(12, 5))
        plt.plot(temp[time_col], temp[hi_col], label=label_y)

        plt.axhspan(0.7, 1.0, color='#b7e4c7', alpha=0.15, label=label_healthy_zone)
        plt.axhspan(0.4, 0.7, color='#FFFF99', alpha=0.15, label=label_warning_zone)  
        plt.axhspan(0.0, 0.4, color='#ffadad', alpha=0.15, label=label_critical_zone)

        plt.axhline(0.7, linestyle="--")
        plt.axhline(0.4, linestyle="--")

        plt.title(f"{label_title} - {run_id}")
        plt.xlabel(time_col)
        plt.ylabel(label_y)
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def get_feature_importances (pd,feature_cols,xgb_model):
        importances = pd.DataFrame({
            "feature": feature_cols,
            "importance": xgb_model.feature_importances_
        }).sort_values("importance", ascending=False)
        """
        Extrai e ordena a importância das features de um modelo XGBoost treinado.

        Args:
            pd (module): Referência à biblioteca Pandas.
            feature_cols (list): Lista com os nomes das colunas de features.
            xgb_model (xgb.XGBModel): Modelo XGBoost já treinado.

        Returns:
            pd.DataFrame: DataFrame contendo as colunas 'feature' e 'importance', 
                ordenadas da maior para a menor.
        """

        return importances


    @staticmethod
    def plot_feature_importance (importances):
        top_n = 15
        top_feats = importances.head(top_n).sort_values("importance")
        """
        Cria um gráfico de barras horizontais com as variáveis mais relevantes do modelo.

        Args:
            importances (pd.DataFrame): DataFrame gerado pelo método `get_feature_importances`.

        Returns:
            None: Exibe um gráfico de barras das Top 15 features.
        """

        plt.figure(figsize=(10, 6))
        plt.barh(top_feats["feature"], top_feats["importance"])
        plt.title(f"Top {top_n} Feature Importances - XGBoost")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.grid(True, axis="x")
        plt.show()

    @staticmethod
    def plot_health_alerts(df, run_id, 
                            time_col="time_index", 
                            hi_col="Health_Index_Smoothed",
                            label_title = "Health Index with Warning Zones",
                            label_healthy_zone = "Healthy zone",
                            label_warning_zone = "Warning zone",
                            label_critical_zone = "Critical zone",
                            label_y = "Health Index"
                            ):
        """
        Gera um gráfico de Health Index suavizado com marcação de pontos de alerta.

        Diferente do `plot_health_zones`, este método utiliza `plt.scatter` para 
        destacar momentos específicos onde o estado de alerta (alert_state) mudou.

        Args:
            df (pd.DataFrame): DataFrame contendo as colunas de dados e 'alert_state'.
            run_id (str ou int): Identificador do ativo.
            time_col (str, opcional): Coluna de tempo/índice.
            hi_col (str, opcional): Coluna do índice de saúde (preferencialmente suavizado).
            Outros labels: Textos para personalização do gráfico.

        Returns:
            None: Exibe o gráfico com dispersão de pontos coloridos sobre a linha principal.
        """
        temp = df[df["run_id"] == run_id].sort_values(time_col).copy()
        

        plt.figure(figsize=(14, 6))
        plt.plot(temp[time_col], temp[hi_col], label=label_title)

        plt.axhspan(0.7, 1.0, color="#b7e4c7", alpha=0.15, label=label_healthy_zone)
        plt.axhspan(0.4, 0.7, color="#fff3b0", alpha=0.15, label=label_warning_zone)
        plt.axhspan(0.0, 0.4, color="#ffadad", alpha=0.15, label=label_critical_zone)

        plt.axhline(0.7, linestyle="--")
        plt.axhline(0.4, linestyle="--")

        early_pts = temp[temp["alert_state"] == "early_warning"]
        warn_pts = temp[temp["alert_state"] == "warning"]
        crit_pts = temp[temp["alert_state"] == "critical"]

        plt.scatter(early_pts[time_col], early_pts[hi_col], s=20, label=label_healthy_zone)
        plt.scatter(warn_pts[time_col], warn_pts[hi_col], s=20, label=label_warning_zone)
        plt.scatter(crit_pts[time_col], crit_pts[hi_col], s=20, label=label_critical_zone)

        plt.title(f"{label_title} - {run_id}")
        plt.xlabel(time_col)
        plt.ylabel(label_y)
        plt.legend()
        plt.grid(True)
        plt.show()

    @staticmethod
    def plot_residuals(y_true, y_pred, title="Residual Analysis"):
        """
        Plota o gráfico de resíduos de um modelo de regressão.

        O resíduo é calculado como: residual = y_true - y_pred

        Esse gráfico ajuda a analisar o comportamento dos erros do modelo,
        permitindo identificar:
        - viés sistemático nas previsões
        - padrões não aleatórios nos resíduos
        - regiões em que o modelo erra mais
        - possível heterocedasticidade

        Args:
        y_true : Valores reais do target (ex.: RUL real).
        y_pred : Valores previstos pelo modelo (ex.: RUL predito).
        title  : Título do gráfico.

        Returns:
        None   :  A função apenas exibe o gráfico na tela. """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        residuals = y_true - y_pred

        plt.figure(figsize=(8, 5))
        plt.scatter(y_pred, residuals, alpha=0.6)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Predicted RUL")
        plt.ylabel("Residuals (y_true - y_pred)")
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()