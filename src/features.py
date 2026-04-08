
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LinearRegression

"""Módulo para extração de características estatísticas de sinais.

Este módulo fornece um conjunto de funções para calcular indicadores de domínio 
do tempo comumente usados em monitoramento de condição e análise de vibração.
"""

def rms(x):
    """Calcula o Root Mean Square (Valor Eficaz) do sinal.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: O valor RMS calculado.
    """
    return np.sqrt(np.mean(np.square(x)))

def peak(x):
    """Calcula o valor de pico absoluto do sinal.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: O valor máximo absoluto encontrado no sinal.
    """
    return np.max(np.abs(x))

def crest_factor(x):
    """Calcula o Fator de Crista (Crest Factor).

    O fator de crista é a razão entre o valor de pico e o valor RMS.
    Indica o quão "pontiagudo" é o sinal.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: Razão do fator de crista. Retorna 0.0 se o RMS for zero.
    """
    r = rms(x)
    return peak(x) / r if r != 0 else 0.0

def impulse_factor(x):
    """Calcula o Fator de Impulso.

    Razão entre o valor de pico e a média aritmética dos valores absolutos.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: Valor do fator de impulso.
    """
    mean_abs = np.mean(np.abs(x))
    return peak(x) / mean_abs if mean_abs != 0 else 0.0

def shape_factor(x):
    """Calcula o Fator de Forma (Shape Factor).

    Razão entre o valor RMS e a média aritmética dos valores absolutos.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: Valor do fator de forma.
    """
    mean_abs = np.mean(np.abs(x))
    r = rms(x)
    return r / mean_abs if mean_abs != 0 else 0.0

def clearance_factor(x):
    """Calcula o Fator de Folga (Clearance Factor).

    Usado principalmente para detectar falhas em estágios iniciais em rolamentos.

    Args:
        x (np.ndarray): Vetor contendo os dados do sinal.

    Returns:
        float: Valor do fator de folga.
    """
    denom = (np.mean(np.sqrt(np.abs(x))) ** 2)
    return peak(x) / denom if denom != 0 else 0.0

def extract_signal_features(signal, prefix=""):
    """Extrai um conjunto abrangente de características estatísticas de um sinal.

    Esta função agrega diversas métricas (média, desvio padrão, curtose, etc.)
    em um dicionário, facilitando a criação de vetores de atributos para ML.

    Args:
        signal (np.ndarray): O sinal de entrada para análise.
        prefix (str, optional): Prefixo opcional para as chaves do dicionário. 
            Útil ao analisar múltiplos sensores. Defaults to "".

    Returns:
        dict: Dicionário contendo as métricas calculadas com nomes descritivos.
    """
    feats = {
        f"{prefix}mean": np.mean(signal),
        f"{prefix}std": np.std(signal),
        f"{prefix}var": np.var(signal),
        f"{prefix}rms": rms(signal),
        f"{prefix}min": np.min(signal),
        f"{prefix}max": np.max(signal),
        f"{prefix}peak": peak(signal),
        f"{prefix}ptp": np.ptp(signal),
        f"{prefix}skew": skew(signal),
        f"{prefix}kurtosis": kurtosis(signal, fisher=False),  # Pearson kurtosis
        f"{prefix}crest_factor": crest_factor(signal),
        f"{prefix}impulse_factor": impulse_factor(signal),
        f"{prefix}shape_factor": shape_factor(signal),
        f"{prefix}clearance_factor": clearance_factor(signal),
    }
    return feats

def calcular_threshold_baseline(
    df_run: pd.DataFrame,
    coluna_sensor: str,
    baseline_pct: float = 0.20
) -> tuple[float, float, float]:
    """
    Calcula o threshold de alerta de uma feature com base no trecho inicial
    considerado saudável (baseline).

    Esta função utiliza os primeiros registros do DataFrame, definidos pelo
    percentual `baseline_pct`, para estimar o comportamento normal do sensor.
    A partir desse trecho, calcula a média e o desvio padrão da coluna
    informada e define o threshold pela regra estatística:

        threshold = media_normal + 3 * desvio_padrao_normal

    Args:
        df_run (pd.DataFrame): DataFrame contendo os dados de um único
            experimento, ativo ou `run_id`, preferencialmente já ordenados
            temporalmente.

        coluna_sensor (str): Nome da coluna numérica que será analisada para
            cálculo do threshold, como por exemplo `s3_std`, `s3_var` ou
            `s4_shape_factor`.

        baseline_pct (float, opcional): Percentual inicial do DataFrame a ser
            usado como região saudável (baseline). O valor padrão é `0.20`,
            ou seja, os primeiros 20% da série.

    Returns:
        tuple[float, float, float]:
            - media_normal (float): Média dos valores da feature no trecho
              saudável.
            - desvio_padrao_normal (float): Desvio padrão dos valores da
              feature no trecho saudável.
            - threshold (float): Valor de corte calculado pela fórmula
              `media_normal + 3 * desvio_padrao_normal`.

    Raises:
        TypeError: Se `df_run` não for um DataFrame do pandas.
        ValueError: Se o DataFrame estiver vazio.
        ValueError: Se `coluna_sensor` não existir no DataFrame.
        ValueError: Se `baseline_pct` não estiver entre 0 e 1.
        ValueError: Se a coluna do sensor não contiver valores numéricos válidos.

    Notes:
        - A função garante no mínimo 3 registros para o cálculo do baseline,
          mesmo que `baseline_pct` resulte em um valor muito pequeno.
        - Caso o desvio padrão resulte em `NaN` (por exemplo, quando houver
          poucos dados ou valores constantes), ele é ajustado para `0.0`.
        - Essa função assume que valores mais altos da feature representam
          maior degradação ou maior risco de falha.
        - Antes do cálculo, valores nulos da coluna analisada são removidos. """
    if not isinstance(df_run, pd.DataFrame):
        raise TypeError("df_run deve ser um pandas.DataFrame.")

    if df_run.empty:
        raise ValueError("df_run está vazio.")

    if coluna_sensor not in df_run.columns:
        raise ValueError(f"A coluna '{coluna_sensor}' não existe no DataFrame.")

    if not (0 < baseline_pct <= 1):
        raise ValueError("baseline_pct deve estar no intervalo (0, 1].")

    df_valid = df_run[[coluna_sensor]].copy()
    df_valid = df_valid.dropna()

    if df_valid.empty:
        raise ValueError(
            f"A coluna '{coluna_sensor}' não possui valores válidos para cálculo."
        )

    n_baseline = max(3, int(len(df_valid) * baseline_pct))
    n_baseline = min(n_baseline, len(df_valid))

    baseline = df_valid.iloc[:n_baseline]

    media_normal = baseline[coluna_sensor].mean()
    desvio_padrao_normal = baseline[coluna_sensor].std()

    if pd.isna(media_normal):
        raise ValueError(
            f"Não foi possível calcular a média para a coluna '{coluna_sensor}'."
        )

    if pd.isna(desvio_padrao_normal):
        desvio_padrao_normal = 0.0

    threshold = media_normal + 3 * desvio_padrao_normal

    return float(media_normal), float(desvio_padrao_normal), float(threshold)


def localizar_alerta(df, run_id, coluna_sensor, window_size=10, baseline_pct=0.20):
    """
    Localiza o primeiro alerta de um sensor com threshold calculado automaticamente
    usando a regra: média_normal + 3 * desvio_padrao_normal.

    Args:
        df (pd.DataFrame): DataFrame completo.
        run_id (str): Identificador do experimento/grupo.
        coluna_sensor (str): Nome da coluna do sensor/feature.
        window_size (int): Tamanho da janela da média móvel.
        baseline_pct (float): Percentual inicial usado como regime saudável.

    Returns:
        dict: Resultado em formato JSON-friendly.
    """

    # 1. Filtra apenas o run desejado
    df_run = df[df["run_id"] == run_id].copy()

    if df_run.empty:
        return {
            "run_id": run_id,
            "sensor": coluna_sensor,
            "alerta_encontrado": False,
            "motivo": "run_id não encontrado",
            "threshold": None,
            "posicao_indice": None,
            "data_hora": "",
            "valor_detectado": None
        }

    if coluna_sensor not in df_run.columns:
        return {
            "run_id": run_id,
            "sensor": coluna_sensor,
            "alerta_encontrado": False,
            "motivo": "coluna_sensor não encontrada",
            "threshold": None,
            "posicao_indice": None,
            "data_hora": "",
            "valor_detectado": None
        }

    # 2. Ordena pelo índice temporal, se existir
    if "time_index" in df_run.columns:
        df_run = df_run.sort_values("time_index").copy()

    # 3. Define trecho saudável (primeiros X% do run)
    n_baseline = max(3, int(len(df_run) * baseline_pct))
    df_baseline = df_run.iloc[:n_baseline].copy()

    # 4. Calcula threshold = média_normal + 3 * desvio_padrao_normal
    media_normal, desvio_padrao_normal, threshold = calcular_threshold_baseline(
    df_baseline,
    coluna_sensor="s3_std",
    baseline_pct=0.20)

    # 5. Calcula média móvel no run inteiro
    moving_avg = df_run[coluna_sensor].rolling(window=window_size, min_periods=window_size).mean()

    # 6. Localiza alertas
    alertas = moving_avg[moving_avg > threshold]

    if not alertas.empty:
        primeiro_momento = alertas.index[0]
        posicao_na_lista = df_run.index.get_loc(primeiro_momento)

        data_hora = ""
        if "file_name" in df_run.columns:
            try:
                dt = pd.to_datetime(df_run.loc[primeiro_momento, "file_name"], format="%Y.%m.%d.%H.%M.%S")
                data_hora = dt.strftime("%d/%m/%Y %H:%M:%S")
            except:
                data_hora = str(df_run.loc[primeiro_momento, "file_name"])

        return {
            "run_id": run_id,
            "sensor": coluna_sensor,
            "alerta_encontrado": True,
            "motivo": "",
            "media_normal": round(media_normal, 6),
            "desvio_padrao_normal": round(desvio_padrao_normal, 6),
            "threshold": round(threshold, 6),
            "posicao_indice": int(posicao_na_lista),
            "data_hora": data_hora,
            "valor_detectado": round(float(alertas.iloc[0]), 6)
        }

    return {
        "run_id": run_id,
        "sensor": coluna_sensor,
        "alerta_encontrado": False,
        "motivo": "nenhum valor acima do threshold",
        "media_normal": round(media_normal, 6),
        "desvio_padrao_normal": round(desvio_padrao_normal, 6),
        "threshold": round(threshold, 6),
        "posicao_indice": None,
        "data_hora": "",
        "valor_detectado": None
    }