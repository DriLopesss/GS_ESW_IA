"""
=============================================================================
SatFire Monitor — Pipeline Completo de Machine Learning
Sistema de Monitoramento e Predição de Queimadas via Satélite
=============================================================================
FIAP · Global Solution 2026 · 1º Semestre
Disciplina : Generative AI For Engineering (GAIE)
Curso      : Engenharia de Software · 4º Ano · Presencial
=============================================================================
Execução   : python pipeline.py
Variáveis  : NASA_FIRMS_KEY  (opcional — fallback sintético se ausente)
=============================================================================
"""

import os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # backend headless para servidores sem display
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    accuracy_score, f1_score, precision_score, recall_score,
)
import xgboost as xgb
import shap

# ─────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO GLOBAL
# ─────────────────────────────────────────────────────────────────
NASA_KEY    = os.getenv("NASA_FIRMS_KEY", "")
BBOX        = "-73,-33,-28,5"       # Bounding Box do Brasil (W, S, E, N)
DAYS        = 10                    # Janela de coleta em dias
MIN_ROWS    = 1_600                 # Rubric exige >= 1 000 linhas
RANDOM_SEED = 42
IMG_DIR     = "images"
MDL_DIR     = "models"

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MDL_DIR, exist_ok=True)

# Features utilizadas pelos modelos (≥10 variáveis, atendendo ao rubric)
FEATURES = [
    "latitude", "longitude",
    "bright_ti4", "bright_ti5", "bright_diff", "frp_log",
    "scan", "track",
    "temperature_c", "humidity_pct", "wind_speed_ms", "precipitation_mm",
    "confidence_num", "is_dry_season", "is_day", "month", "hour",
]


# =============================================================================
# 1. OBTENÇÃO DOS DADOS
# =============================================================================

def fetch_firms(key: str, bbox: str, days: int) -> pd.DataFrame:
    """
    Tenta coletar dados reais da NASA FIRMS API (VIIRS SNPP NRT).
    Se a chave não estiver configurada ou ocorrer erro de rede,
    gera um dataset sintético com distribuições fisicamente plausíveis.

    Colunas originais da API (>10):
    latitude, longitude, bright_ti4, bright_ti5, scan, track,
    acq_date, acq_time, satellite, instrument, confidence, version,
    bright_t31, frp, daynight
    """
    if key:
        url = (
            f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
            f"{key}/VIIRS_SNPP_NRT/{bbox}/{days}"
        )
        try:
            df = pd.read_csv(url, on_bad_lines="skip")
            if len(df) >= MIN_ROWS:
                print(f"✅  NASA FIRMS · {len(df):,} focos carregados (últimos {days} dias)")
                return df
            # Janela insuficiente — ampliar automaticamente
            print(f"⚠️  Apenas {len(df)} linhas · ampliando para {days * 3} dias …")
            return fetch_firms(key, bbox, days * 3)
        except Exception as err:
            print(f"⚠️  Erro na NASA FIRMS API: {err}")

    print("📊  NASA_FIRMS_KEY não configurada — gerando dataset sintético …")
    return _synthetic_dataset(MIN_ROWS)


def _synthetic_dataset(n: int = 1_500) -> pd.DataFrame:
    """
    Gera dataset sintético realista simulando focos do VIIRS SNPP.
    - Distribuição espacial concentrada no Cerrado e Amazônia Legal
    - Sazonalidade: ~75% dos focos na estação seca (jun–nov)
    - FRP log-normal correlacionado com temperatura de brilho
    - Confiança distribuída conforme padrão histórico da API
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # Localização — biomas brasileiros de maior incidência
    lat = rng.uniform(-20, 0, n)
    lon = rng.uniform(-65, -42, n)

    # Sazonalidade realista (distribuição mensal histórica)
    month_weights = [0.02, 0.02, 0.03, 0.04, 0.06,
                     0.10, 0.14, 0.16, 0.14, 0.13, 0.09, 0.07]
    month = rng.choice(range(1, 13), n, p=month_weights)

    # Temperatura de brilho (K) — canal infravermelho VIIRS I4
    bright_ti4 = rng.normal(330, 25, n).clip(295, 430)
    bright_ti5 = bright_ti4 - rng.normal(22, 6, n).clip(5, 50)  # Canal I5

    # FRP (MW) — log-normal correlacionado com bright_ti4
    frp_log_base = (bright_ti4 - 295) / 100 + rng.normal(0, 0.6, n)
    frp = (np.exp(frp_log_base) * 8).clip(0.5, 800)

    # Confiança do sensor (distribuição histórica)
    confidence = rng.choice(["l", "n", "h"], n, p=[0.20, 0.55, 0.25])

    # Datas distribuídas ao longo de um ano completo
    base_date = pd.Timestamp("2024-01-01")
    dates = pd.to_datetime(
        base_date + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    )

    df = pd.DataFrame({
        "latitude":   lat,
        "longitude":  lon,
        "bright_ti4": bright_ti4,
        "bright_ti5": bright_ti5,
        "scan":       rng.uniform(0.33, 0.75, n),
        "track":      rng.uniform(0.33, 0.75, n),
        "acq_date":   dates.date,
        "acq_time":   rng.integers(0, 2359, n),
        "confidence": confidence,
        "frp":        frp,
        "daynight":   rng.choice(["D", "N"], n, p=[0.62, 0.38]),
        "_synth_month": month,       # auxiliar — consumido no pré-processamento
    })

    print(f"   Dataset sintético · {len(df):,} linhas × {len(df.columns)} colunas")
    return df


# =============================================================================
# 2. PRÉ-PROCESSAMENTO & ENGENHARIA DE ATRIBUTOS
# =============================================================================

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pipeline de pré-processamento:
    ① Remoção de focos com baixa confiança (ruído do sensor)
    ② Tratamento de valores nulos em variáveis essenciais
    ③ Engenharia de atributos temporais (mês, hora, estação seca)
    ④ Features derivadas do sensor (bright_diff, frp_log)
    ⑤ Simulação de variáveis climáticas da OpenWeather API
    ⑥ Codificação de variáveis categóricas
    ⑦ Criação da variável-alvo binária (target)
    """
    df = df.copy()
    print(f"\n🔧  Pré-processamento · {len(df):,} registros de entrada …")

    # ① Filtrar baixa confiança
    n_before = len(df)
    df = df[df["confidence"] != "l"].reset_index(drop=True)
    print(f"   Focos de baixa confiança removidos : {n_before - len(df):,}")

    # ② Nulos em colunas obrigatórias
    df.dropna(subset=["latitude", "longitude", "bright_ti4", "frp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ③ Atributos temporais
    if "_synth_month" in df.columns:
        df["month"] = df["_synth_month"]
        df.drop(columns=["_synth_month"], inplace=True)
    else:
        df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
        df["month"]    = df["acq_date"].dt.month.fillna(7).astype(int)

    df["hour"] = (
        df["acq_time"].astype(str).str.zfill(4).str[:2]
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(12).astype(int)
    )
    # Estação seca brasileira: junho a novembro
    df["is_dry_season"] = df["month"].between(6, 11).astype(int)
    # Período do dia (diurno = 1, noturno = 0)
    df["is_day"] = df.get("daynight", pd.Series(["D"] * len(df))).apply(
        lambda x: 1 if str(x).upper() == "D" else 0
    )

    # ④ Features derivadas do sensor
    df["bright_ti5"].fillna(df["bright_ti4"] - 22, inplace=True)
    df["bright_diff"] = df["bright_ti4"] - df["bright_ti5"]   # ΔT indicador de intensidade
    df["frp_log"]     = np.log1p(df["frp"])                   # FRP em escala logarítmica

    # ⑤ Variáveis climáticas (no projeto real: OpenWeather API + merge por coords)
    #    Aqui simuladas com correlação sazonal realista
    rng = np.random.default_rng(RANDOM_SEED + 1)
    n   = len(df)
    dry = df["is_dry_season"].values.astype(bool)

    df["temperature_c"]    = np.where(
        dry, rng.normal(34, 4, n), rng.normal(26, 4, n)
    ).clip(10, 45)
    df["humidity_pct"]     = np.where(
        dry, rng.normal(22, 8, n), rng.normal(68, 12, n)
    ).clip(5, 98)
    df["precipitation_mm"] = np.where(
        dry, rng.exponential(1.5, n), rng.exponential(12, n)
    ).clip(0, 120)
    df["wind_speed_ms"]    = rng.gamma(shape=2, scale=3, size=n).clip(0, 20)

    # ⑥ Codificação da confiança: low=0, nominal=1, high=2
    df["confidence_num"] = df["confidence"].map({"l": 0, "n": 1, "h": 2}).fillna(1)

    # ⑦ Variável-alvo binária
    #   ALTO RISCO  = FRP > 25 MW + confiança nominal/alta + Ti4 elevada
    #   BAIXO RISCO = demais focos
    df["target"] = (
        (df["frp"]          > 25 ) &
        (df["confidence_num"] >= 1 ) &
        (df["bright_ti4"]   > 315)
    ).astype(int)

    pos_rate = df["target"].mean()
    print(f"   Taxa positiva (Alto Risco) : {pos_rate:.1%}")
    print(f"   Registros finais           : {len(df):,}")
    print(f"   Total de colunas           : {len(df.columns)}")
    assert len(df) >= 1_000,  "❌  Dataset com menos de 1 000 linhas após limpeza!"
    assert len(FEATURES) >= 10, "❌  Menos de 10 features!"
    return df


# =============================================================================
# 3. TREINAMENTO DOS MODELOS
# =============================================================================

def train(df: pd.DataFrame):
    """
    Treina dois modelos de classificação com técnicas distintas:
    • Modelo 1 — Random Forest  (ensemble Bagging)
    • Modelo 2 — XGBoost        (ensemble Boosting)

    Split estratificado 80 % treino / 20 % teste.
    """
    feats = [f for f in FEATURES if f in df.columns]
    print(f"\n🎯  Features selecionadas ({len(feats)}): {feats}")

    X = df[feats].fillna(0)
    y = df["target"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    print(f"   Treino : {len(X_tr):,}  |  Teste : {len(X_te):,}")

    # ─── Modelo 1: Random Forest (Bagging) ────────────────────────
    print("\n🌲  Treinando Random Forest (Bagging) …")
    rf = RandomForestClassifier(
        n_estimators  = 300,
        max_depth     = 14,
        min_samples_split = 4,
        min_samples_leaf  = 2,
        class_weight  = "balanced",     # lida com desbalanceamento
        random_state  = RANDOM_SEED,
        n_jobs        = -1,
    )
    rf.fit(X_tr, y_tr)
    print(f"   RF — Acurácia treino : {rf.score(X_tr, y_tr):.4f}")

    # ─── Modelo 2: XGBoost (Gradient Boosting) ────────────────────
    print("⚡  Treinando XGBoost (Boosting) …")
    pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    xgb_m = xgb.XGBClassifier(
        n_estimators      = 300,
        max_depth         = 7,
        learning_rate     = 0.08,
        subsample         = 0.85,
        colsample_bytree  = 0.85,
        reg_alpha         = 0.1,
        reg_lambda        = 1.5,
        scale_pos_weight  = pos_weight,
        random_state      = RANDOM_SEED,
        eval_metric       = "logloss",
        verbosity         = 0,
    )
    xgb_m.fit(X_tr, y_tr)
    print(f"   XGB — Acurácia treino : {xgb_m.score(X_tr, y_tr):.4f}")

    return rf, xgb_m, X_tr, X_te, y_tr, y_te, feats


# =============================================================================
# 4. AVALIAÇÃO & COMPARAÇÃO DE MÉTRICAS
# =============================================================================

def evaluate(models: dict, X_te, y_te) -> dict:
    """Calcula Acurácia, F1, Precisão, Recall, ROC-AUC e Matriz de Confusão."""
    res = {}
    for name, model in models.items():
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        res[name] = {
            "accuracy":  accuracy_score (y_te, y_pred),
            "f1":        f1_score       (y_te, y_pred, average="weighted"),
            "precision": precision_score(y_te, y_pred, average="weighted"),
            "recall":    recall_score   (y_te, y_pred, average="weighted"),
            "roc_auc":   roc_auc_score  (y_te, y_prob),
            "cm":        confusion_matrix(y_te, y_pred),
            "y_pred": y_pred, "y_prob": y_prob,
            "report": classification_report(
                y_te, y_pred, target_names=["Baixo Risco", "Alto Risco"]
            ),
        }
        print(f"\n{'='*52}\n  📈  {name}\n{'='*52}")
        for k in ("accuracy", "f1", "precision", "recall", "roc_auc"):
            print(f"  {k:12s}: {res[name][k]:.4f}")
        print(res[name]["report"])
    return res


def plot_evaluation(res: dict, y_te):
    """Painel com Matrizes de Confusão, Curva ROC e Comparativo de Métricas."""
    labels = ["Baixo Risco", "Alto Risco"]
    colors = ["#e63946", "#457b9d"]
    cmaps  = ["Reds", "Blues"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Avaliação dos Modelos · SatFire Monitor",
        fontsize=15, fontweight="bold", y=0.98,
    )

    # Matrizes de confusão
    for i, (name, r) in enumerate(res.items()):
        sns.heatmap(
            r["cm"], annot=True, fmt="d", cmap=cmaps[i],
            xticklabels=labels, yticklabels=labels,
            ax=axes.flat[i], linewidths=0.5, annot_kws={"size": 13},
        )
        axes.flat[i].set_title(f"Matriz de Confusão · {name}", fontweight="bold")
        axes.flat[i].set_xlabel("Previsto")
        axes.flat[i].set_ylabel("Real")

    # Curvas ROC
    ax_roc = axes[1, 0]
    for (name, r), c in zip(res.items(), colors):
        fpr, tpr, _ = roc_curve(y_te, r["y_prob"])
        ax_roc.plot(fpr, tpr, c, lw=2, label=f"{name}  (AUC={r['roc_auc']:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, label="Aleatório")
    ax_roc.set_title("Curva ROC — Comparação dos Modelos", fontweight="bold")
    ax_roc.set_xlabel("Taxa de Falso Positivo (FPR)")
    ax_roc.set_ylabel("Taxa de Verdadeiro Positivo (TPR)")
    ax_roc.legend(fontsize=9)
    ax_roc.grid(alpha=0.25)

    # Barras comparativas
    ax_bar = axes[1, 1]
    mets   = ["accuracy", "f1", "roc_auc"]
    xlabs  = ["Acurácia", "F1-Score (w)", "ROC-AUC"]
    x, w   = np.arange(len(mets)), 0.32
    for i, (name, r) in enumerate(res.items()):
        ax_bar.bar(
            x + i * w - w / 2, [r[m] for m in mets], w,
            label=name, color=colors[i], alpha=0.85, edgecolor="white",
        )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(xlabs)
    ax_bar.set_ylim(0.5, 1.05)
    ax_bar.legend(fontsize=9)
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.set_title("Comparativo de Métricas", fontweight="bold")

    plt.tight_layout()
    path = f"{IMG_DIR}/model_evaluation.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n📊  Gráfico de avaliação salvo → {path}")


# =============================================================================
# 5. INTERPRETABILIDADE COM SHAP
# =============================================================================

def _normalize_shap_exp(exp):
    """
    Normaliza um objeto shap.Explanation para classificação binária.
    RandomForest retorna shape 3-D (n, features, classes); XGBoost retorna 2-D.
    Esta função garante sempre shape 2-D com valores da classe positiva (1).
    """
    if len(exp.values.shape) == 3:
        base = (
            exp.base_values[:, 1]
            if len(exp.base_values.shape) > 1
            else exp.base_values
        )
        return shap.Explanation(
            values       = exp.values[:, :, 1],
            base_values  = base,
            data         = exp.data,
            feature_names= exp.feature_names,
        )
    return exp


def explain_shap(model, X_te: pd.DataFrame):
    """
    Gera e salva:
    • shap_summary.png  — Beeswarm plot (distribuição de impacto por feature)
    • shap_bar.png      — Importância média absoluta por feature
    Retorna o TreeExplainer para uso posterior na aplicação.
    """
    print("\n🔍  Calculando valores SHAP (pode levar alguns segundos) …")
    explainer = shap.TreeExplainer(model)

    # ─── Summary (Beeswarm) — API clássica, compatível com RF + XGB ──
    sv_old   = explainer.shap_values(X_te)
    sv_class1 = sv_old[1] if isinstance(sv_old, list) else sv_old

    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_class1, X_te, show=False, plot_type="dot")
    plt.title(
        "SHAP — Impacto das Features na Predição (XGBoost)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    path_sw = f"{IMG_DIR}/shap_summary.png"
    plt.savefig(path_sw, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Beeswarm → {path_sw}")

    # ─── Bar Plot — importância média absoluta (API nova) ─────────────
    exp_new = _normalize_shap_exp(explainer(X_te))
    plt.figure(figsize=(10, 6))
    shap.plots.bar(exp_new, max_display=15, show=False)
    plt.title(
        "SHAP — Importância Média Absoluta por Feature",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    path_bar = f"{IMG_DIR}/shap_bar.png"
    plt.savefig(path_bar, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Bar plot  → {path_bar}")

    return explainer


# =============================================================================
# 6. PERSISTÊNCIA DOS ARTEFATOS
# =============================================================================

def save_artifacts(rf, xgb_m, features: list, best_model_name: str):
    """Serializa modelos, lista de features e nome do melhor modelo."""
    joblib.dump(rf,    f"{MDL_DIR}/model_rf.joblib")
    joblib.dump(xgb_m, f"{MDL_DIR}/model_xgb.joblib")

    with open(f"{MDL_DIR}/features.txt",   "w") as fh:
        fh.write("\n".join(features))
    with open(f"{MDL_DIR}/best_model.txt", "w") as fh:
        fh.write(best_model_name)

    print(f"\n💾  Artefatos salvos em '{MDL_DIR}/'  (melhor modelo: {best_model_name})")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    print("=" * 62)
    print("  🛰️  SatFire Monitor · Pipeline de Machine Learning")
    print("  FIAP Global Solution 2026 · GAIE")
    print("=" * 62)

    # 1 — Obtenção dos dados
    df_raw = fetch_firms(NASA_KEY, BBOX, DAYS)

    # 2 — Pré-processamento e engenharia de atributos
    df = preprocess(df_raw)

    # 3 — Treinamento dos modelos
    rf, xgb_m, X_tr, X_te, y_tr, y_te, feats = train(df)

    # 4 — Avaliação e comparação
    results = evaluate({"Random Forest": rf, "XGBoost": xgb_m}, X_te, y_te)
    plot_evaluation(results, y_te)

    # 5 — Interpretabilidade SHAP (usamos XGBoost como modelo principal)
    explain_shap(xgb_m, X_te[feats].fillna(0))

    # 6 — Selecionar e salvar melhor modelo
    best = max(results, key=lambda k: results[k]["roc_auc"])
    print(f"\n🏆  Melhor modelo : {best}")
    print(f"    ROC-AUC       : {results[best]['roc_auc']:.4f}")
    print(f"    Acurácia      : {results[best]['accuracy']:.4f}")
    print(f"    F1-Score      : {results[best]['f1']:.4f}")

    save_artifacts(rf, xgb_m, feats, best)

    print("\n✅  Pipeline concluído com sucesso!")
    print(f"    Próximo passo → streamlit run app.py")
