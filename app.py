"""
=============================================================================
SatFire Monitor — Aplicação Streamlit
Interface de Monitoramento e Predição de Queimadas via Satélite
=============================================================================
Execução: streamlit run app.py
=============================================================================
"""

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "🛰️ SatFire Monitor",
    page_icon  = "🔥",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)
# ─────────────────────────────────────────────────────────────────

FEATURES = [
    "latitude", "longitude",
    "bright_ti4", "bright_ti5", "bright_diff", "frp_log",
    "scan", "track",
    "temperature_c", "humidity_pct", "wind_speed_ms", "precipitation_mm",
    "confidence_num", "is_dry_season", "is_day", "month", "hour",
]

# ── CSS customizado ────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.9rem; font-weight: 700; }
.risk-high {
    background: #ff4b4b18; border-left: 5px solid #ff4b4b;
    padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
}
.risk-low {
    background: #00d46a18; border-left: 5px solid #00d46a;
    padding: 1rem 1.2rem; border-radius: 8px; margin: 0.8rem 0;
}
.section-title { font-size: 1.1rem; font-weight: 600; color: #444; margin: 1rem 0 0.4rem; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CARREGAMENTO DE RECURSOS (cached)
# =============================================================================

@st.cache_resource(show_spinner="Carregando modelos …")
def load_models():
    """Carrega os modelos treinados pelo pipeline.py."""
    try:
        rf        = joblib.load("models/model_rf.joblib")
        xgb_model = joblib.load("models/model_xgb.joblib")
        with open("models/features.txt")   as f: features   = f.read().splitlines()
        with open("models/best_model.txt") as f: best_model = f.read().strip()
        return rf, xgb_model, features, best_model, True
    except FileNotFoundError:
        return None, None, FEATURES, "XGBoost", False


@st.cache_data(ttl=3_600, show_spinner="Buscando focos ativos via satélite …")
def load_fire_data() -> pd.DataFrame:
    """Busca focos ativos da NASA FIRMS ou usa demo sintético."""
    key = os.getenv("NASA_FIRMS_KEY", "")
    if key:
        try:
            url = (
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                f"{key}/VIIRS_SNPP_NRT/-73,-33,-28,5/2"
            )
            df = pd.read_csv(url)
            st.sidebar.success(f"✅ NASA FIRMS · {len(df):,} focos")
            return df
        except Exception:
            pass

    # Fallback: demo sintético
    rng = np.random.default_rng(42)
    n   = 900
    return pd.DataFrame({
        "latitude":   rng.uniform(-20,  0, n),
        "longitude":  rng.uniform(-65, -42, n),
        "frp":        rng.exponential(20, n).clip(0.5, 400),
        "bright_ti4": rng.normal(330, 25, n).clip(295, 430),
        "confidence": rng.choice(["n","h","l"], n, p=[0.55,0.25,0.20]),
    })


# =============================================================================
# UTILITÁRIOS
# =============================================================================

def build_prediction_row(vals: dict) -> pd.DataFrame:
    """Monta DataFrame de entrada para inferência a partir dos valores do formulário."""
    m = int(vals.get("month", 8))
    row = {
        "latitude":       vals["latitude"],
        "longitude":      vals["longitude"],
        "bright_ti4":     vals["bright_ti4"],
        "bright_ti5":     vals["bright_ti4"] - 22,
        "bright_diff":    22.0,
        "frp_log":        float(np.log1p(vals["frp"])),
        "scan":           0.50,
        "track":          0.50,
        "temperature_c":  vals["temperature_c"],
        "humidity_pct":   vals["humidity_pct"],
        "wind_speed_ms":  vals["wind_speed_ms"],
        "precipitation_mm": vals["precipitation_mm"],
        "confidence_num": {"l": 0, "n": 1, "h": 2}.get(vals.get("confidence","n"), 1),
        "is_dry_season":  int(6 <= m <= 11),
        "is_day":         1,
        "month":          m,
        "hour":           14,
    }
    return pd.DataFrame([row])


def _normalize_shap(exp):
    """Normaliza Explanation para binário (RF retorna 3-D)."""
    if len(exp.values.shape) == 3:
        base = (exp.base_values[:,1]
                if len(exp.base_values.shape) > 1
                else exp.base_values)
        return shap.Explanation(
            values=exp.values[:,:,1], base_values=base,
            data=exp.data, feature_names=exp.feature_names,
        )
    return exp


def shap_waterfall(model, row_df: pd.DataFrame, feats: list) -> plt.Figure:
    """Gera figura SHAP Waterfall para uma predição individual."""
    exp = shap.TreeExplainer(model)
    sv  = _normalize_shap(exp(row_df[feats].fillna(0)))
    fig, _ = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(sv[0], max_display=12, show=False)
    plt.title("Explicação da Predição — SHAP Waterfall", fontsize=11, fontweight="bold")
    plt.tight_layout()
    return fig


# =============================================================================
# LAYOUT PRINCIPAL
# =============================================================================

rf_model, xgb_model, features, best_name, models_ok = load_models()
df_fire = load_fire_data()

# ── Header ─────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#1a1a2e 0%,#0f3460 100%);
            padding:1.8rem 2.2rem; border-radius:14px; margin-bottom:1.4rem;">
  <h1 style="color:#e94560; margin:0; font-size:2.1rem; letter-spacing:-0.5px;">
    🛰️ SatFire Monitor
  </h1>
  <p style="color:#a8b2c1; margin:0.5rem 0 0; font-size:0.95rem;">
    Sistema de Monitoramento de Queimadas via Satélite &nbsp;·&nbsp;
    FIAP Global Solution 2026 &nbsp;·&nbsp; Engenharia de Software 4º Ano
  </p>
</div>
""", unsafe_allow_html=True)

if not models_ok:
    st.warning(
        "⚠️  Modelos não encontrados. "
        "Execute `python pipeline.py` para treinar e habilitar as predições.",
        icon="⚠️",
    )

# ── KPIs ────────────────────────────────────────────────────────────
total  = len(df_fire)
hi_cnt = int((df_fire["frp"] > 25).sum()) if "frp" in df_fire.columns else 0
source = "NASA FIRMS NRT" if os.getenv("NASA_FIRMS_KEY") else "Demo (sintético)"

c1, c2, c3, c4 = st.columns(4)
c1.metric("🔥 Focos Ativos",    f"{total:,}")
c2.metric("⚠️ Alto Risco (FRP)", f"{hi_cnt:,}")
c3.metric("🕐 Janela",           "Últimas 48 h")
c4.metric("📡 Fonte",            source)

st.divider()

# ── Abas ─────────────────────────────────────────────────────────────
tab_map, tab_pred, tab_eval = st.tabs([
    "🗺️  Mapa de Focos",
    "🧠  Predição de Risco",
    "📊  Desempenho dos Modelos",
])


# ─────────────────────────────────────────
# Aba 1 — Mapa
# ─────────────────────────────────────────
with tab_map:
    st.subheader("Focos de Queimada Ativos no Brasil")

    map_df = (
        df_fire[["latitude","longitude"]]
        .rename(columns={"latitude":"lat","longitude":"lon"})
        .dropna()
        .pipe(lambda d: d[d["lat"].between(-35, 6) & d["lon"].between(-75, -28)])
    )
    st.map(map_df, zoom=3, use_container_width=True)
    st.caption(
        f"📍 {len(map_df):,} focos plotados · Satélite VIIRS SNPP · Fonte: {source}"
    )

    with st.expander("📋 Ver dados brutos (primeiras 200 linhas)"):
        st.dataframe(df_fire.head(200), use_container_width=True)


# ─────────────────────────────────────────
# Aba 2 — Predição individual
# ─────────────────────────────────────────
with tab_pred:
    st.subheader("Análise de Risco para um Ponto Específico")

    if not models_ok:
        st.info("Execute `python pipeline.py` para habilitar este painel.")
    else:
        col_form, col_result = st.columns([1, 1], gap="large")

        with col_form:
            st.markdown('<p class="section-title">📍 Localização e Sensor</p>',
                        unsafe_allow_html=True)
            lat_v  = st.slider("Latitude",  -33.0,  5.0, -12.0, 0.5)
            lon_v  = st.slider("Longitude", -73.0, -28.0, -52.0, 0.5)
            frp_v  = st.number_input("FRP — Fire Radiative Power (MW)", 0.5, 800.0, 35.0, 1.0)
            bti4_v = st.number_input("Temperatura de Brilho Ti4 (K)", 290.0, 430.0, 340.0, 0.5)
            conf_v = st.selectbox(
                "Confiança do Satélite",
                ["n", "h", "l"],
                format_func={"n": "Nominal", "h": "Alta", "l": "Baixa"}.get,
            )

            st.markdown('<p class="section-title">🌤️ Condições Climáticas</p>',
                        unsafe_allow_html=True)
            temp_v  = st.slider("Temperatura do Ar (°C)", 10.0, 45.0, 34.0)
            hum_v   = st.slider("Umidade Relativa (%)",    5.0, 100.0, 20.0)
            wind_v  = st.slider("Vento (m/s)",             0.0,  20.0,  6.0)
            prec_v  = st.slider("Precipitação (mm/dia)",   0.0,  80.0,  0.5)
            month_v = st.selectbox(
                "Mês", range(1, 13), index=7,
                format_func=lambda m: [
                    "", "Jan","Fev","Mar","Abr","Mai","Jun",
                    "Jul","Ago","Set","Out","Nov","Dez"
                ][m],
            )
            run_btn = st.button("🔍  Analisar Risco", type="primary", use_container_width=True)

        with col_result:
            if run_btn:
                row = build_prediction_row({
                    "latitude": lat_v,  "longitude": lon_v,
                    "frp": frp_v,       "bright_ti4": bti4_v,
                    "confidence": conf_v,
                    "temperature_c": temp_v, "humidity_pct": hum_v,
                    "wind_speed_ms": wind_v, "precipitation_mm": prec_v,
                    "month": month_v,
                })

                prob_rf  = float(rf_model.predict_proba(row[features].fillna(0))[0, 1])
                prob_xgb = float(xgb_model.predict_proba(row[features].fillna(0))[0, 1])
                prob_best = prob_xgb if "XGBoost" in best_name else prob_rf

                if prob_best >= 0.5:
                    st.markdown(f"""<div class="risk-high">
                        <h3 style="margin:0; color:#e63946;">🔴 ALTO RISCO DETECTADO</h3>
                        <p style="margin:0.4rem 0 0;">
                            Probabilidade de queimada crítica:
                            <b style="font-size:1.3rem;">{prob_best*100:.1f}%</b>
                        </p>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="risk-low">
                        <h3 style="margin:0; color:#2d9e67;">🟢 BAIXO RISCO</h3>
                        <p style="margin:0.4rem 0 0;">
                            Probabilidade de alto risco:
                            <b style="font-size:1.3rem;">{prob_best*100:.1f}%</b>
                        </p>
                    </div>""", unsafe_allow_html=True)

                col_a, col_b = st.columns(2)
                col_a.metric("🌲 Random Forest", f"{prob_rf*100:.1f}%")
                col_b.metric("⚡ XGBoost",        f"{prob_xgb*100:.1f}%")
                st.progress(float(prob_best))

                st.markdown("**Explicação da Predição (SHAP):**")
                try:
                    best_m = xgb_model if "XGBoost" in best_name else rf_model
                    fig = shap_waterfall(best_m, row, features)
                    st.pyplot(fig)
                    plt.close()
                except Exception as e:
                    st.caption(f"SHAP waterfall indisponível neste ambiente: {e}")

            else:
                st.info(
                    "Configure os parâmetros ao lado e clique em "
                    "**Analisar Risco** para obter a predição do modelo e a "
                    "explicação SHAP."
                )


# ─────────────────────────────────────────
# Aba 3 — Avaliação dos modelos
# ─────────────────────────────────────────
with tab_eval:
    st.subheader("Desempenho dos Modelos Treinados")

    col_ev, col_sh = st.columns(2)
    with col_ev:
        if os.path.exists("images/model_evaluation.png"):
            st.image(
                "images/model_evaluation.png",
                caption="Matrizes de Confusão · Curvas ROC · Comparativo de Métricas",
                use_container_width=True,
            )
        else:
            st.info("Execute `python pipeline.py` para gerar os gráficos.")

    with col_sh:
        for path, cap in [
            ("images/shap_summary.png", "SHAP Beeswarm — Impacto por Feature"),
            ("images/shap_bar.png",     "SHAP Bar — Importância Média Absoluta"),
        ]:
            if os.path.exists(path):
                st.image(path, caption=cap, use_container_width=True)

    if models_ok:
        st.markdown("---")
        st.markdown(
            f"**Melhor modelo selecionado:** `{best_name}` "
            f"— escolhido com base no ROC-AUC no conjunto de teste (20%)."
        )


# ── Footer ──────────────────────────────────────────────────────────
st.markdown("""<br>
<div style="text-align:center; color:#888; font-size:0.8rem; padding:1rem 0;">
  🛰️ SatFire Monitor &nbsp;·&nbsp; FIAP Global Solution 2026 &nbsp;·&nbsp;
  Engenharia de Software 4º Ano &nbsp;·&nbsp;
  Dados: NASA FIRMS VIIRS SNPP NRT
</div>""", unsafe_allow_html=True)
