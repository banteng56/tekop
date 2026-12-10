"""Aplikasi Web Interaktif: Eksplorasi Data Kampanye & Optimasi Bobot AHP-GA.

Proyek UAS Mata Kuliah Teknik Optimasi - Program Studi S1 Sains Data, UNESA.
Jalankan secara lokal dengan:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from solver_ahp_ga import (
    CRITERIA,
    DEFAULT_INITIAL_GENES,
    EQUAL_WEIGHTS,
    PLATFORMS,
    TEST_IDX,
    TRAIN_IDX,
    VALID_IDX,
    ahp,
    ahp_details,
    build_recommendations,
    compute_pareto_front,
    format_saaty,
    load_and_prepare_data,
    mean_correlation,
    ranks,
    run_benchmark_grid,
    run_genetic_algorithm,
    run_random_search,
    run_sensitivity_sweep,
    spearman,
)

st.set_page_config(
    page_title="Optimasi Bobot AHP-GA | Proyek UAS Teknik Optimasi",
    layout="centered",
    initial_sidebar_state="collapsed",
)

PLOT_CONFIG = {"displayModeBar": False}

COLOR_TEAL = "#0F766E"
COLOR_BLUE = "#2563EB"
COLOR_AMBER = "#D97706"
COLOR_RED = "#B91C1C"
COLOR_DARK = "#1E293B"
COLOR_MUTED = "#94A3B8"
COLOR_LIGHT = "#CBD5E1"

PLATFORM_COLORS = {
    "TikTok Ads": COLOR_TEAL,
    "Meta Ads": COLOR_BLUE,
    "Google Ads": COLOR_AMBER,
}

st.markdown(
    """
    <style>
    .block-container {
        max-width: 960px;
        padding-top: 4.4rem;
        padding-bottom: 5rem;
    }
    .kicker {
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.4rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 700;
        line-height: 1.24;
        letter-spacing: -0.02em;
        margin-bottom: 0.65rem;
    }
    .hero-lead {
        font-size: 1.02rem;
        line-height: 1.65;
        opacity: 0.88;
        margin-bottom: 0.85rem;
    }
    .quiet-meta {
        font-size: 0.83rem;
        color: #64748B;
        line-height: 1.5;
        margin-bottom: 1.4rem;
    }
    .chapter-tag {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0F766E;
        margin-top: 2.2rem;
        margin-bottom: 0.25rem;
    }
    .chapter-tag-first {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0F766E;
        margin-top: 0.8rem;
        margin-bottom: 0.25rem;
    }
    .chapter-headline {
        font-size: 1.42rem;
        font-weight: 700;
        line-height: 1.3;
        letter-spacing: -0.015em;
        margin-bottom: 0.6rem;
    }
    .story-p {
        font-size: 0.97rem;
        line-height: 1.7;
        opacity: 0.9;
        margin-bottom: 1.05rem;
    }
    .callout-box {
        border-left: 3px solid #0F766E;
        padding: 0.75rem 1.05rem;
        background-color: rgba(15, 118, 110, 0.06);
        border-radius: 0 0.35rem 0.35rem 0;
        font-size: 0.93rem;
        line-height: 1.65;
        margin: 1rem 0 1.35rem 0;
    }
    .callout-warn {
        border-left: 3px solid #B91C1C;
        padding: 0.75rem 1.05rem;
        background-color: rgba(185, 28, 28, 0.06);
        border-radius: 0 0.35rem 0.35rem 0;
        font-size: 0.93rem;
        line-height: 1.65;
        margin: 1rem 0 1.35rem 0;
    }
    .concept-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.85rem;
        margin: 0.9rem 0 1.5rem 0;
    }
    .concept-card {
        border: 1px solid rgba(148, 163, 184, 0.3);
        background-color: rgba(148, 163, 184, 0.05);
        border-radius: 0.45rem;
        padding: 0.85rem 1rem;
        font-size: 0.88rem;
        line-height: 1.55;
    }
    .concept-card strong {
        display: block;
        font-size: 0.92rem;
        margin-bottom: 0.3rem;
        color: #0F766E;
    }
    .timeline-bar {
        display: flex;
        gap: 6px;
        margin: 0.75rem 0 1.25rem 0;
        font-size: 0.82rem;
    }
    .tl-seg {
        padding: 0.55rem 0.75rem;
        border-radius: 0.35rem;
        line-height: 1.35;
    }
    .tl-train {
        flex: 6;
        background-color: rgba(30, 41, 59, 0.10);
        border: 1px solid rgba(30, 41, 59, 0.20);
    }
    .tl-valid {
        flex: 2;
        background-color: rgba(217, 119, 6, 0.10);
        border: 1px solid rgba(217, 119, 6, 0.25);
    }
    .tl-test {
        flex: 3;
        background-color: rgba(15, 118, 110, 0.12);
        border: 1px solid rgba(15, 118, 110, 0.28);
    }
    .stat-inline {
        display: flex;
        flex-wrap: wrap;
        gap: 1.8rem;
        padding: 0.85rem 0;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        margin: 0.6rem 0 1.35rem 0;
    }
    .stat-item .stat-val {
        font-size: 1.32rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .stat-item .stat-lbl {
        font-size: 0.78rem;
        color: #64748B;
    }
    .chart-caption {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: -0.35rem;
        margin-bottom: 1.25rem;
        line-height: 1.5;
    }
    .control-label {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    /* Gaya tab atas yang bersih */
    button[data-baseweb="tab"] {
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        padding-left: 1.1rem !important;
        padding-right: 1.1rem !important;
    }
    @media (max-width: 720px) {
        .concept-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def base_fig(fig: go.Figure, height: int = 300, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(t=36, b=24, l=12, r=16),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        **kwargs,
    )
    return fig


@st.cache_data(show_spinner=False)
def get_dataset():
    data_path = Path(__file__).parent / "data" / "global_ads_performance_dataset.csv"
    return load_and_prepare_data(data_path)


@st.cache_data(show_spinner=False)
def cached_ga_run(
    pop_size: int,
    generations: int,
    mutation_rate: float,
    crossover_rate: float,
    seed: int,
    cr_limit: float,
    initial_genes: tuple[float, float, float],
):
    ds = get_dataset()
    ga_res = run_genetic_algorithm(
        local_priorities=ds.local_priorities,
        next_roas=ds.next_roas,
        population_size=pop_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        seed=seed,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )
    budget = pop_size * (generations + 1)
    rs_genes = run_random_search(
        local_priorities=ds.local_priorities,
        next_roas=ds.next_roas,
        budget=budget,
        seed=seed,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )
    return ga_res, rs_genes, budget


@st.cache_data(show_spinner=False)
def cached_benchmark(
    generations: int,
    crossover_rate: float,
    cr_limit: float,
    initial_genes: tuple[float, float, float],
):
    ds = get_dataset()
    return run_benchmark_grid(
        local_priorities=ds.local_priorities,
        next_roas=ds.next_roas,
        generations=generations,
        crossover_rate=crossover_rate,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )


_DEFAULTS = {
    "pop_size": 20,
    "generations": 60,
    "mutation_rate": 0.10,
    "seed": 11,
    "cr_limit": 0.10,
}
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def _reset_ga_controls() -> None:
    for _k, _v in _DEFAULTS.items():
        st.session_state[_k] = _v


ds = get_dataset()
raw_df = ds.raw_df
initial_genes = tuple(DEFAULT_INITIAL_GENES)
initial_weights, initial_cr = ahp(initial_genes)

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown('<div class="kicker">Proyek UAS Teknik Optimasi &middot; S1 Sains Data UNESA</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">'
    "Optimasi Bobot AHP-GA untuk Pemeringkatan Platform Iklan Digital"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-lead">'
    "Eksplorasi rekam jejak 1.800 kampanye iklan tahun 2024 pada Google Ads, Meta Ads, dan TikTok Ads, "
    "dilanjutkan dengan optimasi bobot kriteria menggunakan pendekatan AHP dan Algoritma Genetika."
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="quiet-meta">'
    "Dataset: Global Ads Performance (Nudrat Abbas, Kaggle, CC0, data sintetis 2024) &middot; "
    "Adaptasi metode: Pradini dkk. (2024). Hasil berlaku untuk studi komputasional ini, "
    "bukan klaim keunggulan platform di dunia nyata."
    "</div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# DUA TAB UTAMA: EKSPLORASI DATASET vs. OPTIMASI AHP-GA
# ==============================================================================
tab_data, tab_ahp_ga = st.tabs(["Eksplorasi Dataset", "Optimasi AHP-GA"])

# ==============================================================================
# TAB 1: EKSPLORASI DATASET (CERITA DATA + DASBOR VISUALISASI)
# ==============================================================================
with tab_data:
    st.markdown('<div class="chapter-tag-first">Bagian 01 &middot; Mengenal Data Kampanye 2024</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "Tingkat konversi ketiga platform hampir identik, tetapi biaya klik Google Ads paling tinggi"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="story-p">'
        "Dataset ini mencatat <strong>1.800 kampanye iklan</strong> dari Januari hingga Desember 2024 di "
        "tiga platform utama — Google Ads, Meta Ads, dan TikTok Ads — lintas 7 negara, 5 industri, dan 4 format iklan. "
        "Dari data mentah (impresi, klik, belanja, konversi, pendapatan), tiap periode diringkas menjadi "
        "tiga indikator penilai (<strong>CTR</strong>, <strong>CPC</strong>, <strong>CVR</strong>) dan satu acuan "
        "imbal hasil (<strong>ROAS</strong>)."
        "</div>",
        unsafe_allow_html=True,
    )

    # Filter interaktif bersih untuk eksplorasi dasbor dataset
    st.markdown('<div class="control-label">Filter eksplorasi dataset (khusus tampilan di tab ini)</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    ind_opts = ["Semua industri"] + sorted(raw_df["industry"].unique().tolist())
    ctry_opts = ["Semua negara"] + sorted(raw_df["country"].unique().tolist())
    type_opts = ["Semua format"] + sorted(raw_df["campaign_type"].unique().tolist())

    sel_ind = f1.selectbox("Industri", ind_opts, index=0)
    sel_ctry = f2.selectbox("Negara", ctry_opts, index=0)
    sel_type = f3.selectbox("Format kampanye", type_opts, index=0)

    filtered = raw_df.copy()
    if sel_ind != "Semua industri":
        filtered = filtered[filtered["industry"] == sel_ind]
    if sel_ctry != "Semua negara":
        filtered = filtered[filtered["country"] == sel_ctry]
    if sel_type != "Semua format":
        filtered = filtered[filtered["campaign_type"] == sel_type]

    if filtered.empty:
        st.warning("Tidak ada kampanye pada kombinasi filter tersebut. Ubah salah satu filter di atas.")
    else:
        f_spend = filtered["ad_spend"].sum()
        f_rev = filtered["revenue"].sum()
        f_roas = f_rev / f_spend if f_spend > 0 else 0.0
        p_counts = filtered["platform"].value_counts()

        st.markdown(
            f"""
            <div class="stat-inline">
                <div class="stat-item"><div class="stat-val">{len(filtered):,}</div><div class="stat-lbl">Kampanye terpilih</div></div>
                <div class="stat-item"><div class="stat-val">{int(p_counts.get('Google Ads', 0))} / {int(p_counts.get('Meta Ads', 0))} / {int(p_counts.get('TikTok Ads', 0))}</div><div class="stat-lbl">Google / Meta / TikTok</div></div>
                <div class="stat-item"><div class="stat-val">${f_spend/1e6:.2f} jt</div><div class="stat-lbl">Total belanja iklan</div></div>
                <div class="stat-item"><div class="stat-val">${f_rev/1e6:.2f} jt</div><div class="stat-lbl">Pendapatan (ROAS {f_roas:.2f}x)</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Visual 1: Small Multiples 4 indikator per platform
        ov = (
            filtered.groupby("platform")[["impressions", "clicks", "ad_spend", "conversions", "revenue"]]
            .sum()
            .reindex(PLATFORMS)
            .fillna(0.0)
        )
        ov["CTR"] = np.where(ov["impressions"] > 0, (ov["clicks"] / ov["impressions"]) * 100, 0.0)
        ov["CPC"] = np.where(ov["clicks"] > 0, ov["ad_spend"] / ov["clicks"], 0.0)
        ov["CVR"] = np.where(ov["clicks"] > 0, (ov["conversions"] / ov["clicks"]) * 100, 0.0)
        ov["ROAS"] = np.where(ov["ad_spend"] > 0, ov["revenue"] / ov["ad_spend"], 0.0)

        order_display = ["TikTok Ads", "Meta Ads", "Google Ads"]
        ov = ov.reindex(order_display)

        fig_sm = make_subplots(
            rows=1, cols=4, shared_yaxes=True,
            subplot_titles=[
                "CTR (daya tarik)<br><sup>Benefit: makin tinggi makin baik</sup>",
                "CPC (biaya per klik)<br><sup>Cost: makin murah makin baik</sup>",
                "CVR (konversi)<br><sup>Relatif seragam antarplatform</sup>",
                "ROAS (imbal hasil)<br><sup>Acuan evaluasi bulan depan</sup>",
            ],
            horizontal_spacing=0.07,
        )
        fig_sm.add_trace(go.Bar(
            y=order_display, x=ov["CTR"], orientation="h",
            marker_color=[COLOR_TEAL, COLOR_LIGHT, COLOR_MUTED],
            text=[f"{v:.2f}%" for v in ov["CTR"]], textposition="outside", showlegend=False,
        ), row=1, col=1)
        fig_sm.add_trace(go.Bar(
            y=order_display, x=ov["CPC"], orientation="h",
            marker_color=[COLOR_TEAL, COLOR_LIGHT, COLOR_RED],
            text=[f"${v:.2f}" for v in ov["CPC"]], textposition="outside", showlegend=False,
        ), row=1, col=2)
        fig_sm.add_trace(go.Bar(
            y=order_display, x=ov["CVR"], orientation="h",
            marker_color=[COLOR_LIGHT, COLOR_LIGHT, COLOR_LIGHT],
            text=[f"{v:.2f}%" for v in ov["CVR"]], textposition="outside", showlegend=False,
        ), row=1, col=3)
        fig_sm.add_trace(go.Bar(
            y=order_display, x=ov["ROAS"], orientation="h",
            marker_color=[COLOR_TEAL, COLOR_BLUE, COLOR_MUTED],
            text=[f"{v:.2f}x" for v in ov["ROAS"]], textposition="outside", showlegend=False,
        ), row=1, col=4)

        fig_sm.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
        fig_sm.update_xaxes(range=[0, max(7.6, float(ov["CTR"].max()) * 1.38)], row=1, col=1)
        fig_sm.update_xaxes(range=[0, max(3.0, float(ov["CPC"].max()) * 1.38)], row=1, col=2)
        fig_sm.update_xaxes(range=[0, max(6.6, float(ov["CVR"].max()) * 1.38)], row=1, col=3)
        fig_sm.update_xaxes(range=[0, max(10.2, float(ov["ROAS"].max()) * 1.35)], row=1, col=4)
        fig_sm.update_yaxes(showgrid=False, categoryorder="array", categoryarray=["Google Ads", "Meta Ads", "TikTok Ads"])
        base_fig(fig_sm, height=235)
        fig_sm.update_layout(margin=dict(t=56, b=10, l=10, r=10))
        st.plotly_chart(fig_sm, width="stretch", config=PLOT_CONFIG)
        st.markdown(
            '<div class="chart-caption">'
            "Indikator dihitung dari rasio total pembilang dibagi total penyebut. Pada seluruh data 2024, "
            "CVR berada di kisaran sempit (4,46%-4,71%), sedangkan CPC Google Ads ($2,16) lebih dari dua kali lipat "
            "TikTok Ads ($1,02) sehingga menekan ROAS Google (3,47x)."
            "</div>",
            unsafe_allow_html=True,
        )

        # Visual 2: Tren Bulanan 2024 langsung tampil di tab Dataset
        st.markdown('<div class="chapter-tag">Bagian 02 &middot; Dinamika Bulan ke Bulan</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="chapter-headline">'
            "Sepanjang 2024, keunggulan biaya klik dan ROAS antarplatform berlangsung konsisten"
            "</div>",
            unsafe_allow_html=True,
        )
        f_monthly = filtered.groupby(["month", "platform"])[["impressions", "clicks", "ad_spend", "conversions", "revenue"]].sum().reset_index()
        f_monthly["CTR"] = np.where(f_monthly["impressions"] > 0, (f_monthly["clicks"] / f_monthly["impressions"]) * 100, np.nan)
        f_monthly["CPC"] = np.where(f_monthly["clicks"] > 0, f_monthly["ad_spend"] / f_monthly["clicks"], np.nan)
        f_monthly["CVR"] = np.where(f_monthly["clicks"] > 0, (f_monthly["conversions"] / f_monthly["clicks"]) * 100, np.nan)
        f_monthly["ROAS"] = np.where(f_monthly["ad_spend"] > 0, f_monthly["revenue"] / f_monthly["ad_spend"], np.nan)
        f_monthly["month_str"] = f_monthly["month"].astype(str)

        metric_map = {
            "ROAS (x)": "ROAS",
            "CPC ($)": "CPC",
            "CTR (%)": "CTR",
            "CVR (%)": "CVR",
        }
        m_label = st.radio("Pilih indikator tren bulanan:", list(metric_map.keys()), horizontal=True)
        m_col = metric_map[m_label]

        fig_tr = go.Figure()
        for p in PLATFORMS:
            sub = f_monthly[f_monthly["platform"] == p].sort_values("month_str")
            fig_tr.add_trace(go.Scatter(
                x=sub["month_str"], y=sub[m_col], mode="lines+markers", name=p,
                line=dict(color=PLATFORM_COLORS[p], width=2.5), marker=dict(size=6),
            ))
        base_fig(fig_tr, height=285, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        fig_tr.update_xaxes(showgrid=False)
        fig_tr.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)", title=m_label)
        st.plotly_chart(fig_tr, width="stretch", config=PLOT_CONFIG)

        # Visual 3: Sebaran Industri & Format Kampanye (2 kolom bersih)
        st.markdown('<div class="chapter-tag">Bagian 03 &middot; Struktur Kampanye</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="chapter-headline">'
            "Distribusi kampanye merata di lima industri dan empat format iklan"
            "</div>",
            unsafe_allow_html=True,
        )
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            ind_df = filtered.groupby(["industry", "platform"]).size().reset_index(name="jumlah")
            fig_ind = go.Figure()
            for p in PLATFORMS:
                sub = ind_df[ind_df["platform"] == p]
                fig_ind.add_trace(go.Bar(x=sub["industry"], y=sub["jumlah"], name=p, marker_color=PLATFORM_COLORS[p]))
            fig_ind.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
            base_fig(fig_ind, height=265, title=dict(text="Jumlah Kampanye per Industri", font=dict(size=13)))
            fig_ind.update_xaxes(showgrid=False)
            fig_ind.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)", title="Kampanye")
            st.plotly_chart(fig_ind, width="stretch", config=PLOT_CONFIG)

        with col_d2:
            type_df = filtered.groupby(["campaign_type", "platform"]).size().reset_index(name="jumlah")
            fig_tp = go.Figure()
            for p in PLATFORMS:
                sub = type_df[type_df["platform"] == p]
                fig_tp.add_trace(go.Bar(x=sub["campaign_type"], y=sub["jumlah"], name=p, marker_color=PLATFORM_COLORS[p]))
            fig_tp.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
            base_fig(fig_tp, height=265, title=dict(text="Jumlah Kampanye per Format Iklan", font=dict(size=13)))
            fig_tp.update_xaxes(showgrid=False)
            fig_tp.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)", title="Kampanye")
            st.plotly_chart(fig_tp, width="stretch", config=PLOT_CONFIG)

        with st.expander("Lihat sampel baris data mentah (15 baris pertama)"):
            cols_show = ["date", "platform", "campaign_type", "industry", "country", "impressions", "clicks", "ad_spend", "conversions", "revenue", "ROAS"]
            st.dataframe(filtered[cols_show].head(15), width="stretch", hide_index=True)

        st.markdown(
            '<div class="callout-box">'
            "<strong>Jembatan ke tahap optimasi:</strong> data menunjukkan pola kinerja yang berbeda antarplatform, "
            "tetapi bobot masing-masing kriteria (CTR, CPC, CVR) tidak bisa ditentukan sekadar dari tebakan subjektif. "
            "Buka tab <strong>Optimasi AHP-GA</strong> di atas untuk melihat bagaimana Algoritma Genetika mencari "
            "kombinasi bobot AHP yang konsisten dan mengujinya pada periode baru."
            "</div>",
            unsafe_allow_html=True,
        )

# ==============================================================================
# TAB 2: OPTIMASI AHP-GA (PENJELASAN RINGKAS + STORYTELLING OPTIMASI)
# ==============================================================================
with tab_ahp_ga:
    # Pengantar tipis: Apa itu AHP-GA?
    st.markdown('<div class="chapter-tag-first">Pengantar Singkat &middot; Apa Itu AHP-GA?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "Menggabungkan struktur bobot AHP dengan pencarian otomatis Algoritma Genetika"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="story-p">'
        "Dalam metode ini, kita tidak menebak bobot kriteria secara manual dan juga tidak membiarkan bobot "
        "berubah bebas tanpa aturan. <strong>AHP</strong> menjaga agar bobot kriteria tetap lahir dari matriks "
        "perbandingan yang masuk akal secara logika, sementara <strong>Algoritma Genetika (GA)</strong> bertugas "
        "mencari kombinasi perbandingan terbaik berdasarkan rekam jejak data historis."
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="concept-grid">
            <div class="concept-card">
                <strong>1. Peran AHP</strong>
                Mengubah 3 nilai perbandingan kriteria (CTR:CPC, CTR:CVR, CPC:CVR) pada skala Saaty 1/9 sampai 9
                menjadi bobot kriteria dan mengecek konsistensinya (syarat CR &le; 0,10).
            </div>
            <div class="concept-card">
                <strong>2. Peran Algoritma Genetika</strong>
                Mencoba banyak kandidat matriks lalu berevolusi lewat seleksi, persilangan (crossover), dan mutasi
                agar urutan rekomendasi bulan berjalan paling cocok dengan ROAS bulan depan.
            </div>
            <div class="concept-card">
                <strong>3. Evaluasi Kronologis</strong>
                Model hanya belajar dari 6 bulan awal (Train), memilih setelan di Validasi, lalu diuji secara jujur
                pada 3 bulan akhir (Test Okt-Des) yang belum pernah dilihat sebelumnya.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # KONFLIK: KENAPA AHP AWAL MELESET
    # --------------------------------------------------------------------------
    st.markdown('<div class="chapter-tag">01 &middot; Masalah Bobot Awal</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "Ketika bobot ditebak secara intuitif, Google Ads dan Meta Ads tertukar posisi"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="timeline-bar">'
        '<div class="tl-seg tl-train"><strong>Train (6 pasang)</strong><br/>Jan-Jun &rarr; target Feb-Jul</div>'
        '<div class="tl-seg tl-valid"><strong>Validasi (2)</strong><br/>Jul-Agu &rarr; Agu-Sep</div>'
        '<div class="tl-seg tl-test"><strong>Test (3 pasang)</strong><br/>Sep-Nov &rarr; target Okt-Des</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    init_train_corr = mean_correlation(initial_weights, TRAIN_IDX, ds.local_priorities, ds.next_roas)
    init_test_corr = mean_correlation(initial_weights, TEST_IDX, ds.local_priorities, ds.next_roas)

    st.markdown(
        '<div class="story-p">'
        "Dengan asumsi AHP awal yang menjagokan konversi (<strong>CVR 53,9%</strong>, <strong>CTR 29,7%</strong>, "
        "<strong>CPC 16,4%</strong>; CR = 0,0079), faktor CVR yang sebenarnya seragam antarplatform tidak mampu "
        "membedakan kinerja. Akibatnya, CTR Google yang lebih tinggi mendorong Google Ads di atas Meta Ads — "
        "berlawanan dengan ROAS aktual."
        "</div>",
        unsafe_allow_html=True,
    )

    # Slope chart AHP awal vs ROAS aktual (Jan -> Feb 2024)
    jan_scores_init = ds.local_priorities[0] @ initial_weights
    feb_roas = ds.next_roas[0]
    pred_r = ranks(jan_scores_init)
    act_r = ranks(feb_roas)

    fig_slope = go.Figure()
    for idx_p, p in enumerate(PLATFORMS):
        r_left = pred_r[idx_p]
        r_right = act_r[idx_p]
        mismatch = r_left != r_right
        line_color = COLOR_RED if mismatch else COLOR_LIGHT
        text_color = COLOR_RED if mismatch else "#64748B"

        fig_slope.add_trace(go.Scatter(
            x=[0, 1], y=[r_left, r_right], mode="lines+markers",
            line=dict(color=line_color, width=3.2 if mismatch else 2.2),
            marker=dict(size=10, color=line_color), showlegend=False, hoverinfo="skip",
        ))
        fig_slope.add_annotation(
            x=-0.04, y=r_left, xanchor="right", showarrow=False,
            text=f"<b>#{int(r_left)} {p}</b>  (skor {jan_scores_init[idx_p]:.3f})",
            font=dict(size=12, color=text_color),
        )
        fig_slope.add_annotation(
            x=1.04, y=r_right, xanchor="left", showarrow=False,
            text=f"<b>#{int(r_right)} {p}</b>  (ROAS {feb_roas[idx_p]:.2f}x)",
            font=dict(size=12, color=text_color),
        )
    fig_slope.add_annotation(
        x=0.5, y=2.55, showarrow=False,
        text="Urutan tertukar (korelasi Spearman = 0,50)",
        font=dict(size=11, color=COLOR_RED),
    )
    fig_slope.update_xaxes(
        range=[-0.60, 1.62], tickvals=[0, 1],
        ticktext=["<b>Rekomendasi AHP Awal</b><br>(indikator Jan 2024)", "<b>ROAS Aktual</b><br>(teramati Feb 2024)"],
        showgrid=False, zeroline=False, side="top",
    )
    fig_slope.update_yaxes(range=[3.35, 0.55], showticklabels=False, showgrid=False, zeroline=False)
    base_fig(fig_slope, height=255)
    fig_slope.update_layout(margin=dict(t=55, b=12, l=10, r=10))
    st.plotly_chart(fig_slope, width="stretch", config=PLOT_CONFIG)

    # --------------------------------------------------------------------------
    # OPTIMASI GA: KONTROL INLINE + PERGESERAN BOBOT + KONVERGENSI + PARETO
    # --------------------------------------------------------------------------
    st.markdown('<div class="chapter-tag">02 &middot; Optimasi Bobot dengan GA</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "GA memangkas bobot CVR menjadi 10% dan menaikkan CPC ke 64% sambil menjaga CR tetap konsisten"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="control-label">Atur parameter solver GA secara langsung</div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.2, 1.0, 1.0])
    pop_size = c1.slider("Populasi", 10, 60, step=5, key="pop_size")
    generations = c2.slider("Generasi", 10, 100, step=5, key="generations")
    mutation_rate = c3.slider("Mutasi", 0.05, 0.50, step=0.05, key="mutation_rate")
    cr_limit = c4.slider("Batas CR", 0.05, 0.15, step=0.01, key="cr_limit")
    seed = int(c5.number_input("Seed", min_value=1, max_value=9999, step=1, key="seed"))

    ga_res, rs_genes, eval_budget = cached_ga_run(
        pop_size=pop_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=0.80,
        seed=seed,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )
    best_genes = ga_res["best_genes"]
    best_weights = ga_res["best_weights"]
    best_cr = ga_res["best_cr"]
    rs_weights, _ = ahp(rs_genes)

    ga_test_score = mean_correlation(best_weights, TEST_IDX, ds.local_priorities, ds.next_roas)
    equal_test_score = mean_correlation(EQUAL_WEIGHTS, TEST_IDX, ds.local_priorities, ds.next_roas)
    rs_test_score = mean_correlation(rs_weights, TEST_IDX, ds.local_priorities, ds.next_roas)

    # Dumbbell shift chart
    crit_order = ["CVR", "CTR", "CPC"]
    crit_idx = [CRITERIA.index(c) for c in crit_order]
    fig_shift = go.Figure()
    for y_pos, (cname, ci) in enumerate(zip(crit_order, crit_idx)):
        w_old = initial_weights[ci] * 100
        w_new = best_weights[ci] * 100
        delta = w_new - w_old
        accent = COLOR_TEAL if delta > 5 else (COLOR_RED if delta < -5 else COLOR_MUTED)

        fig_shift.add_trace(go.Scatter(
            x=[w_old, w_new], y=[cname, cname], mode="lines",
            line=dict(color=accent, width=3.2), showlegend=False, hoverinfo="skip",
        ))
        fig_shift.add_trace(go.Scatter(
            x=[w_old], y=[cname], mode="markers+text",
            marker=dict(size=11, color=COLOR_LIGHT, line=dict(color="#64748B", width=1.5)),
            text=[f"{w_old:.1f}%"], textposition="bottom center",
            textfont=dict(size=11, color="#64748B"),
            name="AHP awal" if y_pos == 0 else None, showlegend=(y_pos == 0), hoverinfo="skip",
        ))
        fig_shift.add_trace(go.Scatter(
            x=[w_new], y=[cname], mode="markers+text",
            marker=dict(size=13, color=accent),
            text=[f"<b>{w_new:.1f}%</b> ({delta:+.1f} poin)"], textposition="top center",
            textfont=dict(size=12, color=accent),
            name="Hasil AHP-GA" if y_pos == 0 else None, showlegend=(y_pos == 0), hoverinfo="skip",
        ))
    fig_shift.update_xaxes(range=[0, 82], ticksuffix="%", title="Bobot Kriteria (%)", gridcolor="rgba(148, 163, 184, 0.2)")
    fig_shift.update_yaxes(showgrid=False)
    base_fig(fig_shift, height=250, legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1))
    st.plotly_chart(fig_shift, width="stretch", config=PLOT_CONFIG)
    st.markdown(
        f'<div class="chart-caption">'
        f"Gen terbaik: <strong>[{', '.join(format_saaty(g) for g in best_genes)}]</strong> &middot; "
        f"<strong>CR = {best_cr:.4f}</strong> ({'layak, <= batas' if best_cr <= cr_limit else 'melewati batas'} {cr_limit:.2f}) &middot; "
        f"waktu {ga_res['elapsed']*1000:.0f} ms ({eval_budget:,} evaluasi)."
        f"</div>",
        unsafe_allow_html=True,
    )

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        hist = ga_res["history"]
        gen_axis = list(range(len(hist)))
        first_peak_gen = int(np.argmax(hist))
        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(
            x=gen_axis, y=hist, mode="lines", name="Terbaik (train)",
            line=dict(color=COLOR_DARK, width=2.8),
        ))
        fig_conv.add_trace(go.Scatter(
            x=gen_axis, y=ga_res["feasible_mean_history"], mode="lines", name="Rata-rata layak",
            line=dict(color=COLOR_MUTED, width=1.8, dash="dot"),
        ))
        fig_conv.add_annotation(
            x=first_peak_gen, y=hist[first_peak_gen],
            text=f"Mencapai {hist[first_peak_gen]:.2f}<br>di gen {first_peak_gen}",
            showarrow=True, arrowhead=2, ax=32, ay=28,
            font=dict(size=11, color=COLOR_DARK),
        )
        base_fig(fig_conv, height=275, title=dict(text="Lintasan Konvergensi GA", font=dict(size=13)))
        fig_conv.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
        fig_conv.update_xaxes(title="Generasi", showgrid=False)
        fig_conv.update_yaxes(title="Spearman (Train)", gridcolor="rgba(148, 163, 184, 0.2)")
        st.plotly_chart(fig_conv, width="stretch", config=PLOT_CONFIG)

    with col_p2:
        pareto_df = compute_pareto_front(ga_res["archive"], only_feasible=True)
        infeasible_df = ga_res["archive"][~ga_res["archive"]["layak"]]
        dominated = pareto_df[~pareto_df["pareto_optimal"]]
        front = pareto_df[pareto_df["pareto_optimal"]].sort_values("CR")

        fig_pareto = go.Figure()
        if not infeasible_df.empty:
            fig_pareto.add_trace(go.Scatter(
                x=infeasible_df["CR"], y=infeasible_df["korelasi_train"],
                mode="markers", name="CR > batas",
                marker=dict(color=COLOR_LIGHT, size=6, symbol="x"),
                text=infeasible_df["gen"],
                hovertemplate="Gen %{text}<br>CR: %{x:.4f}<br>Train: %{y:.4f}<extra></extra>",
            ))
        if not dominated.empty:
            fig_pareto.add_trace(go.Scatter(
                x=dominated["CR"], y=dominated["korelasi_train"],
                mode="markers", name="Layak",
                marker=dict(color="#93C5FD", size=7, opacity=0.75),
                text=dominated["gen"],
                hovertemplate="Gen %{text}<br>CR: %{x:.4f}<br>Train: %{y:.4f}<extra></extra>",
            ))
        if not front.empty:
            fig_pareto.add_trace(go.Scatter(
                x=front["CR"], y=front["korelasi_train"],
                mode="lines+markers", name="Front Pareto",
                line=dict(color=COLOR_RED, width=2.2),
                marker=dict(color=COLOR_RED, size=10, symbol="diamond"),
                text=front["gen"],
                hovertemplate="<b>Pareto</b> %{text}<br>CR: %{x:.4f}<br>Train: %{y:.4f}<extra></extra>",
            ))
        fig_pareto.add_vline(x=cr_limit, line_dash="dot", line_color=COLOR_RED)
        base_fig(fig_pareto, height=275, title=dict(text="Trade-off: Korelasi vs. Konsistensi (Pareto)", font=dict(size=13)))
        fig_pareto.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
        fig_pareto.update_xaxes(title="CR (makin kiri makin konsisten)", showgrid=False)
        fig_pareto.update_yaxes(title="Spearman (Train)", gridcolor="rgba(148, 163, 184, 0.2)")
        st.plotly_chart(fig_pareto, width="stretch", config=PLOT_CONFIG)

    r_col1, r_col2 = st.columns([3.8, 1.3])
    r_col1.caption("Perubahan slider langsung menjalankan ulang GA serta memperbarui grafik konvergensi, Pareto, dan hasil uji.")
    r_col2.button("Setelan notebook", on_click=_reset_ga_controls, width="stretch")

    # --------------------------------------------------------------------------
    # EVALUASI PERIODE UJI & PEMBANDING RANDOM SEARCH
    # --------------------------------------------------------------------------
    st.markdown('<div class="chapter-tag">03 &middot; Pembuktian pada Periode Baru</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "Pada periode uji Oktober-Desember 2024, urutan rekomendasi cocok sepenuhnya"
        "</div>",
        unsafe_allow_html=True,
    )

    col_res1, col_res2 = st.columns([1.0, 1.2])
    with col_res1:
        m_names = ["AHP awal", "Bobot setara", "Random search", "AHP-GA"]
        m_vals = [init_test_corr, equal_test_score, rs_test_score, ga_test_score]
        m_cols = [COLOR_RED, COLOR_LIGHT, COLOR_MUTED, COLOR_TEAL]
        fig_cmp = go.Figure(go.Bar(
            y=m_names, x=m_vals, orientation="h",
            marker_color=m_cols,
            text=[f"<b>{v:.2f}</b>" if n == "AHP-GA" else f"{v:.2f}" for n, v in zip(m_names, m_vals)],
            textposition="outside", showlegend=False,
        ))
        fig_cmp.update_xaxes(range=[0, 1.22], showticklabels=False, showgrid=False, zeroline=False)
        fig_cmp.update_yaxes(showgrid=False)
        base_fig(fig_cmp, height=245, title=dict(text="Korelasi Spearman pada Test (Okt-Des)", font=dict(size=13)))
        st.plotly_chart(fig_cmp, width="stretch", config=PLOT_CONFIG)

    with col_res2:
        rec_df = build_recommendations(best_weights, TEST_IDX, ds.months, ds.local_priorities, ds.next_roas)
        rec_sorted = rec_df.sort_values(["bulan_target", "peringkat_rekomendasi"])
        fig_test = go.Figure()
        for p in ["TikTok Ads", "Meta Ads", "Google Ads"]:
            sub = rec_sorted[rec_sorted["platform"] == p]
            fig_test.add_trace(go.Bar(
                x=sub["bulan_target"], y=sub["skor"], name=p,
                marker_color=PLATFORM_COLORS[p],
                text=[f"#{int(r)} ({roas:.1f}x)" for r, roas in zip(sub["peringkat_rekomendasi"], sub["ROAS_aktual"])],
                textposition="outside", textfont=dict(size=10),
            ))
        fig_test.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
        fig_test.update_xaxes(showgrid=False)
        fig_test.update_yaxes(range=[0, 0.58], title="Skor AHP-GA", gridcolor="rgba(148, 163, 184, 0.2)")
        base_fig(fig_test, height=245, title=dict(text="Skor Rekomendasi & ROAS Aktual (Label Batang)", font=dict(size=13)))
        st.plotly_chart(fig_test, width="stretch", config=PLOT_CONFIG)

    st.markdown(
        f'<div class="callout-box">'
        f"<strong>Catatan kritis:</strong> AHP-GA menaikkan korelasi uji dari <strong>{init_test_corr:.2f}</strong> "
        f"menjadi <strong>{ga_test_score:.2f}</strong>. Namun <em>Random Search</em> dengan anggaran evaluasi sama "
        f"({eval_budget:,} evaluasi) juga mencapai <strong>{rs_test_score:.2f}</strong> karena ruang 3 gen hanya "
        f"memuat 4.913 kombinasi (17<sup>3</sup>). Jadi eksperimen ini membuktikan pencarian bobot komputasional "
        f"jauh mengungguli tebakan awal, namun pada skala 3 kriteria belum membuktikan keunggulan mekanisme evolusi "
        f"GA atas pencarian acak."
        f"</div>",
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIMULASI & SENSITIVITAS
    # --------------------------------------------------------------------------
    st.markdown('<div class="chapter-tag">04 &middot; Uji Ketahanan &amp; Simulasi Bobot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="chapter-headline">'
        "Bobot tetap stabil pada gangguan +-10%, dan baru goyah jika peran CPC diturunkan drastis"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="story-p">'
        "Geser ketiga slider di bawah untuk melihat kapan urutan rekomendasi periode uji mulai berubah."
        "</div>",
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3)
    raw_ctr = s1.slider("Bobot relatif CTR", 0.01, 1.00, float(round(best_weights[0], 3)), 0.01)
    raw_cpc = s2.slider("Bobot relatif CPC", 0.01, 1.00, float(round(best_weights[1], 3)), 0.01)
    raw_cvr = s3.slider("Bobot relatif CVR", 0.01, 1.00, float(round(best_weights[2], 3)), 0.01)

    sim_w = np.array([raw_ctr, raw_cpc, raw_cvr], dtype=float)
    sim_w = sim_w / sim_w.sum()
    sim_test = mean_correlation(sim_w, TEST_IDX, ds.local_priorities, ds.next_roas)
    sim_rec = build_recommendations(sim_w, TEST_IDX, ds.months, ds.local_priorities, ds.next_roas)
    perfect_months = int(sim_rec.groupby("bulan_target")["cocok"].all().sum())

    status_cls = "callout-box" if sim_test >= 0.99 else "callout-warn"
    st.markdown(
        f'<div class="{status_cls}">'
        f"Dengan komposisi <strong>CTR {sim_w[0]*100:.0f}% &middot; CPC {sim_w[1]*100:.0f}% &middot; CVR {sim_w[2]*100:.0f}%</strong>, "
        f"korelasi Test = <strong>{sim_test:.2f}</strong> "
        f"(<strong>{perfect_months} dari 3 bulan</strong> cocok dengan peringkat ROAS aktual)."
        f"</div>",
        unsafe_allow_html=True,
    )

    col_s1, col_s2 = st.columns([1.25, 1])
    with col_s1:
        sweep_df = run_sensitivity_sweep(best_weights, ds.local_priorities, ds.next_roas)
        fig_sens = go.Figure()
        sens_colors = {"CTR": COLOR_BLUE, "CPC": COLOR_TEAL, "CVR": COLOR_AMBER}
        for crit in CRITERIA:
            sub = sweep_df[sweep_df["kriteria_diubah"] == crit]
            fig_sens.add_trace(go.Scatter(
                x=sub["perubahan_persen"], y=sub["korelasi_test"],
                mode="lines+markers", name=crit,
                line=dict(color=sens_colors[crit], width=2.4), marker=dict(size=6),
            ))
        fig_sens.add_vrect(
            x0=-10, x1=10, fillcolor="rgba(15, 118, 110, 0.10)", line_width=0,
            annotation_text="Zona +-10%", annotation_position="top left",
        )
        fig_sens.update_xaxes(title="Gangguan satu bobot (%)", showgrid=False)
        fig_sens.update_yaxes(range=[-0.1, 1.08], title="Korelasi Test", gridcolor="rgba(148, 163, 184, 0.2)")
        base_fig(fig_sens, height=270, title=dict(text="Uji Sensitivitas Sistematis (-50% s.d. +50%)", font=dict(size=13)))
        fig_sens.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
        st.plotly_chart(fig_sens, width="stretch", config=PLOT_CONFIG)

    with col_s2:
        sim_compact = []
        for m_str, grp in sim_rec.sort_values(["bulan_target", "peringkat_rekomendasi"]).groupby("bulan_target"):
            urutan = " > ".join(p.replace(" Ads", "") for p in grp["platform"])
            sesuai = "Cocok" if grp["cocok"].all() else "Tertukar"
            sim_compact.append({"Bulan": m_str, "Urutan Rekomendasi": urutan, "Status": sesuai})
        st.markdown("**Hasil Peringkat Simulasi (Okt-Des)**")
        st.dataframe(pd.DataFrame(sim_compact), width="stretch", hide_index=True)
        st.caption("Urutan ROAS aktual pada ketiga bulan uji adalah TikTok > Meta > Google.")

    # --------------------------------------------------------------------------
    # LAMPIRAN TEKNIS (OPSIONAL UNTUK TANYA JAWAB)
    # --------------------------------------------------------------------------
    st.markdown('<div class="chapter-tag">Lampiran Teknis (Untuk Sesi Tanya Jawab)</div>', unsafe_allow_html=True)

    with st.expander("Lampiran 1: Penelusuran hitungan per bulan (data mentah -> prioritas lokal -> skor)"):
        pair_options = [
            f"{row['bulan_indikator']} -> Target {row['bulan_target']} ({row['bagian'].upper()})"
            for _, row in ds.split_table.iterrows()
        ]
        selected_pair = st.selectbox("Pilih pasangan bulan:", pair_options, index=0)
        idx = pair_options.index(selected_pair)
        cur_m = ds.months[idx]
        nxt_m = ds.months[idx + 1]

        raw_m = ds.monthly.loc[cur_m].reindex(PLATFORMS)[CRITERIA]
        lp_df = pd.DataFrame(ds.local_priorities[idx], index=PLATFORMS, columns=["CTR (norm)", "1/CPC (norm)", "CVR (norm)"])
        scores_ga = ds.local_priorities[idx] @ best_weights
        scores_init = ds.local_priorities[idx] @ initial_weights
        roas_next = ds.next_roas[idx]
        trace_df = pd.DataFrame({
            "Skor Awal": scores_init,
            "Rank Awal": ranks(scores_init).astype(int),
            "Skor GA": scores_ga,
            "Rank GA": ranks(scores_ga).astype(int),
            f"ROAS {nxt_m}": roas_next,
            "Rank ROAS": ranks(roas_next).astype(int),
        }, index=PLATFORMS)

        st.markdown(f"**Indikator mentah ({cur_m})**")
        st.dataframe(raw_m.style.format("{:.4f}"), width="stretch")
        st.markdown(f"**Prioritas lokal ternormalisasi ({cur_m})**")
        st.dataframe(lp_df.style.format("{:.4f}"), width="stretch")
        st.markdown(f"**Skor rekomendasi vs. ROAS aktual ({nxt_m})**")
        st.dataframe(trace_df.style.format({"Skor Awal": "{:.4f}", "Skor GA": "{:.4f}", f"ROAS {nxt_m}": "{:.2f}x"}), width="stretch")
        st.caption(
            f"Korelasi Spearman pasangan ini: AHP awal = {spearman(scores_init, roas_next):.4f}, "
            f"AHP-GA = {spearman(scores_ga, roas_next):.4f}."
        )

    with st.expander("Lampiran 2: Benchmark 4 konfigurasi parameter x 5 seed & matriks AHP terpilih"):
        _, sum_df, _ = cached_benchmark(
            generations=generations, crossover_rate=0.80, cr_limit=cr_limit, initial_genes=initial_genes,
        )
        st.dataframe(
            sum_df.style.format({
                "mutasi": "{:.2f}", "train_mean": "{:.4f}", "train_std": "{:.4f}",
                "validasi_mean": "{:.4f}", "validasi_std": "{:.4f}",
                "test_mean": "{:.4f}", "detik_mean": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )
        details = ahp_details(best_genes)
        st.markdown("**Matriks perbandingan berpasangan AHP-GA (run aktif)**")
        st.dataframe(pd.DataFrame(details["matrix"], index=CRITERIA, columns=CRITERIA).style.format("{:.4f}"), width="stretch")
        st.caption(f"Eigenvalue ~ {details['eigenvalue']:.4f} | CI = {details['ci']:.4f} | RI = 0,58 | CR = {details['cr']:.4f}")

    with st.expander("Lampiran 3: Formulasi matematis lengkap dan keterbatasan"):
        st.latex(
            r"x = (a, b, c) \in \left\{\tfrac{1}{9}, \dots, 1, \dots, 9\right\}^3, \quad "
            r"A(x) = \begin{bmatrix} 1 & a & b \\ 1/a & 1 & c \\ 1/b & 1/c & 1 \end{bmatrix}"
        )
        st.latex(
            r"w_i = \frac{1}{3}\sum_{j=1}^{3}\frac{A_{ij}}{\sum_{k=1}^{3} A_{kj}}, \qquad "
            r"\lambda_{\max} \approx \frac{1}{3}\sum_{i=1}^{3}\frac{(Aw)_i}{w_i}, \qquad "
            r"\text{CI} = \frac{\lambda_{\max}-3}{2}, \qquad \text{CR} = \frac{\text{CI}}{0.58}"
        )
        st.latex(
            r"S_{p,t} = \sum_{j=1}^{3} w_j v_{pj,t}, \qquad "
            r"\text{fitness}(x) = \begin{cases} "
            r"\frac{1}{|T_{\text{train}}|} \sum_{t \in T_{\text{train}}} \rho(S_t, \text{ROAS}_{t+1}), & \text{CR}(x) \le 0.10 \\ "
            r"-2 - \text{CR}(x), & \text{CR}(x) > 0.10 "
            r"\end{cases}"
        )
        st.markdown(
            """
            **Adaptasi dari Pradini dkk. (2024):** indikator kuantitatif bulanan (`CTR`, `CPC`, `CVR`) pada 3 platform,
            mutasi penggantian nilai pada skala Saaty, penegakan kendala konsistensi `CR <= 0,10` lewat penalti,
            dan evaluasi kronologis (Train, Validasi, Test).

            **Keterbatasan:** dataset sintetis, hanya 3 alternatif dan 11 pasangan bulan, serta agregasi bulanan
            mencampur negara, industri, dan format kampanye sehingga bukan perbandingan kausal antarplatform.
            """
        )
