"""Data Storytelling Interaktif: Optimasi Bobot AHP menggunakan Algoritma Genetika.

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
    SAATY_SCALE,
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
    page_title="Cerita Data: Optimasi Bobot AHP-GA",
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
        max-width: 860px;
        padding-top: 4.4rem;
        padding-bottom: 5rem;
    }
    .kicker {
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 2.25rem;
        font-weight: 700;
        line-height: 1.22;
        letter-spacing: -0.02em;
        margin-bottom: 0.9rem;
    }
    .hero-lead {
        font-size: 1.08rem;
        line-height: 1.7;
        opacity: 0.88;
        margin-bottom: 1rem;
    }
    .quiet-meta {
        font-size: 0.84rem;
        color: #64748B;
        line-height: 1.55;
        padding-top: 0.75rem;
        border-top: 1px solid rgba(148, 163, 184, 0.28);
        margin-bottom: 2.2rem;
    }
    .chapter-tag {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0F766E;
        margin-top: 2.8rem;
        margin-bottom: 0.25rem;
    }
    .chapter-headline {
        font-size: 1.52rem;
        font-weight: 700;
        line-height: 1.3;
        letter-spacing: -0.015em;
        margin-bottom: 0.65rem;
    }
    .story-p {
        font-size: 0.99rem;
        line-height: 1.72;
        opacity: 0.9;
        margin-bottom: 1.1rem;
    }
    .callout-box {
        border-left: 3px solid #0F766E;
        padding: 0.75rem 1.05rem;
        background-color: rgba(15, 118, 110, 0.06);
        border-radius: 0 0.35rem 0.35rem 0;
        font-size: 0.94rem;
        line-height: 1.65;
        margin: 1rem 0 1.4rem 0;
    }
    .callout-warn {
        border-left: 3px solid #B91C1C;
        padding: 0.75rem 1.05rem;
        background-color: rgba(185, 28, 28, 0.06);
        border-radius: 0 0.35rem 0.35rem 0;
        font-size: 0.94rem;
        line-height: 1.65;
        margin: 1rem 0 1.4rem 0;
    }
    .timeline-bar {
        display: flex;
        gap: 6px;
        margin: 0.8rem 0 1.3rem 0;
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
        gap: 1.6rem;
        padding: 0.85rem 0;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        margin: 0.6rem 0 1.4rem 0;
    }
    .stat-item .stat-val {
        font-size: 1.35rem;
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
        margin-top: -0.4rem;
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }
    .control-label {
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def base_fig(fig: go.Figure, height: int = 300, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(t=32, b=24, l=12, r=16),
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


# Default state untuk kontrol GA inline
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

# Hitung baseline & ringkasan global
initial_genes = tuple(DEFAULT_INITIAL_GENES)
initial_weights, initial_cr = ahp(initial_genes)

overall = (
    raw_df.groupby("platform")[["impressions", "clicks", "ad_spend", "conversions", "revenue"]]
    .sum()
    .reindex(PLATFORMS)
)
overall["CTR"] = (overall["clicks"] / overall["impressions"]) * 100
overall["CPC"] = overall["ad_spend"] / overall["clicks"]
overall["CVR"] = (overall["conversions"] / overall["clicks"]) * 100
overall["ROAS"] = overall["revenue"] / overall["ad_spend"]

total_spend = raw_df["ad_spend"].sum()
total_rev = raw_df["revenue"].sum()

# ==============================================================================
# PEMBUKA / HOOK
# ==============================================================================
st.markdown('<div class="kicker">Proyek UAS Teknik Optimasi &middot; S1 Sains Data UNESA</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-title">'
    "Mengapa Intuisi Kita Salah Memeringkat Platform Iklan — dan Bagaimana Algoritma Genetika Memperbaikinya"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-lead">'
    "Di akhir setiap bulan, tim pemasaran harus memutuskan urutan prioritas tiga platform iklan "
    "(Google Ads, Meta Ads, dan TikTok Ads) untuk bulan berikutnya. "
    "Berbekal 1.800 catatan kampanye sepanjang 2024, cerita ini menelusuri mengapa tebakan bobot kriteria "
    "yang terdengar masuk akal justru salah mengurutkan platform — dan bagaimana Algoritma Genetika "
    "menemukan pembobotan AHP yang konsisten sekaligus selaras dengan imbal hasil aktual."
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="quiet-meta">'
    "Sumber data: Global Ads Performance (Nudrat Abbas, Kaggle, CC0, data sintetis 1.800 baris tahun 2024). "
    "Adaptasi metode dari Pradini dkk. (2024). Seluruh hasil berlaku untuk eksperimen komputasional ini, "
    "bukan bukti keunggulan platform di dunia nyata."
    "</div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# BABAK 1 — SETUP: MENGENAL DATANYA
# ==============================================================================
st.markdown('<div class="chapter-tag">01 &middot; Mengenal Data</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chapter-headline">'
    "Tingkat konversi ketiganya hampir identik, tetapi biaya klik Google Ads lebih dari dua kali lipat TikTok Ads"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="story-p">'
    "Dataset merekam 1.800 kampanye iklan dari Januari hingga Desember 2024 lintas 7 negara, 5 industri "
    "(EdTech, SaaS, Fintech, E-commerce, Healthcare), dan 4 format iklan (Search, Video, Shopping, Display). "
    "Setiap bulan, data mentah diringkas menjadi tiga indikator penilai — <strong>CTR</strong> (daya tarik klik), "
    "<strong>CPC</strong> (biaya per klik), dan <strong>CVR</strong> (rasio konversi) — lalu hasilnya dievaluasi "
    "terhadap <strong>ROAS</strong> (pendapatan per dolar biaya iklan) di bulan berikutnya."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="stat-inline">
        <div class="stat-item"><div class="stat-val">1.800</div><div class="stat-lbl">Kampanye (Jan-Des 2024)</div></div>
        <div class="stat-item"><div class="stat-val">3 Platform</div><div class="stat-lbl">Google 720 &middot; Meta 630 &middot; TikTok 450</div></div>
        <div class="stat-item"><div class="stat-val">${total_spend/1e6:.2f} jt</div><div class="stat-lbl">Total belanja iklan</div></div>
        <div class="stat-item"><div class="stat-val">${total_rev/1e6:.2f} jt</div><div class="stat-lbl">Total pendapatan (ROAS {total_rev/total_spend:.2f}x)</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Visual 1: Small Multiples 4 panel sejajar dengan spotlight warna (abu-abu untuk konteks, warna untuk temuan)
order_display = ["TikTok Ads", "Meta Ads", "Google Ads"]
ov = overall.reindex(order_display)

fig_sm = make_subplots(
    rows=1,
    cols=4,
    shared_yaxes=True,
    subplot_titles=[
        "CTR (daya tarik)<br><sup>Benefit: makin tinggi makin baik</sup>",
        "CPC (biaya per klik)<br><sup>Cost: makin murah makin baik</sup>",
        "CVR (konversi)<br><sup>Hampir seragam di ~4,6%</sup>",
        "ROAS (imbal hasil)<br><sup>Acuan evaluasi bulan depan</sup>",
    ],
    horizontal_spacing=0.07,
)

fig_sm.add_trace(go.Bar(
    y=order_display, x=ov["CTR"], orientation="h",
    marker_color=[COLOR_TEAL, COLOR_LIGHT, COLOR_MUTED],
    text=[f"{v:.2f}%" for v in ov["CTR"]], textposition="outside",
    showlegend=False,
), row=1, col=1)

fig_sm.add_trace(go.Bar(
    y=order_display, x=ov["CPC"], orientation="h",
    marker_color=[COLOR_TEAL, COLOR_LIGHT, COLOR_RED],
    text=[f"${v:.2f}" for v in ov["CPC"]], textposition="outside",
    showlegend=False,
), row=1, col=2)

fig_sm.add_trace(go.Bar(
    y=order_display, x=ov["CVR"], orientation="h",
    marker_color=[COLOR_LIGHT, COLOR_LIGHT, COLOR_LIGHT],
    text=[f"{v:.2f}%" for v in ov["CVR"]], textposition="outside",
    showlegend=False,
), row=1, col=3)

fig_sm.add_trace(go.Bar(
    y=order_display, x=ov["ROAS"], orientation="h",
    marker_color=[COLOR_TEAL, COLOR_BLUE, COLOR_MUTED],
    text=[f"{v:.2f}x" for v in ov["ROAS"]], textposition="outside",
    showlegend=False,
), row=1, col=4)

fig_sm.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
fig_sm.update_xaxes(range=[0, 7.6], row=1, col=1)
fig_sm.update_xaxes(range=[0, 3.0], row=1, col=2)
fig_sm.update_xaxes(range=[0, 6.6], row=1, col=3)
fig_sm.update_xaxes(range=[0, 10.2], row=1, col=4)
fig_sm.update_yaxes(showgrid=False, categoryorder="array", categoryarray=["Google Ads", "Meta Ads", "TikTok Ads"])
base_fig(fig_sm, height=235)
fig_sm.update_layout(margin=dict(t=56, b=10, l=10, r=10))
st.plotly_chart(fig_sm, width="stretch", config=PLOT_CONFIG)
st.markdown(
    '<div class="chart-caption">'
    "Agregat 2024 (rasio total pembilang dibagi total penyebut). Perhatikan panel CVR yang hampir rata, "
    "sementara biaya klik Google Ads ($2,16) jauh menekan ROAS-nya (3,47x) dibanding Meta (5,66x) dan TikTok (7,62x)."
    "</div>",
    unsafe_allow_html=True,
)

with st.expander("Lihat pola data bulan ke bulan sepanjang 2024"):
    monthly_reset = ds.monthly.reset_index()
    monthly_reset["month_str"] = monthly_reset["month"].astype(str)
    m_pick = st.radio("Indikator:", ["ROAS", "CPC", "CTR", "CVR"], horizontal=True)
    fig_m = go.Figure()
    for p in PLATFORMS:
        sub = monthly_reset[monthly_reset["platform"] == p]
        fig_m.add_trace(go.Scatter(
            x=sub["month_str"], y=sub[m_pick], mode="lines+markers", name=p,
            line=dict(color=PLATFORM_COLORS[p], width=2.4), marker=dict(size=6),
        ))
    base_fig(fig_m, height=270, legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig_m.update_xaxes(showgrid=False)
    fig_m.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)", title=m_pick)
    st.plotly_chart(fig_m, width="stretch", config=PLOT_CONFIG)

# ==============================================================================
# BABAK 2 — KONFLIK: KENAPA TEBAKAN AWAL MELESET
# ==============================================================================
st.markdown('<div class="chapter-tag">02 &middot; Konflik</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chapter-headline">'
    "Ketika bobot ditebak secara intuitif, Google Ads dan Meta Ads justru tertukar posisi"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="story-p">'
    "Untuk menguji rekomendasi secara realistis (tanpa membocorkan masa depan), 12 bulan data dibagi berurutan "
    "menjadi 11 pasangan bulan: indikator bulan <em>t</em> memeringkat platform untuk bulan <em>t+1</em>. "
    "Enam pasang pertama dipakai untuk melatih bobot, dua pasang tengah untuk memilih konfigurasi, dan tiga "
    "pasang terakhir disimpan tertutup untuk ujian akhir."
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="timeline-bar">
        <div class="tl-seg tl-train"><strong>Train (6 pasang)</strong><br/>Jan-Jun &rarr; target Feb-Jul</div>
        <div class="tl-seg tl-valid"><strong>Validasi (2)</strong><br/>Jul-Agu &rarr; Agu-Sep</div>
        <div class="tl-seg tl-test"><strong>Test (3 pasang)</strong><br/>Sep-Nov &rarr; target Okt-Des</div>
    </div>
    """,
    unsafe_allow_html=True,
)

init_train_corr = mean_correlation(initial_weights, TRAIN_IDX, ds.local_priorities, ds.next_roas)
init_test_corr = mean_correlation(initial_weights, TEST_IDX, ds.local_priorities, ds.next_roas)

st.markdown(
    '<div class="story-p">'
    "Bayangkan di awal kita memakai asumsi AHP yang terdengar wajar bagi banyak pemasar: konversi adalah "
    "yang terpenting (<strong>CVR 53,9%</strong>), disusul daya tarik klik (<strong>CTR 29,7%</strong>), "
    "dan terakhir biaya klik (<strong>CPC 16,4%</strong>). Apa yang terjadi saat bobot itu dipakai "
    "memeringkat platform di Januari untuk menebak ROAS Februari?"
    "</div>",
    unsafe_allow_html=True,
)

# Visual 2: Slope chart peringkat AHP awal vs ROAS aktual (Jan -> Feb 2024)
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
    line_width = 3.2 if mismatch else 2.2
    text_color = COLOR_RED if mismatch else "#64748B"

    fig_slope.add_trace(go.Scatter(
        x=[0, 1],
        y=[r_left, r_right],
        mode="lines+markers",
        line=dict(color=line_color, width=line_width),
        marker=dict(size=10, color=line_color),
        showlegend=False,
        hoverinfo="skip",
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
    x=0.5, y=2.52, showarrow=False,
    text="Posisi tertukar: Meta Ads dikira paling lemah,<br>padahal ROAS-nya jauh di atas Google Ads",
    font=dict(size=11, color=COLOR_RED),
)
fig_slope.update_xaxes(
    range=[-0.62, 1.65],
    tickvals=[0, 1],
    ticktext=["<b>Rekomendasi AHP Awal</b><br>(dari indikator Jan 2024)", "<b>Kenyataan ROAS Aktual</b><br>(teramati Feb 2024)"],
    showgrid=False, zeroline=False, side="top",
)
fig_slope.update_yaxes(
    range=[3.35, 0.55],
    showticklabels=False, showgrid=False, zeroline=False,
)
base_fig(fig_slope, height=265)
fig_slope.update_layout(margin=dict(t=55, b=15, l=10, r=10))
st.plotly_chart(fig_slope, width="stretch", config=PLOT_CONFIG)

st.markdown(
    f'<div class="callout-warn">'
    f"<strong>Akar masalahnya:</strong> karena CVR hampir identik di ketiga platform, memberi CVR bobot 53,9% "
    f"tidak banyak membedakan mereka. Akhirnya CTR yang lebih tinggi mendorong Google Ads ke peringkat 2, "
    f"mengalahkan Meta Ads yang sebenarnya jauh lebih efisien secara biaya. "
    f"Sepanjang periode Train maupun Test, korelasi Spearman AHP awal tertahan di <strong>{init_train_corr:.2f}</strong>."
    f"</div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# BABAK 3 — TITIK BALIK: ALGORITMA GENETIKA MEMBALIK PRIORITAS
# ==============================================================================
st.markdown('<div class="chapter-tag">03 &middot; Titik Balik</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chapter-headline">'
    "Algoritma Genetika memangkas bobot CVR menjadi 10% dan menaikkan CPC ke 64% sambil menjaga konsistensi AHP"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="story-p">'
    "Alih-alih mempertahankan asumsi subjektif, Algoritma Genetika (GA) mencari tiga angka perbandingan "
    "berpasangan <code>[a, b, c]</code> pada skala Saaty menggunakan data <strong>Train (Jan-Jun)</strong> saja. "
    "Setiap kandidat diuji konsistensinya: matriks yang tidak logis (<code>CR &gt; batas</code>) langsung "
    "dikenai penalti sehingga evolusi hanya mempertahankan bobot AHP yang sah secara matematis."
    "</div>",
    unsafe_allow_html=True,
)

# Kontrol GA muncul tepat di sini — bersih, inline, tidak menodong sejak awal halaman
st.markdown('<div class="control-label">Atur parameter solver GA secara langsung</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1.2, 1.0, 1.0])
pop_size = c1.slider("Populasi", 10, 60, step=5, key="pop_size")
generations = c2.slider("Generasi", 10, 100, step=5, key="generations")
mutation_rate = c3.slider("Mutasi", 0.05, 0.50, step=0.05, key="mutation_rate")
cr_limit = c4.slider("Batas CR", 0.05, 0.15, step=0.01, key="cr_limit")
seed = int(c5.number_input("Seed", min_value=1, max_value=9999, step=1, key="seed"))

# Jalankan solver dengan parameter aktif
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
rs_weights, rs_cr = ahp(rs_genes)

ga_train_score = mean_correlation(best_weights, TRAIN_IDX, ds.local_priorities, ds.next_roas)
ga_valid_score = mean_correlation(best_weights, VALID_IDX, ds.local_priorities, ds.next_roas)
ga_test_score = mean_correlation(best_weights, TEST_IDX, ds.local_priorities, ds.next_roas)
equal_test_score = mean_correlation(EQUAL_WEIGHTS, TEST_IDX, ds.local_priorities, ds.next_roas)
rs_test_score = mean_correlation(rs_weights, TEST_IDX, ds.local_priorities, ds.next_roas)

# Visual 3: Dumbbell / Arrow Shift Chart (AHP Awal -> AHP-GA)
crit_order = ["CVR", "CTR", "CPC"]
crit_idx = [CRITERIA.index(c) for c in crit_order]

fig_shift = go.Figure()
for y_pos, (cname, ci) in enumerate(zip(crit_order, crit_idx)):
    w_old = initial_weights[ci] * 100
    w_new = best_weights[ci] * 100
    delta = w_new - w_old
    accent = COLOR_TEAL if delta > 5 else (COLOR_RED if delta < -5 else COLOR_MUTED)

    fig_shift.add_trace(go.Scatter(
        x=[w_old, w_new], y=[cname, cname],
        mode="lines",
        line=dict(color=accent, width=3.2),
        showlegend=False, hoverinfo="skip",
    ))
    fig_shift.add_trace(go.Scatter(
        x=[w_old], y=[cname],
        mode="markers+text",
        marker=dict(size=11, color=COLOR_LIGHT, line=dict(color="#64748B", width=1.5)),
        text=[f"{w_old:.1f}%"],
        textposition="bottom center",
        textfont=dict(size=11, color="#64748B"),
        name="AHP awal" if y_pos == 0 else None,
        showlegend=(y_pos == 0),
        hoverinfo="skip",
    ))
    fig_shift.add_trace(go.Scatter(
        x=[w_new], y=[cname],
        mode="markers+text",
        marker=dict(size=13, color=accent),
        text=[f"<b>{w_new:.1f}%</b> ({delta:+.1f} poin)"],
        textposition="top center",
        textfont=dict(size=12, color=accent),
        name="Hasil AHP-GA" if y_pos == 0 else None,
        showlegend=(y_pos == 0),
        hoverinfo="skip",
    ))

fig_shift.update_xaxes(range=[0, 82], ticksuffix="%", title="Bobot Kriteria (%)", gridcolor="rgba(148, 163, 184, 0.2)")
fig_shift.update_yaxes(showgrid=False)
base_fig(fig_shift, height=255, legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1))
st.plotly_chart(fig_shift, width="stretch", config=PLOT_CONFIG)
st.markdown(
    f'<div class="chart-caption">'
    f"Gen terbaik ditemukan: <strong>[{', '.join(format_saaty(g) for g in best_genes)}]</strong> "
    f"dengan <strong>CR = {best_cr:.4f}</strong> ({'konsisten, di bawah batas' if best_cr <= cr_limit else 'melewati batas'} {cr_limit:.2f}), "
    f"waktu komputasi {ga_res['elapsed']*1000:.0f} ms ({eval_budget:,} evaluasi)."
    f"</div>",
    unsafe_allow_html=True,
)

# Visual 4: Proses Optimasi (Konvergensi + Front Pareto berdampingan)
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

r_col1, r_col2 = st.columns([3.5, 1.5])
r_col1.caption("Setiap perubahan slider langsung menghitung ulang evolusi GA, bobot, konvergensi, Pareto, dan hasil di bawah.")
r_col2.button("Setelan notebook", on_click=_reset_ga_controls, width="stretch")

# ==============================================================================
# BABAK 4 — RESOLUSI & CATATAN JUJUR (PERIODE TEST)
# ==============================================================================
st.markdown('<div class="chapter-tag">04 &middot; Pembuktian pada Periode Baru</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chapter-headline">'
    "Pada tiga bulan uji (Okt-Des 2024), urutan rekomendasi cocok sepenuhnya — dengan satu catatan kritis"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="story-p">'
    "Bobot hasil GA kemudian dikunci dan diuji pada <strong>Oktober, November, dan Desember 2024</strong> — "
    "tiga bulan yang tidak pernah dilihat selama optimasi. Untuk memastikan hasilnya bukan kebetulan, "
    "kita membandingkannya dengan bobot setara, AHP awal, dan pencarian acak (<em>Random Search</em>) "
    f"yang diberi jatah evaluasi persis sama ({eval_budget:,} evaluasi)."
    "</div>",
    unsafe_allow_html=True,
)

col_res1, col_res2 = st.columns([1.05, 1.15])
with col_res1:
    m_names = ["AHP awal", "Bobot setara", "Random search", "AHP-GA"]
    m_vals = [init_test_corr, equal_test_score, rs_test_score, ga_test_score]
    m_cols = [COLOR_RED, COLOR_LIGHT, COLOR_MUTED, COLOR_TEAL]

    fig_cmp = go.Figure(go.Bar(
        y=m_names, x=m_vals, orientation="h",
        marker_color=m_cols,
        text=[f"<b>{v:.2f}</b>" if n == "AHP-GA" else f"{v:.2f}" for n, v in zip(m_names, m_vals)],
        textposition="outside",
        showlegend=False,
    ))
    fig_cmp.update_xaxes(range=[0, 1.22], showticklabels=False, showgrid=False, zeroline=False)
    fig_cmp.update_yaxes(showgrid=False)
    base_fig(fig_cmp, height=245, title=dict(text="Rata-rata Korelasi Spearman pada Test (Okt-Des)", font=dict(size=13)))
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
            textposition="outside",
            textfont=dict(size=10),
        ))
    fig_test.update_layout(barmode="group", legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
    fig_test.update_xaxes(showgrid=False)
    fig_test.update_yaxes(range=[0, 0.58], title="Skor AHP-GA", gridcolor="rgba(148, 163, 184, 0.2)")
    base_fig(fig_test, height=245, title=dict(text="Skor Rekomendasi & ROAS Aktual (Label Batang)", font=dict(size=13)))
    st.plotly_chart(fig_test, width="stretch", config=PLOT_CONFIG)

st.markdown(
    f'<div class="callout-box">'
    f"<strong>Catatan kritis yang perlu disampaikan jujur:</strong> pencarian bobot memang memperbaiki korelasi "
    f"secara nyata dari <strong>{init_test_corr:.2f}</strong> menjadi <strong>{ga_test_score:.2f}</strong>. "
    f"Namun <em>Random Search</em> juga mencapai <strong>{rs_test_score:.2f}</strong>. Mengapa? Karena dengan "
    f"3 kriteria skala Saaty, seluruh ruang pencarian hanya berisi <strong>4.913 kombinasi</strong> "
    f"(17<sup>3</sup>) dan banyak kombinasi bobot menghasilkan urutan 3 platform yang sama. Jadi pada skala 3 gen ini, "
    f"eksperimen membuktikan nilai tambah optimasi bobot dibanding tebakan awal, tetapi belum membuktikan "
    f"keunggulan mekanisme evolusi GA dibanding pencarian acak."
    f"</div>",
    unsafe_allow_html=True,
)

# ==============================================================================
# BABAK 5 — PENUTUP INTERAKTIF: UJI KETAHANAN BOBOT
# ==============================================================================
st.markdown('<div class="chapter-tag">05 &middot; Coba Sendiri</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="chapter-headline">'
    "Bobot tetap stabil pada gangguan +-10%, dan baru goyah jika peran CPC diturunkan drastis"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="story-p">'
    "Geser ketiga slider di bawah untuk menguji ketahanan rekomendasi secara langsung. "
    "Coba turunkan bobot <strong>CPC</strong> perlahan dan perhatikan kapan peringkat Google Ads dan Meta Ads "
    "mulai tertukar kembali di periode uji."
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
status_msg = (
    f"Dengan komposisi <strong>CTR {sim_w[0]*100:.0f}% &middot; CPC {sim_w[1]*100:.0f}% &middot; CVR {sim_w[2]*100:.0f}%</strong>, "
    f"korelasi Test = <strong>{sim_test:.2f}</strong> "
    f"(<strong>{perfect_months} dari 3 bulan</strong> cocok sepenuhnya dengan peringkat ROAS aktual)."
)
st.markdown(f'<div class="{status_cls}">{status_msg}</div>', unsafe_allow_html=True)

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
            line=dict(color=sens_colors[crit], width=2.4),
            marker=dict(size=6),
        ))
    fig_sens.add_vrect(
        x0=-10, x1=10,
        fillcolor="rgba(15, 118, 110, 0.10)", line_width=0,
        annotation_text="Zona +-10%", annotation_position="top left",
    )
    fig_sens.update_xaxes(title="Gangguan satu bobot (%)", showgrid=False)
    fig_sens.update_yaxes(range=[-0.1, 1.08], title="Korelasi Test", gridcolor="rgba(148, 163, 184, 0.2)")
    base_fig(fig_sens, height=275, title=dict(text="Uji Sensitivitas Sistematis (-50% s.d. +50%)", font=dict(size=13)))
    fig_sens.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1))
    st.plotly_chart(fig_sens, width="stretch", config=PLOT_CONFIG)

with col_s2:
    # Tabel ringkas hasil simulasi 3 bulan test
    sim_compact = []
    for m_str, grp in sim_rec.sort_values(["bulan_target", "peringkat_rekomendasi"]).groupby("bulan_target"):
        urutan = " > ".join(p.replace(" Ads", "") for p in grp["platform"])
        sesuai = "Cocok" if grp["cocok"].all() else "Tertukar"
        sim_compact.append({"Bulan": m_str, "Urutan Rekomendasi": urutan, "Status": sesuai})
    st.markdown("**Hasil Peringkat Simulasi (Okt-Des)**")
    st.dataframe(pd.DataFrame(sim_compact), width="stretch", hide_index=True)
    st.caption("Urutan ROAS aktual di ketiga bulan adalah TikTok > Meta > Google.")

# ==============================================================================
# LAMPIRAN TEKNIS (TERLIPAT — SIAP DIBUKA SAAT TANYA JAWAB DOSEN)
# ==============================================================================
st.markdown('<div class="chapter-tag">Lampiran Teknis (Opsional untuk Tanya Jawab)</div>', unsafe_allow_html=True)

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
    exp_df, sum_df, mean_curves = cached_benchmark(
        generations=generations,
        crossover_rate=0.80,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )
    st.markdown("**Ringkasan 4 konfigurasi x 5 seed (11, 22, 33, 44, 55)**")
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
