"""Dasbor Interaktif Streamlit: Optimasi Bobot AHP menggunakan Algoritma Genetika.

Proyek UAS Mata Kuliah Teknik Optimasi - S1 Sains Data, UNESA.
Jalankan dengan perintah:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    page_title="Optimasi Bobot AHP–GA | UAS Teknik Optimasi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Gaya CSS ringan agar tampilan kartu metrik & header bersih saat presentasi
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 0.8rem 1rem;
        border-radius: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


ds = get_dataset()

# ==============================================================================
# SIDEBAR: KONTROL PARAMETER SOLVER
# ==============================================================================
st.sidebar.title("⚙️ Kontrol Solver AHP–GA")
st.sidebar.caption("Ubah parameter secara langsung untuk melihat pengaruhnya ke konvergensi, CR, dan rekomendasi.")

# Inisialisasi default session_state sekali saja agar bebas warning Streamlit
_DEFAULTS = {
    "pop_size": 20,
    "generations": 60,
    "mutation_rate": 0.10,
    "crossover_rate": 0.80,
    "cr_limit": 0.10,
    "seed": 11,
    "init_a_label": "2",
    "init_b_label": "1/2",
    "init_c_label": "1/3",
}
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


def _reset_defaults() -> None:
    for _k, _v in _DEFAULTS.items():
        st.session_state[_k] = _v


st.sidebar.button("↺ Reset ke Konfigurasi Notebook", on_click=_reset_defaults, width="stretch")

pop_size = st.sidebar.slider("Ukuran Populasi", 10, 80, step=5, key="pop_size")
generations = st.sidebar.slider("Jumlah Generasi", 10, 120, step=5, key="generations")
mutation_rate = st.sidebar.slider("Probabilitas Mutasi", 0.05, 0.50, step=0.05, key="mutation_rate")
crossover_rate = st.sidebar.slider("Probabilitas Crossover", 0.50, 1.00, step=0.05, key="crossover_rate")
cr_limit = st.sidebar.slider("Batas Konsistensi (CR maks)", 0.05, 0.15, step=0.01, key="cr_limit")
seed = int(st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, step=1, key="seed"))

saaty_labels = [format_saaty(v) for v in SAATY_SCALE]
saaty_map = dict(zip(saaty_labels, SAATY_SCALE))

with st.sidebar.expander("🔧 Pengaturan Baseline AHP Awal"):
    st.caption("Nilai perbandingan berpasangan skala Saaty sebelum dioptimasi GA.")
    init_a_label = st.select_slider("CTR dibanding CPC (a)", options=saaty_labels, key="init_a_label")
    init_b_label = st.select_slider("CTR dibanding CVR (b)", options=saaty_labels, key="init_b_label")
    init_c_label = st.select_slider("CPC dibanding CVR (c)", options=saaty_labels, key="init_c_label")
    initial_genes = (saaty_map[init_a_label], saaty_map[init_b_label], saaty_map[init_c_label])

initial_weights, initial_cr = ahp(initial_genes)

# Jalankan solver (otomatis ter-cache untuk tiap kombinasi parameter)
ga_res, rs_genes, eval_budget = cached_ga_run(
    pop_size=pop_size,
    generations=generations,
    mutation_rate=mutation_rate,
    crossover_rate=crossover_rate,
    seed=seed,
    cr_limit=cr_limit,
    initial_genes=initial_genes,
)

best_genes = ga_res["best_genes"]
best_weights = ga_res["best_weights"]
best_cr = ga_res["best_cr"]
rs_weights, rs_cr = ahp(rs_genes)

# Hitung evaluasi 4 model pada train, validasi, test
models = {
    "Bobot setara": EQUAL_WEIGHTS,
    "AHP awal": initial_weights,
    "Random search": rs_weights,
    "AHP–GA": best_weights,
}
eval_rows = []
for name, w in models.items():
    eval_rows.append({
        "Model": name,
        "Train (Jan–Jun)": mean_correlation(w, TRAIN_IDX, ds.local_priorities, ds.next_roas),
        "Validasi (Jul–Agu)": mean_correlation(w, VALID_IDX, ds.local_priorities, ds.next_roas),
        "Test (Sep–Nov → Okt–Des)": mean_correlation(w, TEST_IDX, ds.local_priorities, ds.next_roas),
    })
eval_df = pd.DataFrame(eval_rows)

ga_test_score = eval_df.loc[eval_df["Model"] == "AHP–GA", "Test (Sep–Nov → Okt–Des)"].iloc[0]
init_test_score = eval_df.loc[eval_df["Model"] == "AHP awal", "Test (Sep–Nov → Okt–Des)"].iloc[0]
dominant_idx = int(np.argmax(best_weights))

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("📊 Dasbor Optimasi Bobot AHP–GA")
st.markdown(
    "**Pemilihan Platform Iklan Digital (`Google Ads`, `Meta Ads`, `TikTok Ads`) Berbasis Kinerja Kampanye** · "
    "UAS Teknik Optimasi — S1 Sains Data UNESA"
)

st.info(
    "Catatan: Dataset `global_ads_performance_dataset.csv` (1.800 baris, 2024) bersifat **sintetis**. "
    "Hasil berlaku untuk eksperimen komputasional ini dan bukan klaim keunggulan platform di dunia nyata."
)

# Baris KPI Utama
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Korelasi Test (AHP–GA)",
    f"{ga_test_score:.4f}",
    delta=f"{ga_test_score - init_test_score:+.4f} vs AHP awal",
)
k2.metric(
    "Consistency Ratio (CR)",
    f"{best_cr:.4f}",
    delta="Konsisten (≤ batas)" if best_cr <= cr_limit else "Tidak konsisten",
    delta_color="normal" if best_cr <= cr_limit else "inverse",
)
k3.metric(
    "Kriteria Dominan",
    f"{CRITERIA[dominant_idx]} ({best_weights[dominant_idx] * 100:.1f}%)",
    delta=f"Gen: [{', '.join(format_saaty(g) for g in best_genes)}]",
)
k4.metric(
    "Waktu Eksekusi GA",
    f"{ga_res['elapsed'] * 1000:.1f} ms",
    delta=f"{eval_budget:,} evaluasi fitness",
)

# ==============================================================================
# TABS UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏆 Ringkasan & Rekomendasi",
    "📈 Konvergensi & Front Pareto",
    "🎚️ Sensitivitas Interaktif",
    "🔍 Eksplorasi Data & Trace",
    "📐 Formulasi Matematis",
])

# ------------------------------------------------------------------------------
# TAB 1: RINGKASAN & REKOMENDASI
# ------------------------------------------------------------------------------
with tab1:
    c_left, c_right = st.columns([1.15, 1])

    with c_left:
        st.subheader("Perbandingan Bobot Kriteria")
        weight_df = pd.DataFrame({
            "Kriteria": CRITERIA,
            "Bobot Setara": EQUAL_WEIGHTS,
            "AHP Awal": initial_weights,
            "AHP–GA": best_weights,
        })
        weight_melt = weight_df.melt(id_vars="Kriteria", var_name="Metode", value_name="Bobot")
        fig_w = px.bar(
            weight_melt,
            x="Kriteria",
            y="Bobot",
            color="Metode",
            barmode="group",
            text_auto=".3f",
            color_discrete_sequence=["#94A3B8", "#F59E0B", "#2563EB"],
        )
        fig_w.update_layout(yaxis_range=[0, 1], height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_w, width="stretch")

    with c_right:
        st.subheader("Matriks Perbandingan AHP–GA")
        details = ahp_details(best_genes)
        mat_df = pd.DataFrame(details["matrix"], index=CRITERIA, columns=CRITERIA)
        st.dataframe(mat_df.style.format("{:.4f}"), width="stretch")
        st.caption(
            f"λ_max ≈ **{details['eigenvalue']:.4f}** | "
            f"CI = **{details['ci']:.4f}** | "
            f"RI (3×3) = **0.58** | "
            f"CR = **{details['cr']:.4f}** "
            f"({'✅ Layak' if details['cr'] <= cr_limit else '❌ Melanggar batas'})"
        )
        st.markdown("**Evaluasi 4 Model (Rata-rata Korelasi Spearman)**")
        st.dataframe(
            eval_df.style.format({
                "Train (Jan–Jun)": "{:.4f}",
                "Validasi (Jul–Agu)": "{:.4f}",
                "Test (Sep–Nov → Okt–Des)": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("Rekomendasi Peringkat Platform pada Periode Test (Okt–Des 2024)")
    rec_df = build_recommendations(best_weights, TEST_IDX, ds.months, ds.local_priorities, ds.next_roas)
    rec_sorted = rec_df.sort_values(["bulan_target", "peringkat_rekomendasi"])

    col_r1, col_r2 = st.columns([1.2, 1])
    with col_r1:
        fig_rec = px.bar(
            rec_sorted,
            x="bulan_target",
            y="skor",
            color="platform",
            barmode="group",
            text_auto=".3f",
            hover_data=["peringkat_rekomendasi", "ROAS_aktual", "peringkat_ROAS"],
            labels={"bulan_target": "Bulan Target", "skor": "Skor AHP–GA", "platform": "Platform"},
            color_discrete_map={
                "TikTok Ads": "#0EA5E9",
                "Meta Ads": "#6366F1",
                "Google Ads": "#F97316",
            },
        )
        fig_rec.update_layout(height=340, margin=dict(t=20, b=20))
        st.plotly_chart(fig_rec, width="stretch")

    with col_r2:
        display_rec = rec_sorted[[
            "bulan_target", "platform", "skor", "peringkat_rekomendasi", "ROAS_aktual", "peringkat_ROAS", "cocok"
        ]].rename(columns={
            "bulan_target": "Target",
            "platform": "Platform",
            "skor": "Skor",
            "peringkat_rekomendasi": "Rank Pred",
            "ROAS_aktual": "ROAS Aktual",
            "peringkat_ROAS": "Rank ROAS",
            "cocok": "Cocok",
        })
        st.dataframe(
            display_rec.style.format({"Skor": "{:.4f}", "ROAS Aktual": "{:.4f}"}),
            width="stretch",
            hide_index=True,
            height=340,
        )

# ------------------------------------------------------------------------------
# TAB 2: KONVERGENSI & FRONT PARETO
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Lintasan Konvergensi Run Aktif")
    gen_axis = list(range(len(ga_res["history"])))

    fig_conv = go.Figure()
    fig_conv.add_trace(go.Scatter(
        x=gen_axis,
        y=ga_res["history"],
        mode="lines+markers",
        name="Fitness Terbaik (Train)",
        line=dict(color="#2563EB", width=3),
        marker=dict(size=5),
    ))
    fig_conv.add_trace(go.Scatter(
        x=gen_axis,
        y=ga_res["feasible_mean_history"],
        mode="lines",
        name="Rata-rata Kandidat Layak",
        line=dict(color="#10B981", width=2, dash="dash"),
    ))
    fig_conv.update_layout(
        xaxis_title="Generasi",
        yaxis_title="Korelasi Spearman (Train)",
        height=350,
        margin=dict(t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_conv, width="stretch")

    st.divider()
    col_p1, col_p2 = st.columns([1.25, 1])

    with col_p1:
        st.subheader("Trade-off Multi-Objektif (Front Pareto: Korelasi vs CR)")
        st.caption(
            "Menampilkan seluruh kandidat unik yang dieksplorasi GA. Solusi **Pareto optimal** "
            "adalah kandidat layak yang tidak dapat dinaikkan korelasinya tanpa memperburuk CR (atau sebaliknya)."
        )
        pareto_df = compute_pareto_front(ga_res["archive"], only_feasible=True)
        infeasible_df = ga_res["archive"][~ga_res["archive"]["layak"]]

        fig_pareto = go.Figure()
        if not infeasible_df.empty:
            fig_pareto.add_trace(go.Scatter(
                x=infeasible_df["CR"],
                y=infeasible_df["korelasi_train"],
                mode="markers",
                name="Tidak Layak (CR > batas)",
                marker=dict(color="#CBD5E1", size=7, symbol="x"),
                text=infeasible_df["gen"],
                hovertemplate="Gen: %{text}<br>CR: %{x:.4f}<br>Korelasi: %{y:.4f}<extra></extra>",
            ))

        dominated = pareto_df[~pareto_df["pareto_optimal"]]
        front = pareto_df[pareto_df["pareto_optimal"]].sort_values("CR")

        if not dominated.empty:
            fig_pareto.add_trace(go.Scatter(
                x=dominated["CR"],
                y=dominated["korelasi_train"],
                mode="markers",
                name="Layak (Terdoniminasi)",
                marker=dict(color="#93C5FD", size=8, opacity=0.75),
                text=dominated["gen"],
                hovertemplate="Gen: %{text}<br>CR: %{x:.4f}<br>Korelasi: %{y:.4f}<extra></extra>",
            ))

        if not front.empty:
            fig_pareto.add_trace(go.Scatter(
                x=front["CR"],
                y=front["korelasi_train"],
                mode="lines+markers",
                name="Front Pareto (Non-dominated)",
                line=dict(color="#DC2626", width=2.5),
                marker=dict(color="#DC2626", size=11, symbol="diamond"),
                text=front["gen"],
                hovertemplate="<b>Pareto</b><br>Gen: %{text}<br>CR: %{x:.4f}<br>Korelasi: %{y:.4f}<extra></extra>",
            ))

        fig_pareto.add_vline(x=cr_limit, line_dash="dot", line_color="#EF4444", annotation_text=f"Batas CR = {cr_limit:.2f}")
        fig_pareto.update_layout(
            xaxis_title="Consistency Ratio (CR) — makin kecil makin konsisten",
            yaxis_title="Korelasi Spearman (Train) — makin besar makin baik",
            height=380,
            margin=dict(t=25, b=20),
        )
        st.plotly_chart(fig_pareto, width="stretch")

    with col_p2:
        st.subheader("Solusi di Front Pareto")
        if not front.empty:
            st.dataframe(
                front[["gen", "korelasi_train", "CR", "w_CTR", "w_CPC", "w_CVR"]].style.format({
                    "korelasi_train": "{:.4f}",
                    "CR": "{:.4f}",
                    "w_CTR": "{:.4f}",
                    "w_CPC": "{:.4f}",
                    "w_CVR": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning("Tidak ada kandidat layak yang ditemukan pada run ini.")

    st.divider()
    st.subheader("Benchmark 4 Konfigurasi Parameter × 5 Seed (Seperti Bagian 9–10 Notebook)")
    exp_df, sum_df, mean_curves = cached_benchmark(
        generations=generations,
        crossover_rate=crossover_rate,
        cr_limit=cr_limit,
        initial_genes=initial_genes,
    )
    b1, b2 = st.columns([1.1, 1])
    with b1:
        fig_grid = go.Figure()
        for (p_sz, m_rt), curve in mean_curves.items():
            fig_grid.add_trace(go.Scatter(
                x=list(range(len(curve))),
                y=curve,
                mode="lines",
                name=f"Pop {p_sz}, mutasi {m_rt}",
                line=dict(width=2.5),
            ))
        fig_grid.update_layout(
            xaxis_title="Generasi",
            yaxis_title="Rata-rata Fitness Terbaik (5 seed)",
            height=320,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig_grid, width="stretch")
    with b2:
        st.dataframe(
            sum_df.style.format({
                "mutasi": "{:.2f}",
                "train_mean": "{:.4f}",
                "train_std": "{:.4f}",
                "validasi_mean": "{:.4f}",
                "validasi_std": "{:.4f}",
                "test_mean": "{:.4f}",
                "detik_mean": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Pembanding **Random Search** dengan budget sama ({eval_budget:,} evaluasi, seed {seed}) "
            f"mencapai korelasi test **{eval_df.loc[eval_df['Model']=='Random search', 'Test (Sep–Nov → Okt–Des)'].iloc[0]:.4f}** "
            f"dengan CR **{rs_cr:.4f}**."
        )

# ------------------------------------------------------------------------------
# TAB 3: ANALISIS SENSITIVITAS INTERAKTIF
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Simulasi Penyesuaian Bobot Secara Langsung (What-If Analysis)")
    st.caption(
        "Geser bobot relatif tiap kriteria di bawah ini (otomatis dinormalisasi agar total = 100%) "
        "untuk melihat seberapa besar perubahan bobot sebelum peringkat rekomendasi berubah."
    )

    s1, s2, s3 = st.columns(3)
    raw_ctr = s1.slider("Bobot Relatif CTR", 0.01, 1.00, float(round(best_weights[0], 3)), 0.01)
    raw_cpc = s2.slider("Bobot Relatif CPC", 0.01, 1.00, float(round(best_weights[1], 3)), 0.01)
    raw_cvr = s3.slider("Bobot Relatif CVR", 0.01, 1.00, float(round(best_weights[2], 3)), 0.01)

    sim_weights = np.array([raw_ctr, raw_cpc, raw_cvr], dtype=float)
    sim_weights = sim_weights / sim_weights.sum()

    sim_train = mean_correlation(sim_weights, TRAIN_IDX, ds.local_priorities, ds.next_roas)
    sim_valid = mean_correlation(sim_weights, VALID_IDX, ds.local_priorities, ds.next_roas)
    sim_test = mean_correlation(sim_weights, TEST_IDX, ds.local_priorities, ds.next_roas)

    ga_train_score = eval_df.loc[eval_df["Model"] == "AHP–GA", "Train (Jan–Jun)"].iloc[0]
    ga_valid_score = eval_df.loc[eval_df["Model"] == "AHP–GA", "Validasi (Jul–Agu)"].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bobot Ternormalisasi", f"{sim_weights[0]:.2f} / {sim_weights[1]:.2f} / {sim_weights[2]:.2f}")
    m2.metric("Korelasi Train", f"{sim_train:.4f}", delta=f"{sim_train - ga_train_score:+.4f}")
    m3.metric("Korelasi Validasi", f"{sim_valid:.4f}", delta=f"{sim_valid - ga_valid_score:+.4f}")
    m4.metric("Korelasi Test", f"{sim_test:.4f}", delta=f"{sim_test - ga_test_score:+.4f}")

    sim_rec = build_recommendations(sim_weights, TEST_IDX, ds.months, ds.local_priorities, ds.next_roas)
    st.dataframe(
        sim_rec.sort_values(["bulan_target", "peringkat_rekomendasi"]).style.format({
            "skor": "{:.4f}",
            "ROAS_aktual": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("Uji Gangguan Sistematis (One-at-a-Time: −50% s.d. +50%)")
    st.caption("Termasuk titik uji standar notebook (−10% dan +10%) untuk melihat batas ketahanan bobot AHP–GA.")
    sweep_df = run_sensitivity_sweep(best_weights, ds.local_priorities, ds.next_roas)

    fig_sens = px.line(
        sweep_df,
        x="perubahan_persen",
        y="korelasi_test",
        color="kriteria_diubah",
        markers=True,
        labels={
            "perubahan_persen": "Perubahan Bobot Kriteria (%)",
            "korelasi_test": "Rata-rata Korelasi Spearman (Test)",
            "kriteria_diubah": "Kriteria Diubah",
        },
    )
    fig_sens.add_vrect(x0=-10, x1=10, fillcolor="rgba(16, 185, 129, 0.12)", line_width=0, annotation_text="Zona ±10% (Notebook)")
    fig_sens.update_layout(yaxis_range=[-0.1, 1.08], height=350, margin=dict(t=25, b=20))
    st.plotly_chart(fig_sens, width="stretch")

    notebook_sens = sweep_df[sweep_df["perubahan_persen"].isin([-10, 10])][
        ["kriteria_diubah", "perubahan_persen", "korelasi_test", "w_CTR", "w_CPC", "w_CVR"]
    ]
    st.dataframe(
        notebook_sens.style.format({
            "korelasi_test": "{:.4f}",
            "w_CTR": "{:.4f}",
            "w_CPC": "{:.4f}",
            "w_CVR": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )

# ------------------------------------------------------------------------------
# TAB 4: EKSPLORASI DATA & TRACE HITUNGAN
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Tren Indikator Bulanan per Platform (2024)")
    monthly_reset = ds.monthly.reset_index()
    monthly_reset["month_str"] = monthly_reset["month"].astype(str)

    metric_choice = st.selectbox("Pilih Indikator untuk Ditampilkan:", ["ROAS", "CPC", "CTR", "CVR"])
    fig_trend = px.line(
        monthly_reset,
        x="month_str",
        y=metric_choice,
        color="platform",
        markers=True,
        labels={"month_str": "Bulan", metric_choice: metric_choice, "platform": "Platform"},
        color_discrete_map={
            "TikTok Ads": "#0EA5E9",
            "Meta Ads": "#6366F1",
            "Google Ads": "#F97316",
        },
    )
    fig_trend.update_layout(height=340, margin=dict(t=20, b=20))
    st.plotly_chart(fig_trend, width="stretch")

    st.divider()
    st.subheader("Trace Langkah Perhitungan per Bulan (Untuk Demonstrasi & Tanya Jawab)")
    pair_options = [
        f"Indeks {row['indeks']}: {row['bulan_indikator']} → Target {row['bulan_target']} ({row['bagian'].upper()})"
        for _, row in ds.split_table.iterrows()
    ]
    selected_pair = st.selectbox("Pilih Pasangan Bulan:", pair_options, index=8)
    idx = pair_options.index(selected_pair)

    cur_m = ds.months[idx]
    nxt_m = ds.months[idx + 1]
    raw_m = ds.monthly.loc[cur_m].reindex(PLATFORMS)[CRITERIA]
    lp_df = pd.DataFrame(ds.local_priorities[idx], index=PLATFORMS, columns=["CTR (norm)", "1/CPC (norm)", "CVR (norm)"])
    scores_ga = ds.local_priorities[idx] @ best_weights
    scores_init = ds.local_priorities[idx] @ initial_weights
    roas_next = ds.next_roas[idx]

    trace_res = pd.DataFrame({
        "Skor AHP Awal": scores_init,
        "Rank Awal": ranks(scores_init).astype(int),
        "Skor AHP–GA": scores_ga,
        "Rank AHP–GA": ranks(scores_ga).astype(int),
        f"ROAS {nxt_m}": roas_next,
        "Rank ROAS": ranks(roas_next).astype(int),
    }, index=PLATFORMS)

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(f"**1. Indikator Mentah ({cur_m})**")
        st.dataframe(raw_m.style.format("{:.4f}"), width="stretch")
    with t2:
        st.markdown(f"**2. Prioritas Lokal $v_{{pj}}$ ({cur_m})**")
        st.dataframe(lp_df.style.format("{:.4f}"), width="stretch")
    with t3:
        st.markdown(f"**3. Skor vs Target ROAS ({nxt_m})**")
        st.dataframe(trace_res.style.format({
            "Skor AHP Awal": "{:.4f}",
            "Skor AHP–GA": "{:.4f}",
            f"ROAS {nxt_m}": "{:.4f}",
        }), width="stretch")

    st.caption(
        f"Korelasi Spearman pada pasangan ini: AHP Awal = **{spearman(scores_init, roas_next):.4f}**, "
        f"AHP–GA = **{spearman(scores_ga, roas_next):.4f}**."
    )

# ------------------------------------------------------------------------------
# TAB 5: FORMULASI MATEMATIS & KETERBATASAN
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("Formulasi Model Optimasi AHP–GA")
    st.markdown("**1. Variabel Keputusan (Kromosom 3 Gen Skala Saaty)**")
    st.latex(
        r"x = (a, b, c) \in \left\{\tfrac{1}{9}, \tfrac{1}{8}, \dots, 1, \dots, 8, 9\right\}^3, \quad "
        r"A(x) = \begin{bmatrix} 1 & a & b \\ 1/a & 1 & c \\ 1/b & 1/c & 1 \end{bmatrix}"
    )

    st.markdown("**2. Bobot Kriteria & Konsistensi AHP**")
    st.latex(
        r"w_i = \frac{1}{3}\sum_{j=1}^{3}\frac{A_{ij}}{\sum_{k=1}^{3} A_{kj}}, \qquad "
        r"\lambda_{\max} \approx \frac{1}{3}\sum_{i=1}^{3}\frac{(Aw)_i}{w_i}, \qquad "
        r"\text{CI} = \frac{\lambda_{\max}-3}{2}, \qquad \text{CR} = \frac{\text{CI}}{0.58}"
    )

    st.markdown("**3. Skor Platform & Fungsi Objektif (Maksimasi Korelasi Spearman Train)**")
    st.latex(
        r"S_{p,t} = \sum_{j=1}^{3} w_j v_{pj,t}, \qquad "
        r"\max_{x} \; F(x) = \frac{1}{|T_{\text{train}}|} \sum_{t \in T_{\text{train}}} \rho\left(S_t, \text{ROAS}_{t+1}\right)"
    )

    st.markdown("**4. Kendala & Mekanisme Penalti**")
    st.latex(
        r"\text{subject to } \quad \text{CR}(x) \le 0.10 \qquad \Longrightarrow \qquad "
        r"\text{fitness}(x) = \begin{cases} F(x), & \text{jika } \text{CR}(x) \le 0.10 \\ -2 - \text{CR}(x), & \text{jika } \text{CR}(x) > 0.10 \end{cases}"
    )

    st.divider()
    st.subheader("Keterbatasan Metodologis & Adaptasi dari Pradini dkk. (2024)")
    st.markdown(
        """
        - **Adaptasi utama**: Mengubah penilaian subjektif 5 kriteria / 7 platform statis pada Pradini dkk. (2024)
          menjadi 3 kriteria kuantitatif (`CTR`, `CPC`, `CVR`) pada 3 platform dengan evaluasi kronologis
          (`Train` 6 pasang, `Validasi` 2 pasang, `Test` 3 pasang), penalti konsistensi `CR ≤ 0.10`, dan mutasi penggantian nilai.
        - **Interpretasi jujur**: Pada ruang pencarian kecil ($17^3 = 4.913$ kandidat) dan 3 alternatif,
          *Random Search* juga mencapai korelasi `1.00`. Artinya, optimasi bobot terbukti jauh mengungguli
          baseline AHP awal (`0.50`), tetapi belum membuktikan mekanisme evolusi GA lebih unggul daripada
          pencarian acak pada dimensi 3 gen.
        - **Keterbatasan data**: Dataset bersifat **sintetis** dan agregasi bulanan menggabungkan negara,
          industri, serta tipe kampanye sehingga hasil tidak boleh ditafsirkan sebagai hubungan kausal di dunia nyata.
        """
    )
