"""Modul inti solver Optimasi Bobot AHP menggunakan Algoritma Genetika (GA).

Implementasi AHP, korelasi Spearman, GA, Random Search, dan analisis sensitivitas
ditulis manual (from scratch) mengikuti notebook `Optimasi_Bobot_AHP_GA.ipynb`.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PLATFORMS: List[str] = ["Google Ads", "Meta Ads", "TikTok Ads"]
CRITERIA: List[str] = ["CTR", "CPC", "CVR"]
SAATY_SCALE: List[float] = [
    1 / 9, 1 / 8, 1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2,
    1, 2, 3, 4, 5, 6, 7, 8, 9,
]
DEFAULT_INITIAL_GENES: List[float] = [2, 1 / 2, 1 / 3]
EQUAL_WEIGHTS: np.ndarray = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
RI_3X3: float = 0.58

TRAIN_IDX: List[int] = list(range(6))
VALID_IDX: List[int] = [6, 7]
TEST_IDX: List[int] = [8, 9, 10]


@dataclass
class PreparedDataset:
    raw_df: pd.DataFrame
    monthly: pd.DataFrame
    months: List[pd.Period]
    local_priorities: np.ndarray  # shape: (11, 3, 3)
    next_roas: np.ndarray         # shape: (11, 3)
    split_table: pd.DataFrame


def format_saaty(value: float) -> str:
    """Format nilai skala Saaty menjadi string pecahan/bilangan bulat yang rapi."""
    if value >= 1:
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:.3f}"
    inv = round(1 / value)
    if abs(value - 1 / inv) < 1e-6:
        return f"1/{inv}"
    return f"{value:.4f}"


def load_and_prepare_data(
    csv_path: str | Path = "data/global_ads_performance_dataset.csv",
) -> PreparedDataset:
    """Baca dataset kampanye, agregasi bulanan, dan bangun prioritas lokal kronologis."""
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df["month"] = df["date"].dt.to_period("M")

    columns = ["impressions", "clicks", "ad_spend", "conversions", "revenue"]
    monthly = df.groupby(["month", "platform"])[columns].sum()
    monthly["CTR"] = monthly["clicks"] / monthly["impressions"]
    monthly["CPC"] = monthly["ad_spend"] / monthly["clicks"]
    monthly["CVR"] = monthly["conversions"] / monthly["clicks"]
    monthly["ROAS"] = monthly["revenue"] / monthly["ad_spend"]

    months = sorted(df["month"].unique())
    local_priorities_list = []
    next_roas_list = []

    for current_month, next_month in zip(months[:-1], months[1:]):
        values = monthly.loc[current_month].reindex(PLATFORMS)[CRITERIA].to_numpy().copy()
        values[:, 1] = 1.0 / values[:, 1]  # CPC adalah cost -> dibalik
        local_priorities_list.append(values / values.sum(axis=0))
        next_roas_list.append(monthly.loc[next_month].reindex(PLATFORMS)["ROAS"].to_numpy())

    local_priorities = np.array(local_priorities_list, dtype=float)
    next_roas = np.array(next_roas_list, dtype=float)

    split_labels = ["train"] * len(TRAIN_IDX) + ["validasi"] * len(VALID_IDX) + ["test"] * len(TEST_IDX)
    if len(split_labels) != len(months) - 1:
        split_labels = ["train"] * (len(months) - 1)

    split_table = pd.DataFrame({
        "indeks": list(range(len(months) - 1)),
        "bulan_indikator": [str(m) for m in months[:-1]],
        "bulan_target": [str(m) for m in months[1:]],
        "bagian": split_labels,
    })

    return PreparedDataset(
        raw_df=df,
        monthly=monthly,
        months=months,
        local_priorities=local_priorities,
        next_roas=next_roas,
        split_table=split_table,
    )


def ahp_details(genes: Sequence[float]) -> Dict[str, object]:
    """Hitung matriks perbandingan, normalisasi, bobot kriteria, lambda, CI, dan CR."""
    a, b, c = genes
    matrix = np.array(
        [[1.0, a, b], [1.0 / a, 1.0, c], [1.0 / b, 1.0 / c, 1.0]],
        dtype=float,
    )
    normalized = matrix / matrix.sum(axis=0)
    weights = normalized.mean(axis=1)
    eigenvalue = float(((matrix @ weights) / weights).mean())
    ci = (eigenvalue - 3.0) / 2.0
    cr = ci / RI_3X3
    return {
        "matrix": matrix,
        "normalized": normalized,
        "weights": weights,
        "eigenvalue": eigenvalue,
        "ci": ci,
        "cr": cr,
    }


def ahp(genes: Sequence[float]) -> Tuple[np.ndarray, float]:
    """Kembalikan vektor bobot kriteria dan Consistency Ratio (CR) untuk matriks 3x3."""
    a, b, c = genes
    matrix = np.array(
        [[1.0, a, b], [1.0 / a, 1.0, c], [1.0 / b, 1.0 / c, 1.0]],
        dtype=float,
    )
    normalized = matrix / matrix.sum(axis=0)
    weights = normalized.mean(axis=1)
    eigenvalue = ((matrix @ weights) / weights).mean()
    cr = (eigenvalue - 3.0) / (2.0 * RI_3X3)
    return weights, float(cr)


def ranks(values: Sequence[float]) -> np.ndarray:
    """Hitung peringkat menurun (1 = terbaik); nilai seri mendapat peringkat rata-rata."""
    ordered = sorted(values, reverse=True)
    result = []
    for value in values:
        positions = [i + 1 for i, item in enumerate(ordered) if item == value]
        result.append(sum(positions) / len(positions))
    return np.array(result, dtype=float)


def spearman(first: Sequence[float], second: Sequence[float]) -> float:
    """Korelasi peringkat Spearman manual."""
    x = ranks(first)
    y = ranks(second)
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denominator) if denominator > 0 else 0.0


def mean_correlation(
    weights: np.ndarray,
    indices: Sequence[int],
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
) -> float:
    """Rata-rata korelasi Spearman antara skor rekomendasi bulan t dan ROAS bulan t+1."""
    correlations = []
    for i in indices:
        scores = local_priorities[i] @ weights
        correlations.append(spearman(scores, next_roas[i]))
    return float(np.mean(correlations))


def evaluate_fitness(
    genes: Sequence[float],
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
    train_idx: Sequence[int] = TRAIN_IDX,
    cr_limit: float = 0.10,
) -> float:
    """Fungsi fitness GA pada periode train dengan penalti jika CR > batas."""
    weights, cr = ahp(genes)
    if cr > cr_limit:
        return -2.0 - cr
    return mean_correlation(weights, train_idx, local_priorities, next_roas)


def tournament(population: List[List[float]], scores: List[float], rng: random.Random) -> List[float]:
    candidates = rng.sample(range(len(population)), 3)
    winner = max(candidates, key=lambda i: scores[i])
    return population[winner].copy()


def crossover(
    parent1: List[float],
    parent2: List[float],
    rng: random.Random,
    probability: float = 0.8,
) -> Tuple[List[float], List[float]]:
    if rng.random() < probability:
        cut = rng.randint(1, 2)
        return parent1[:cut] + parent2[cut:], parent2[:cut] + parent1[cut:]
    return parent1.copy(), parent2.copy()


def mutate(child: List[float], rng: random.Random, probability: float) -> List[float]:
    return [
        rng.choice(SAATY_SCALE) if rng.random() < probability else gene
        for gene in child
    ]


def run_genetic_algorithm(
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
    population_size: int = 20,
    generations: int = 60,
    mutation_rate: float = 0.10,
    crossover_rate: float = 0.80,
    seed: int = 11,
    cr_limit: float = 0.10,
    initial_genes: Sequence[float] = DEFAULT_INITIAL_GENES,
    train_idx: Sequence[int] = TRAIN_IDX,
) -> Dict[str, object]:
    """Jalankan GA AHP dari awal dan kembalikan solusi terbaik, riwayat, serta arsip kandidat."""
    start = time.perf_counter()
    rng = random.Random(seed)

    population: List[List[float]] = [list(initial_genes), [1, 1, 1]]
    population += [rng.choices(SAATY_SCALE, k=3) for _ in range(max(0, population_size - 2))]
    population = population[:population_size]

    best_history: List[float] = []
    feasible_mean_history: List[float] = []
    best_cr_history: List[float] = []
    seen_candidates: Dict[Tuple[float, float, float], Tuple[float, float, np.ndarray]] = {}

    best: List[float] = population[0].copy()

    for generation in range(generations + 1):
        scores: List[float] = []
        feasible_scores: List[float] = []
        crs: List[float] = []

        for individual in population:
            weights, cr = ahp(individual)
            if cr > cr_limit:
                score = -2.0 - cr
            else:
                score = mean_correlation(weights, train_idx, local_priorities, next_roas)
                feasible_scores.append(score)

            scores.append(score)
            crs.append(cr)

            key = (float(individual[0]), float(individual[1]), float(individual[2]))
            if key not in seen_candidates:
                raw_corr = mean_correlation(weights, train_idx, local_priorities, next_roas)
                seen_candidates[key] = (raw_corr, cr, weights)

        best_index = max(range(population_size), key=lambda i: scores[i])
        best = population[best_index].copy()
        best_history.append(scores[best_index])
        best_cr_history.append(crs[best_index])
        feasible_mean_history.append(
            float(np.mean(feasible_scores)) if feasible_scores else float(scores[best_index])
        )

        if generation == generations:
            break

        next_population: List[List[float]] = [best]
        while len(next_population) < population_size:
            parent1 = tournament(population, scores, rng)
            parent2 = tournament(population, scores, rng)
            child1, child2 = crossover(parent1, parent2, rng, probability=crossover_rate)
            next_population.extend([
                mutate(child1, rng, mutation_rate),
                mutate(child2, rng, mutation_rate),
            ])
        population = next_population[:population_size]

    elapsed = time.perf_counter() - start
    best_weights, best_cr = ahp(best)

    # Susun arsip kandidat unik yang dieksplorasi untuk analisis Pareto (maksimalkan korelasi, minimalkan CR)
    archive_rows = []
    for (a, b, c), (corr, cr, w) in seen_candidates.items():
        archive_rows.append({
            "gen": f"[{format_saaty(a)}, {format_saaty(b)}, {format_saaty(c)}]",
            "korelasi_train": corr,
            "CR": cr,
            "layak": cr <= cr_limit,
            "w_CTR": w[0],
            "w_CPC": w[1],
            "w_CVR": w[2],
        })
    archive_df = pd.DataFrame(archive_rows)

    return {
        "best_genes": best,
        "best_weights": best_weights,
        "best_cr": best_cr,
        "best_fitness": best_history[-1],
        "history": best_history,
        "feasible_mean_history": feasible_mean_history,
        "best_cr_history": best_cr_history,
        "elapsed": elapsed,
        "archive": archive_df,
    }


def compute_pareto_front(archive_df: pd.DataFrame, only_feasible: bool = True) -> pd.DataFrame:
    """Identifikasi front Pareto untuk 2 objektif: maksimalkan korelasi_train & minimalkan CR."""
    df = archive_df[archive_df["layak"]].copy() if only_feasible else archive_df.copy()
    if df.empty:
        return df

    # Urutkan dari korelasi tertinggi ke terendah, lalu CR terendah ke tertinggi
    df = df.sort_values(["korelasi_train", "CR"], ascending=[False, True]).reset_index(drop=True)
    pareto_mask = []
    min_cr_so_far = float("inf")
    for _, row in df.iterrows():
        if row["CR"] < min_cr_so_far - 1e-12:
            pareto_mask.append(True)
            min_cr_so_far = float(row["CR"])
        else:
            pareto_mask.append(False)
    df["pareto_optimal"] = pareto_mask
    return df


def run_random_search(
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
    budget: int,
    seed: int = 11,
    cr_limit: float = 0.10,
    initial_genes: Sequence[float] = DEFAULT_INITIAL_GENES,
    train_idx: Sequence[int] = TRAIN_IDX,
) -> List[float]:
    """Pembanding pencarian acak dengan budget evaluasi dan kandidat awal yang sama."""
    rng = random.Random(seed)
    best = list(initial_genes)
    best_score = evaluate_fitness(best, local_priorities, next_roas, train_idx, cr_limit)

    equal_genes = [1, 1, 1]
    equal_score = evaluate_fitness(equal_genes, local_priorities, next_roas, train_idx, cr_limit)
    if equal_score > best_score:
        best, best_score = equal_genes, equal_score

    for _ in range(max(0, budget - 2)):
        candidate = rng.choices(SAATY_SCALE, k=3)
        score = evaluate_fitness(candidate, local_priorities, next_roas, train_idx, cr_limit)
        if score > best_score:
            best, best_score = candidate, score
    return best


def run_benchmark_grid(
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
    configurations: Sequence[Tuple[int, float]] = ((20, 0.10), (20, 0.25), (40, 0.10), (40, 0.25)),
    seeds: Sequence[int] = (11, 22, 33, 44, 55),
    generations: int = 60,
    crossover_rate: float = 0.80,
    cr_limit: float = 0.10,
    initial_genes: Sequence[float] = DEFAULT_INITIAL_GENES,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple[int, float], np.ndarray]]:
    """Jalankan grid eksperimen parameter GA seperti Bagian 9-10 notebook."""
    records = []
    mean_curves: Dict[Tuple[int, float], np.ndarray] = {}

    for pop_size, mut_rate in configurations:
        histories = []
        for seed in seeds:
            res = run_genetic_algorithm(
                local_priorities=local_priorities,
                next_roas=next_roas,
                population_size=pop_size,
                generations=generations,
                mutation_rate=mut_rate,
                crossover_rate=crossover_rate,
                seed=seed,
                cr_limit=cr_limit,
                initial_genes=initial_genes,
            )
            weights = res["best_weights"]
            histories.append(res["history"])
            records.append({
                "populasi": pop_size,
                "mutasi": mut_rate,
                "seed": seed,
                "train": res["best_fitness"],
                "validasi": mean_correlation(weights, VALID_IDX, local_priorities, next_roas),
                "test": mean_correlation(weights, TEST_IDX, local_priorities, next_roas),
                "CR": res["best_cr"],
                "detik": res["elapsed"],
                "gen": f"[{', '.join(format_saaty(g) for g in res['best_genes'])}]",
            })
        mean_curves[(pop_size, mut_rate)] = np.mean(histories, axis=0)

    experiments = pd.DataFrame(records)
    summary = (
        experiments.groupby(["populasi", "mutasi"])
        .agg(
            train_mean=("train", "mean"),
            train_std=("train", "std"),
            validasi_mean=("validasi", "mean"),
            validasi_std=("validasi", "std"),
            test_mean=("test", "mean"),
            detik_mean=("detik", "mean"),
        )
        .reset_index()
        .sort_values(["validasi_mean", "populasi", "mutasi"], ascending=[False, True, True])
    )
    return experiments, summary, mean_curves


def build_recommendations(
    weights: np.ndarray,
    indices: Sequence[int],
    months: Sequence[pd.Period],
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
) -> pd.DataFrame:
    """Bangun tabel skor, peringkat rekomendasi, dan ROAS aktual untuk periode tertentu."""
    rows = []
    for i in indices:
        scores = local_priorities[i] @ weights
        predicted_ranks = ranks(scores)
        actual_ranks = ranks(next_roas[i])
        for p, platform in enumerate(PLATFORMS):
            rows.append({
                "bulan_indikator": str(months[i]),
                "bulan_target": str(months[i + 1]),
                "platform": platform,
                "skor": float(scores[p]),
                "peringkat_rekomendasi": int(predicted_ranks[p]),
                "ROAS_aktual": float(next_roas[i, p]),
                "peringkat_ROAS": int(actual_ranks[p]),
                "cocok": predicted_ranks[p] == actual_ranks[p],
            })
    return pd.DataFrame(rows)


def run_sensitivity_sweep(
    base_weights: np.ndarray,
    local_priorities: np.ndarray,
    next_roas: np.ndarray,
    deltas: Sequence[float] = (-0.50, -0.40, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50),
    indices: Sequence[int] = TEST_IDX,
) -> pd.DataFrame:
    """Uji sensitivitas satu kriteria pada rentang gangguan delta, lalu normalkan ulang."""
    rows = []
    for j, criterion in enumerate(CRITERIA):
        for delta in deltas:
            w = base_weights.copy()
            w[j] = max(1e-6, w[j] * (1.0 + delta))
            w = w / w.sum()
            corr = mean_correlation(w, indices, local_priorities, next_roas)
            rows.append({
                "kriteria_diubah": criterion,
                "perubahan_persen": round(delta * 100),
                "perubahan": delta,
                "korelasi_test": corr,
                "w_CTR": w[0],
                "w_CPC": w[1],
                "w_CVR": w[2],
            })
    return pd.DataFrame(rows)
