"""Build the HW4 stock and manager tables offline (Python 3, NumPy, pandas)."""

import argparse
import os
from pathlib import Path

# Use one BLAS thread for consistent floating-point decompositions.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


CUTOFF = "2026-03-02"
ANCHOR_COUNT = 13
AFFINITY_WEIGHT = 0.8
COLD_WEIGHT = 0.6

# Generic descriptors in the provided names are the only cold-start metadata.
NAME_CUES = (
    r"\b(?:pharma\w*|therapeutic\w*|medicines?|biopharma\w*)\b",
    r"\b(?:medical|surgical|dental|imaging|bioscien\w*|biomedical|health\w*)\b",
    r"\b(?:bank\w*|banc\w*|wealth\w*|financial|finance|insurance|credit)\b",
    r"\b(?:mining|metals?|materials?|refining|steel|silver)\b",
    r"\b(?:energy|power|electric|oil|gas|petroleum|drilling)\b",
    r"\b(?:aerospace|defense|defence|aviation|space|rocket\w*)\b",
    r"\b(?:micro\w*|semiconductor\w*|electronic\w*|devices?)\b",
    r"\b(?:software|networks?|mobile|digital|comput\w*|cloud|data|analytics)\b",
    r"\b(?:infrastructure|logistics|transport\w*|equipment|automation|industrial\w*)\b",
    r"\b(?:food\w*|coffee|beverage\w*|retail\w*|restaurant\w*)\b",
)


def normalized_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def vector_pairs(manager_features, stock_features):
    """Give each side its own padding axis while preserving cross dot products."""
    managers = manager_features / max(1.0, np.linalg.norm(manager_features, axis=1).max())
    stocks = stock_features / max(1.0, np.linalg.norm(stock_features, axis=1).max())
    manager_pad = np.sqrt(np.maximum(0, 1 - (managers ** 2).sum(axis=1)))
    stock_pad = np.sqrt(np.maximum(0, 1 - (stocks ** 2).sum(axis=1)))
    manager_vectors = np.column_stack((managers, manager_pad, np.zeros(len(managers))))
    stock_vectors = np.column_stack((stocks, np.zeros(len(stocks)), stock_pad))
    return manager_vectors, stock_vectors


class Dataset:
    def __init__(self, directory):
        self.companies = pd.read_csv(directory / "companies.csv", dtype=str).set_index("stock_id")
        self.managers = pd.read_csv(directory / "manager_info.csv", dtype=str).set_index("manager_id")
        self.filings = pd.read_csv(directory / "filings.csv", dtype=str)
        self.holdings = pd.read_csv(directory / "holdings.csv", dtype={"value_usd": float})
        self.quarters = sorted(self.filings["quarter_end"].unique())
        self.established = self.companies["status"].eq("established").to_numpy()
        self.listings = self.companies["listing_date"].fillna("0000-00-00").to_numpy()
        self.name_features = np.column_stack([
            self.companies["company_name"].str.contains(cue, case=False, regex=True).to_numpy()
            for cue in NAME_CUES
        ]).astype(float)

    def quarter(self, quarter_end, as_of):
        reports = self.filings.loc[
            self.filings["quarter_end"].eq(quarter_end) & self.filings["filing_date"].le(as_of),
            "manager_id",
        ]
        positions = self.holdings.loc[
            self.holdings["quarter_end"].eq(quarter_end)
            & self.holdings["filing_date"].le(as_of)
            & self.holdings["manager_id"].isin(reports)
            & self.holdings["value_usd"].gt(0),
            ["manager_id", "stock_id", "value_usd"],
        ]
        values = np.zeros((len(self.managers), len(self.companies)))
        values[
            self.managers.index.get_indexer(positions["manager_id"]),
            self.companies.index.get_indexer(positions["stock_id"]),
        ] = positions["value_usd"].to_numpy()
        return self.managers.index.isin(reports), values


def rank_signal(values):
    return 2 * pd.Series(values).rank(pct=True).to_numpy() - 1


def select_anchors(profiles, count):
    """Select actual stocks that cover the range of ownership profiles."""
    similarity = np.clip(profiles @ profiles.T, -1, 1)
    anchors = [int(np.argmax(similarity.mean(axis=1)))]
    nearest_similarity = similarity[:, anchors[0]].copy()
    for _ in range(count - 1):
        nearest_similarity[anchors] = np.inf
        index = int(np.argmin(nearest_similarity))
        anchors.append(index)
        nearest_similarity = np.maximum(nearest_similarity, similarity[:, index])
    return anchors


def fit(data, as_of, affinity_weight=AFFINITY_WEIGHT, cold_weight=COLD_WEIGHT,
        history_weight=0.75):
    shape = (len(data.managers), len(data.companies))
    ownership = np.zeros(shape)
    opportunities = np.zeros(shape)
    size_signal = np.zeros(shape)
    concentration = np.zeros(len(data.managers))
    concentration_weight = np.zeros(len(data.managers))
    ipo_buys = np.zeros(len(data.managers))
    ipo_opportunities = np.zeros(len(data.managers))
    public_quarters = [q for q in data.quarters if q <= as_of]
    for age, quarter_end in enumerate(reversed(public_quarters)):
        filed, values = data.quarter(quarter_end, as_of)
        eligible = data.listings <= quarter_end
        held = (values > 0) & eligible
        values *= eligible
        weight = 0.70 ** age
        ownership += weight * held
        opportunities += weight * (filed[:, None] & eligible)
        total = values.sum(axis=1)
        allocation = values / np.maximum(total[:, None], 1)
        size_signal += weight * np.sqrt(allocation)

        # Effective number of positions, expressed in the opposite direction.
        established_values = values[:, data.established]
        core_total = established_values.sum(axis=1)
        core_weights = established_values / np.maximum(core_total[:, None], 1)
        concentration += weight * (core_weights ** 2).sum(axis=1)
        concentration_weight += weight * (core_total > 0)
        prior_quarter = max((q for q in data.quarters if q < quarter_end), default="0000-00-00")
        first_quarter = ~data.established & (data.listings > prior_quarter) & eligible
        ipo_buys += weight * held[:, first_quarter].sum(axis=1)
        ipo_opportunities += weight * filed * first_quarter.sum()

    holding_fraction = ownership / np.maximum(opportunities, 1e-12)
    average_size = size_signal / np.maximum(opportunities, 1e-12)
    preference = 0.8 * holding_fraction + 0.2 * np.sqrt(average_size)
    established = np.flatnonzero(data.established)
    # Center each manager's preferences, then center each stock across managers.
    preference -= preference[:, established].mean(axis=1, keepdims=True)
    observed = opportunities > 0
    stock_means = (preference * observed).sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    preference = (preference - stock_means) * observed
    profiles = normalized_rows(preference.T)
    anchors = established[select_anchors(profiles[established], ANCHOR_COUNT)]
    similarities = profiles @ profiles[anchors].T

    # Soft neighborhoods let a manager's other stocks inform each anchor score.
    neighborhood = np.exp(4 * similarities[established])
    neighborhood /= neighborhood.sum(axis=0, keepdims=True)
    manager_affinity = normalized_rows(preference[:, established] @ neighborhood)
    observed_affinity = normalized_rows(similarities)

    # Borrow a profile from supported names that share generic descriptors.
    cues = normalized_rows(data.name_features)
    cue_matches = cues @ cues.T
    np.fill_diagonal(cue_matches, 0)
    holder_count = (ownership > 0).sum(axis=0)
    cue_matches *= np.minimum(holder_count / 5, 1)
    lexical = (cue_matches @ observed_affinity) / np.maximum(
        1, cue_matches.sum(axis=1, keepdims=True)
    )
    confidence = holder_count / (holder_count + 4.0)
    confidence[data.established] = 1
    stock_affinity = confidence[:, None] * observed_affinity + (1 - confidence[:, None]) * lexical

    has_concentration = concentration_weight > 0
    concentration = concentration / np.maximum(concentration_weight, 1e-12)
    concentration[~has_concentration] = (
        np.median(concentration[has_concentration]) if has_concentration.any() else 0
    )
    concentration_rank = rank_signal(concentration)
    pooled_ipo_rate = (ipo_buys.sum() + 1) / (ipo_opportunities.sum() + 100)
    participation = rank_signal((ipo_buys + 16 * pooled_ipo_rate) / (ipo_opportunities + 16))
    evidence = history_weight * ipo_opportunities / (ipo_opportunities + 16)
    ipo_appeal = (1 - evidence) * concentration_rank + evidence * participation

    affinity_scale = cold_weight + (affinity_weight - cold_weight) * confidence
    manager_features = np.column_stack((ipo_appeal, manager_affinity))
    stock_features = np.column_stack((~data.established, affinity_scale[:, None] * stock_affinity))
    return vector_pairs(manager_features, stock_features)


def write_table(path, index, vectors):
    columns = [f"d{i}" for i in range(1, 17)]
    pd.DataFrame(vectors, index=index, columns=columns).to_csv(
        path, float_format="%.10f", lineterminator="\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    data = Dataset(args.data_dir)
    managers, stocks = fit(data, CUTOFF)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "stocks.csv", data.companies.index, stocks)
    write_table(args.output_dir / "managers.csv", data.managers.index, managers)


if __name__ == "__main__":
    main()
