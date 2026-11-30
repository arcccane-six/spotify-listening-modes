"""Listening-modes pipeline: raw Spotify streaming history -> listening modes.

Every stage is a plain function that prints what it did, so the notebook can
call them one at a time and the README can quote the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "streaming-history"
FEATURES_CSV = ROOT / "data" / "raw" / "features" / "features.csv"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

FEATURE_COLUMNS = ["danceability", "energy", "valence", "acousticness", "tempo"]

PLAY_COLUMNS = [
    "ts",
    "ms_played",
    "offline",
    "offline_timestamp",
    "conn_country",
    "spotify_track_uri",
    "master_metadata_track_name",
    "master_metadata_album_artist_name",
    "skipped",
    "shuffle",
    "reason_start",
    "reason_end",
    "platform",
]

MIN_MS_PLAYED = 30_000
SESSION_GAP = pd.Timedelta(minutes=30)
WIB_OFFSET = pd.Timedelta(hours=7)
RANDOM_STATE = 42
MODE_NAMES = {
    0: "Loud & Produced",
    1: "Acoustic & Mellow"}



# Load
def load_plays(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load and concatenate every Extended Streaming History JSON part."""
    files = sorted(Path(raw_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No .json parts found in {raw_dir}")

    frames = []
    for path in files:
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
        frames.append(pd.DataFrame.from_records(records))
        print(f"  {path.name:<42} {len(records):>7,} rows")

    plays = pd.concat(frames, ignore_index=True)
    for column in PLAY_COLUMNS:
        if column not in plays:
            plays[column] = pd.NA

    # Schema drift: offline is sometimes null, offline_timestamp is optional.
    plays["offline"] = plays["offline"].fillna(False).astype(bool)
    print(f"Loaded {len(files)} files -> {len(plays):,} raw plays")
    return plays


def attach_track_id(plays: pd.DataFrame) -> pd.DataFrame:
    """Drop non-music rows and derive track_id from the Spotify URI."""
    has_uri = plays["spotify_track_uri"].notna()
    tracks = plays[has_uri].copy()
    tracks["track_id"] = tracks["spotify_track_uri"].str.split(":").str[-1]
    dropped = len(plays) - len(tracks)
    print(
        f"Music-only rows: {len(tracks):,} / {len(plays):,} "
        f"({len(tracks) / len(plays):.1%}); dropped {dropped:,} "
        "podcast/audiobook rows with no spotify_track_uri"
    )
    return tracks


def load_features(path: Path = FEATURES_CSV) -> pd.DataFrame:
    """Load the tracks dataset and dedupe by track_id before any join."""
    features = pd.read_csv(path)
    raw_rows = len(features)
    features = features.drop_duplicates(subset="track_id", keep="first")
    print(
        f"Features: {raw_rows:,} rows -> {len(features):,} unique track_id "
        f"(removed {raw_rows - len(features):,} duplicate genre rows)"
    )
    return features[["track_id", *FEATURE_COLUMNS]].reset_index(drop=True)


def join_features(plays: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Left-join audio features and report the match rate before dropping."""
    merged = plays.merge(features, on="track_id", how="left", validate="many_to_one")
    matched = merged["danceability"].notna()
    print(
        f"Feature match: {matched.sum():,} / {len(merged):,} plays "
        f"({matched.mean():.1%}) — dropping unmatched plays"
    )
    return merged[matched].reset_index(drop=True)


# Clean
def dedupe_plays(plays: pd.DataFrame) -> pd.DataFrame:
    """Duplicate (ts, spotify_track_uri) pairs are the same play logged twice.

    Keep the longest ms_played in each group: the duplicates are often a real
    listen plus an interrupted fragment logged as 0 ms, so keep="first" would
    arbitrarily discard the listen and hand a 0 ms row to the 30 s filter.
    """
    before = len(plays)
    deduped = (
        plays.sort_values("ms_played", ascending=False, kind="stable")
        .drop_duplicates(subset=["ts", "spotify_track_uri"], keep="first")
        .reset_index(drop=True)
    )
    print(
        f"Dedupe on (ts, spotify_track_uri): {before:,} -> {len(deduped):,} "
        f"(removed {before - len(deduped):,})"
    )
    return deduped.reset_index(drop=True)


def filter_ms_played(plays: pd.DataFrame, min_ms: int = MIN_MS_PLAYED) -> pd.DataFrame:
    """Keep only plays that lasted at least 30 seconds."""
    before = len(plays)
    kept = plays[plays["ms_played"] >= min_ms].copy()
    print(
        f"ms_played >= {min_ms:,}: kept {len(kept):,} / {before:,} "
        f"({len(kept) / before:.1%})"
    )
    return kept.reset_index(drop=True)


def order_by_time(plays: pd.DataFrame) -> pd.DataFrame:
    """Chronological order with a total tiebreak.

    Tied ``ts`` values are common (2,712 in the raw history), and
    ``sort_values("ts")`` defaults to an unstable quicksort, so tied plays can
    be permuted arbitrarily. Sorting by ``(ts, spotify_track_uri)`` makes the
    play sequence — and anything derived from adjacency — reproducible.
    """
    return plays.sort_values(["ts", "spotify_track_uri"], kind="stable").reset_index(
        drop=True
    )


def add_time_columns(plays: pd.DataFrame) -> pd.DataFrame:
    """Sort by time, parse UTC timestamps, derive Jakarta (UTC+7) hours."""
    ordered = order_by_time(plays)
    ordered["ts_utc"] = pd.to_datetime(ordered["ts"], utc=True, format="ISO8601")
    ordered["hour_wib"] = (ordered["ts_utc"] + WIB_OFFSET).dt.hour
    ordered["year"] = ordered["ts_utc"].dt.year
    return ordered


def per_year_counts(plays: pd.DataFrame) -> pd.Series:
    counts = plays.groupby("year").size().rename("plays")
    print("Plays per year after cleaning:")
    for year, count in counts.items():
        print(f"  {year:>4}  {count:>7,}")
    print(f"  total {len(plays):>7,}")
    return counts


# Cluster on audio features
def unique_track_features(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per track so popular tracks do not dominate the metrics."""
    tracks = (
        plays.drop_duplicates(subset="track_id")[["track_id", *FEATURE_COLUMNS]]
        .sort_values("track_id")
        .reset_index(drop=True)
    )
    print(f"Unique tracks in cleaned plays: {len(tracks):,}")
    return tracks


def scale_features(track_features: pd.DataFrame) -> tuple[np.ndarray, MinMaxScaler]:
    scaler = MinMaxScaler()
    matrix = scaler.fit_transform(track_features[FEATURE_COLUMNS])
    return matrix, scaler


def sweep_clusters(
    matrix: np.ndarray,
    k_values: range = range(2, 10),
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Silhouette and Davies-Bouldin for every k. Higher / lower is better."""
    rows = []
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(
            matrix
        )
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(matrix, labels),
                "davies_bouldin": davies_bouldin_score(matrix, labels),
            }
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    return table


def pick_k(sweep: pd.DataFrame) -> int:
    """Highest silhouette wins; DBI is reported alongside and not overridden."""
    best = sweep.iloc[sweep["silhouette"].to_numpy().argmax()]
    print(
        f"Chosen k={int(best['k'])} (silhouette={best['silhouette']:.4f}, "
        f"DBI={best['davies_bouldin']:.4f})"
    )
    return int(best["k"])


def fit_clusters(
    plays: pd.DataFrame,
    track_features: pd.DataFrame,
    k: int,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, KMeans, np.ndarray]:
    """Fit KMeans on unique tracks, then label every play by its track."""
    matrix, _ = scale_features(track_features)
    model = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(matrix)
    labelled_tracks = track_features.assign(cluster=model.labels_)
    labelled_plays = plays.merge(
        labelled_tracks[["track_id", "cluster"]], on="track_id", how="left"
    )
    shares = labelled_plays["cluster"].value_counts().sort_index()
    print(
        "Plays per listening mode: "
        + ", ".join(f"{cluster}={count:,}" for cluster, count in shares.items())
    )
    return labelled_plays, labelled_tracks, model, matrix


def pca_projection(matrix: np.ndarray) -> tuple[np.ndarray, PCA]:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    projected = pca.fit_transform(matrix)
    print(
        f"PCA 2D explains {pca.explained_variance_ratio_.sum():.1%} of variance "
        f"({pca.explained_variance_ratio_[0]:.1%} + "
        f"{pca.explained_variance_ratio_[1]:.1%})"
    )
    return projected, pca


# Profiles and dynamics
def cluster_profile(plays: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    profile = tracks.groupby("cluster")[FEATURE_COLUMNS].mean()
    profile["n_tracks"] = tracks.groupby("cluster").size()
    profile["n_plays"] = plays.groupby("cluster").size()
    profile["play_share"] = profile["n_plays"] / len(plays)
    return profile.reset_index()


def interruption_ts(plays: pd.DataFrame) -> np.ndarray:
    """Sorted start times of podcast/audiobook records (rows with no track URI).

    Naive-UTC datetime64 for `np.searchsorted`. These rows never reach the
    labelled frame, but a podcast started between two songs ends the session.
    """
    ts = pd.to_datetime(
        plays.loc[plays["spotify_track_uri"].isna(), "ts"], utc=True, format="ISO8601"
    )
    return np.sort(ts.dt.tz_localize(None).to_numpy())


def transition_matrix(
    plays: pd.DataFrame, breaks: np.ndarray | None = None
) -> pd.DataFrame:
    """P(next mode | current mode) over adjacent plays within a listening session.

    A pair is dropped if it spans more than SESSION_GAP (a new session, not a
    next play), repeats the same track (a replay, a self-transition by
    construction), or has a podcast/audiobook record between its two plays.
    Unfeatured music does not break the chain; podcast/audiobook does.
    """
    ordered = order_by_time(plays)
    current = ordered["cluster"]
    following = current.shift(-1)
    gap = ordered["ts_utc"].shift(-1) - ordered["ts_utc"]
    replay = ordered["track_id"] == ordered["track_id"].shift(-1)
    valid = following.notna() & (gap <= SESSION_GAP) & ~replay
    rule = "session gap, replays"
    if breaks is not None:
        starts = ordered["ts_utc"].dt.tz_localize(None).to_numpy()
        ends = ordered["ts_utc"].shift(-1).dt.tz_localize(None).to_numpy()
        blocked = np.searchsorted(breaks, ends, "left") > np.searchsorted(
            breaks, starts, "right"
        )
        valid &= ~blocked
        rule += ", podcast/audiobook breaks"
    print(
        f"Transition pairs used: {valid.sum():,} / {following.notna().sum():,} "
        f"({rule} excluded)"
    )
    matrix = pd.crosstab(
        current[valid], following[valid].astype(int), normalize="index"
    )
    matrix.index.name = "from_cluster"
    matrix.columns.name = "to_cluster"
    return matrix


def hourly_proportions(plays: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(plays["hour_wib"], plays["cluster"])
    counts = counts.reindex(range(24), fill_value=0)
    return counts.div(counts.sum(axis=1), axis=0)


# Plots
def _finish(fig: Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path


def plot_sweep(sweep: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(sweep["k"], sweep["silhouette"], marker="o", color="#4c72b0")
    ax.set_xlabel("k (clusters)")
    ax.set_ylabel("silhouette score", color="#4c72b0")
    ax.tick_params(axis="y", labelcolor="#4c72b0")
    ax2 = ax.twinx()
    ax2.plot(sweep["k"], sweep["davies_bouldin"], marker="s", color="#c44e52")
    ax2.set_ylabel("Davies-Bouldin index", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")
    ax.set_title("Cluster-count sweep: silhouette vs Davies-Bouldin")
    return _finish(fig, "silhouette.png")


def plot_pca(projected: np.ndarray, labels: np.ndarray, k: int) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    palette = sns.color_palette("viridis", k)
    ax.scatter(
        projected[:, 0],
        projected[:, 1],
        c=[palette[label] for label in labels],
        s=8,
        alpha=0.55,
        linewidths=0,
    )
    handles = [
        Line2D(
            [], [], marker="o", linestyle="", color=palette[label],
            label=MODE_NAMES.get(label, f"mode {label}"), markersize=7,
        )
        for label in range(k)
    ]
    ax.legend(handles=handles, title="listening mode", frameon=False, loc="best")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Tracks in audio-feature space, projected to 2D")
    return _finish(fig, "pca.png")


def plot_transition_heatmap(matrix: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    matrix = matrix.rename(index=MODE_NAMES, columns=MODE_NAMES)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="mako",
        vmin=0,
        vmax=1,
        square=True,
        cbar_kws={"label": "transition probability"},
        ax=ax,
    )
    ax.set_xlabel("next listening mode")
    ax.set_ylabel("current listening mode")
    ax.set_title("Mode-to-mode transition probabilities")
    return _finish(fig, "transition_heatmap.png")


def plot_hourly(hourly: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colours = sns.color_palette("viridis", hourly.shape[1])
    for position, cluster in enumerate(hourly.columns):
        ax.plot(
            hourly.index,
            hourly[cluster],
            marker="o",
            markersize=3,
            color=colours[position],
            label=MODE_NAMES.get(int(cluster), f"mode {cluster}"),
        )
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("hour of day (WIB, UTC+7)")
    ax.set_ylabel("share of plays")
    ax.set_title("Listening-mode mix across the day")
    ax.legend(title="listening mode", frameon=False, ncol=2)
    return _finish(fig, "hourly.png")


# Orchestration
def build_outputs(
    plays: pd.DataFrame,
    tracks: pd.DataFrame,
    model: KMeans,
    matrix: np.ndarray,
    k: int,
    breaks: np.ndarray | None = None,
) -> dict[str, Path]:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    projected, _ = pca_projection(matrix)
    profile = cluster_profile(plays, tracks)
    transitions = transition_matrix(plays, breaks)
    hourly = hourly_proportions(plays)

    profile_path = TABLE_DIR / "cluster_profile.csv"
    profile.to_csv(profile_path, index=False)
    print(f"wrote {profile_path.relative_to(ROOT)}")

    transition_path = TABLE_DIR / "transition_matrix.csv"
    transitions.to_csv(transition_path)
    print(f"wrote {transition_path.relative_to(ROOT)}")

    return {
        "pca": plot_pca(projected, model.labels_, k),
        "heatmap": plot_transition_heatmap(transitions),
        "hourly": plot_hourly(hourly),
    }


def run_pipeline() -> dict:
    print("== Load ==")
    raw = load_plays()
    plays = attach_track_id(raw)
    breaks = interruption_ts(raw)
    features = load_features()

    print("\n== Join ==")
    plays = join_features(plays, features)

    print("\n== Clean ==")
    plays = dedupe_plays(plays)
    plays = filter_ms_played(plays)
    plays = add_time_columns(plays)
    per_year_counts(plays)

    print("\n== Cluster ==")
    tracks = unique_track_features(plays)
    matrix, _ = scale_features(tracks)
    sweep = sweep_clusters(matrix)
    k = pick_k(sweep)
    plays, tracks, model, matrix = fit_clusters(plays, tracks, k)

    print("\n== Outputs ==")
    plot_sweep(sweep)
    figures = build_outputs(plays, tracks, model, matrix, k, breaks)

    return {
        "plays": plays,
        "tracks": tracks,
        "model": model,
        "matrix": matrix,
        "sweep": sweep,
        "k": k,
        "figures": figures,
    }


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    run_pipeline()


if __name__ == "__main__":
    main()

