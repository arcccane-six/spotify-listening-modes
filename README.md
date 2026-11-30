# spotify-listening-modes

Clustering ~8,6 years of personal Spotify streaming history into **two listening
modes** — an energetic/produced mode and an acoustic/mellow one — then showing
*when* each mode appears across the day and *how sticky* each mode is.

![Listening-mode mix across the day](reports/figures/hourly.png)

## TL;DR

- **37,542** cleaned plays (of 140,424 raw) spanning **2017-10 → 2026-05**,
  **1,658** unique tracks, **~2,145 hours** listened.
- KMeans on five Spotify audio features (`danceability, energy, valence,
  acousticness, tempo`, MinMax-scaled) swept `k = 2..9`. Both silhouette
  (0.384) and Davies–Bouldin (1.042) pick **`k = 2`**.
- **Loud & Produced** = 58.5% of plays. **Acoustic & Mellow** = 41.5% of plays.

## Data

| Input | What | Size |
|---|---|---|
| `data/raw/streaming-history/*.json` | Spotify Extended Streaming History, every part, 2017–2026 (Audio **and** Video-named files — the latter still contain music) | 140,424 plays |
| `data/raw/features/features.csv` | Kaggle *Spotify Tracks Dataset*, multiple genre rows per track | 114,000 rows → 89,741 tracks |

`data/` is **gitignored** — the raw history contains `ip_addr`.

## Three findings

### 1. There are two listening modes, not five

The `k` sweep is not close: silhouette drops from **0.384 at `k=2`** to 0.292 at
`k=3`, and Davies–Bouldin climbs from **1.042 to 1.275**. Both metrics point the
same way, so `k=2` is what the data supports (the sweep is reported, not
overridden).

| mode | danceability | energy | valence | acousticness | tempo | tracks | plays |
|---|---|---|---|---|---|---|---|
| 0 — Loud & Produced | 0.578 | **0.727** | 0.465 | 0.098 | 124.9 | 1,096 | 21,949 |
| 1 — Acoustic & Mellow | 0.563 | 0.356 | 0.295 | **0.709** | 116.0 | 562 | 15,593 |

![Silhouette sweep](reports/figures/silhouette.png)

The low absolute silhouette is honest: these features form a continuous
spectrum, not isolated islands. The PCA plot shows two clouds sitting side by
side along PC1, which is exactly the "opposite ends of one axis" reading.

![PCA](reports/figures/pca.png)

### 2. Modes are sticky, so sessions are coherent

P(next mode | current mode), on the timestamp-sorted play sequence:

| from → to | Loud & Produced | Acoustic & Mellow |
|---|---|---|
| **Loud & Produced** | **0.76** | 0.24 |
| **Acoustic & Mellow** | 0.33 | **0.67** |

Pairs are counted only when the next play starts within 30 minutes of the
previous one and is a different track (31,477 of 37,541 adjacent pairs). Music
plays dropped at the feature join or the 30 s filter do not break the chain;
a podcast or audiobook started between the two plays does. Replays
are excluded because repeating a song is a self-transition by construction. Within
that, staying put is the most likely transition for both modes, so the listener
tends to settle into one mode for a stretch. The effect is stronger for the
energetic mode (0.76) than the acoustic one (0.67).

![Transition matrix](reports/figures/transition_heatmap.png)

### 3. The modes split the day

Using `hour_wib = ts + 7h` (listener is `conn_country = ID`), the energetic mode
owns the evening — it peaks at **17:00 with 68.7%** of plays — while the
acoustic mode peaks at **06:00 with 58.0%** and bottoms out at exactly the
energetic peak (31.3% at 17:00). Evening 17–22 averages 65.1% energetic
(mean of the per-hour shares plotted below; pooling all plays instead gives 64.8%),
falling to 52.7% over 00–05.

## Pipeline

`src/pipeline.py` is plain functions, no notebook-only state:

1. **Load** every JSON part, tolerating schema drift (`offline` is sometimes
   `null`; `offline_timestamp` is optional and mixes epoch seconds/millis).
2. **Keep music only** — rows with a non-null `spotify_track_uri` (drops
   podcasts/audiobooks): 139,728 / 140,424 = 99.5%.
3. **Join features** — `drop_duplicates` on `track_id` *first*, then join and
   report the match rate **before** dropping unmatched: **31.2%**.
4. **Dedupe** on `(ts, spotify_track_uri)`, keeping the longest `ms_played` per
   group (duplicates are often a real listen plus a 0 ms fragment): 43,564 → 43,338.
5. **Filter** `ms_played >= 30s`: keeps 86.6% → 37,542 plays.
6. **Sort by `(ts, spotify_track_uri)`**, parse UTC, add `hour_wib`. Ties in `ts`
   are common, so the URI is the tiebreak that makes the play order total.
7. **Cluster** unique tracks, sweep `k = 2..9`, pick by silhouette.
8. **Outputs** — PCA scatter, cluster profile, transition matrix (podcast and
   audiobook records break a session; unfeatured or short music plays do not),
   hourly mix.

## Results

| Figure | What it shows |
|---|---|
| `reports/figures/silhouette.png` | silhouette + Davies–Bouldin across `k` |
| `reports/figures/pca.png` | unique tracks in 2D (76.6% of variance) |
| `reports/figures/transition_heatmap.png` | mode-to-mode persistence |
| `reports/figures/hourly.png` | mode share by hour of day (WIB) |

Tables: `reports/tables/cluster_profile.csv`,
`reports/tables/transition_matrix.csv`.

## Caveats

- Only **31.2%** of plays join to audio features, so the modes describe the
  *featured* portion of the library, not everything streamed.
- Features are Spotify's own audio analysis, not measured from the audio.
- Clusters are fit on unique tracks and then applied to plays, so a mode's play
  share reflects both track count and replay frequency.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline          # writes reports/ and prints every stage
jupyter notebook notebooks/01_listening_modes.ipynb
```
