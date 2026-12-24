"""
Stage 8: Match Statistics & Analysis (Distance Covered, Player Heatmaps, Events Summary)
Uses cleaned Metrica Sports Tracking & Events CSVs (pitch: 105m x 68m).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
METRICA_DIR = BASE_DIR / "processed_data" / "metrica"
OUT_DIR = BASE_DIR / "outputs" / "statistics"

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def compute_player_distances(tracking_df: pd.DataFrame, team_prefix: str) -> pd.DataFrame:
    """Compute total distance covered (in meters and km) for each player."""
    x_cols = [c for c in tracking_df.columns if c.startswith(f"{team_prefix}_") and c.endswith("_X")]
    records = []

    for xc in x_cols:
        yc = xc[:-2] + "_Y"
        player = xc[:-2]
        x_m = tracking_df[xc].to_numpy(dtype=np.float64) * PITCH_LENGTH_M
        y_m = tracking_df[yc].to_numpy(dtype=np.float64) * PITCH_WIDTH_M

        dx = np.diff(x_m)
        dy = np.diff(y_m)
        step_dist = np.sqrt(dx**2 + dy**2)

        # Filter out NaNs and unrealistic single-frame teleport jumps (> 1.5m per 0.04s)
        valid = (~np.isnan(step_dist)) & (step_dist < 1.5)
        total_m = float(np.sum(step_dist[valid]))
        minutes_played = float(np.sum(~np.isnan(x_m)) / (25.0 * 60.0))

        if total_m > 100:
            records.append(
                {
                    "Player": player,
                    "Team": team_prefix,
                    "Distance_m": round(total_m, 1),
                    "Distance_km": round(total_m / 1000.0, 2),
                    "Minutes": round(minutes_played, 1),
                }
            )

    return pd.DataFrame(records).sort_values("Distance_km", ascending=False)


def draw_pitch(ax):
    """Draw a clean 105m x 68m football pitch outline."""
    ax.plot([0, 105, 105, 0, 0], [0, 0, 68, 68, 0], color="white", lw=1.5)
    ax.plot([52.5, 52.5], [0, 68], color="white", lw=1.2)
    center_circle = plt.Circle((52.5, 34), 9.15, color="white", fill=False, lw=1.2)
    ax.add_patch(center_circle)
    # Penalty areas
    ax.plot([0, 16.5, 16.5, 0], [13.84, 13.84, 54.16, 54.16], color="white", lw=1.2)
    ax.plot([105, 88.5, 88.5, 105], [13.84, 13.84, 54.16, 54.16], color="white", lw=1.2)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 68)
    ax.set_aspect("equal")


def plot_player_heatmap(tracking_df: pd.DataFrame, player_col_prefix: str, out_path: Path):
    x_m = tracking_df[f"{player_col_prefix}_X"].dropna() * PITCH_LENGTH_M
    y_m = tracking_df[f"{player_col_prefix}_Y"].dropna() * PITCH_WIDTH_M
    valid_idx = x_m.index.intersection(y_m.index)
    x_m, y_m = x_m.loc[valid_idx].to_numpy(), y_m.loc[valid_idx].to_numpy()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor("#1b5e20")
    h = ax.hist2d(x_m, y_m, bins=[35, 22], range=[[0, 105], [0, 68]], cmap="hot", alpha=0.85)
    draw_pitch(ax)
    plt.colorbar(h[3], ax=ax, label="Frame Density")
    ax.set_title(f"Player Heatmap: {player_col_prefix} (Game 1)")
    ax.set_xlabel("Pitch Length (m)")
    ax.set_ylabel("Pitch Width (m)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Stats] Loading cleaned Game 1 tracking & events data...")

    home_df = pd.read_csv(METRICA_DIR / "game1_tracking_home_clean.csv")
    away_df = pd.read_csv(METRICA_DIR / "game1_tracking_away_clean.csv")
    events_df = pd.read_csv(METRICA_DIR / "game1_events_clean.csv")

    # 1. Distance Covered
    home_dist = compute_player_distances(home_df, "Home")
    away_dist = compute_player_distances(away_df, "Away")
    all_dist = pd.concat([home_dist, away_dist], ignore_index=True).sort_values("Distance_km", ascending=False)
    all_dist.to_csv(OUT_DIR / "game1_player_distances.csv", index=False)

    top10 = all_dist.head(10)
    print("\n[Stats] Top 5 Players by Distance Covered (Game 1):")
    print(top10.head(5).to_string(index=False))

    plt.figure(figsize=(9, 5))
    colors = ["#1f77b4" if t == "Home" else "#ff7f0e" for t in top10["Team"]]
    plt.barh(top10["Player"][::-1], top10["Distance_km"][::-1], color=colors[::-1])
    plt.xlabel("Distance Covered (km)")
    plt.title("Top 10 Players by Distance Covered (Game 1)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "top10_distance_covered.png", dpi=150)
    plt.close()

    # 2. Player Heatmaps (top Home player & top Away player)
    top_home_player = home_dist.iloc[0]["Player"]
    top_away_player = away_dist.iloc[0]["Player"]
    plot_player_heatmap(home_df, top_home_player, OUT_DIR / f"heatmap_{top_home_player}.png")
    plot_player_heatmap(away_df, top_away_player, OUT_DIR / f"heatmap_{top_away_player}.png")

    # 3. Events Statistics
    event_counts = events_df.groupby(["Team", "Type"]).size().unstack(fill_value=0)
    event_counts.to_csv(OUT_DIR / "game1_events_by_team.csv")

    key_events = [c for c in ["PASS", "SHOT", "RECOVERY", "CHALLENGE", "BALL LOST", "SET PIECE"] if c in event_counts.columns]
    ax = event_counts[key_events].T.plot(kind="bar", figsize=(9, 5), color=["#ff7f0e", "#1f77b4"])
    ax.set_title("Game 1 Key Match Events by Team")
    ax.set_ylabel("Count")
    ax.set_xlabel("Event Type")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "game1_events_comparison.png", dpi=150)
    plt.close()

    summary = {
        "top_distance_player": top10.iloc[0].to_dict(),
        "total_events": int(len(events_df)),
        "passes_total": int((events_df["Type"] == "PASS").sum()),
        "shots_total": int((events_df["Type"] == "SHOT").sum()),
        "heatmaps_generated": [f"heatmap_{top_home_player}.png", f"heatmap_{top_away_player}.png"],
    }
    (OUT_DIR / "statistics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Stats] Saved all statistics CSVs & plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
