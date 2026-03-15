import argparse
import hashlib
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import signal

NUM_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][+-]?\d+|[+-]\d+)?")
DATE_RE = "%d-%b-%y %H:%M:%S"

ZONE_LIMITS = {
    "normal_max": 1.8,
    "watch_max": 4.5,
    "alert_max": 7.1,
}

HP_CUTOFF_HZ = 5.0

ISO_COLUMNS = {
    "Groups 2&4\nRigid": [1.4, 2.8, 7.1],
    "Groups 2&4\nFlexible": [1.4, 2.3, 4.5],
    "Groups 1&3\nRigid": [2.3, 4.5, 7.1],
    "Groups 1&3\nFlexible": [2.8, 7.1, 11.0],
}

ZONE_COLORS = {
    "green": "#18a558",
    "yellow": "#ffe600",
    "orange": "#f28c28",
    "red": "#e31b23",
}


# -------------------------
# Helpers
# -------------------------
def normalize_num_token(token: str) -> float:
    token = token.strip()
    if token.startswith("-."):
        token = "-0" + token[1:]
    elif token.startswith("+."):
        token = "+0" + token[1:]
    elif token.startswith("."):
        token = "0" + token

    if "e" not in token.lower():
        m = re.match(r"^([+-]?(?:\d+\.\d*|\.\d+|\d+))([+-]\d+)$", token)
        if m:
            token = f"{m.group(1)}e{m.group(2)}"

    return float(token)


def extract_speed_rpm_from_filename(filename: str) -> float:
    m = re.search(r"_(\d{3,5})(?:__|_)", filename)
    return int(m.group(1)) if m else np.nan


def normalize_equipment_name(name: str) -> str:
    if pd.isna(name):
        return name
    name = re.sub(r"\s+", " ", str(name)).strip()

    replacements = {
        "(CHPP) Cooling Pump for OAH-02": "Cooling Pump for OAH-02",
        "(CHPP) Cooling Pump for ECH-02": "Cooling Pump for ECH-02",
        "(CHPP) Motor Compressor CH-06_A": "Motor Compressor CH-06_A",
        "Motor Compressor OAH-06_A": "Motor Compressor OAH-06_A",
        "Cooling Pump for OAH-02": "Cooling Pump for OAH-02",
        "Jockey Pump": "Jockey Pump",
    }
    return replacements.get(name, name)


def normalize_meas_point(name: str) -> str:
    if pd.isna(name):
        return name
    name = re.sub(r"\s+", " ", str(name)).strip()
    replacements = {
        "CH-06-A -NAA --> Motor Outboard Axials": "CH-06-A -NAA --> Motor Outboard Axial",
    }
    return replacements.get(name, name)


def measurement_code(meas_point: str) -> str:
    if pd.isna(meas_point):
        return "unknown"
    candidates = re.findall(r"\b([A-Z]\d[A-Z]|[A-Z]{3})\b", str(meas_point))
    return candidates[-1] if candidates else "unknown"


def normalize_name_for_grouping(name: str) -> str:
    if pd.isna(name):
        return name

    name = normalize_equipment_name(name)

    if "Motor Compressor" in name and "CH-06" in name:
        return "Motor Compressor CH-06"
    return name


def waveform_signature(df: pd.DataFrame) -> str:
    arr = np.round(df[["time_ms", "acc_g"]].to_numpy(dtype=float), 6)
    digest = hashlib.sha1(arr.tobytes()).hexdigest()
    return digest[:16]


def classify_condition(vel_rms_mm_s: float) -> str:
    if pd.isna(vel_rms_mm_s):
        return "unknown"
    if vel_rms_mm_s < ZONE_LIMITS["normal_max"]:
        return "normal"
    if vel_rms_mm_s < ZONE_LIMITS["watch_max"]:
        return "watch"
    if vel_rms_mm_s < ZONE_LIMITS["alert_max"]:
        return "alert"
    return "danger"


def infer_iso_machine_class(equipment_name: str) -> str:
    name = str(equipment_name).lower()
    if "pump" in name:
        return "Groups 2&4\nRigid"
    if "compressor" in name:
        return "Groups 1&3\nRigid"
    return "Groups 2&4\nRigid"

def parse_block(lines: list[str], file_name: str, block_idx: int) -> dict | None:
    equipment = None
    meas_point = None
    date_text = None
    amp_unit = None

    found_columns = False
    reading_data = False
    data_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("Equipment:") and equipment is None:
            equipment = stripped.split("Equipment:", 1)[1].strip()
            continue

        if stripped.startswith("Meas. Point:") and meas_point is None:
            meas_point = stripped.split("Meas. Point:", 1)[1].strip()
            continue

        if "Date/Time:" in stripped and "Amplitude:" in stripped and date_text is None:
            left, right = stripped.split("Amplitude:", 1)
            date_text = left.split("Date/Time:", 1)[1].strip()
            amp_unit = right.strip()
            continue

        if "Time" in line and "Amplitude" in line:
            found_columns = True
            continue

        if found_columns and stripped and set(stripped) <= {"-", " "}:
            reading_data = True
            continue

        if reading_data:
            if stripped.startswith("Equipment:"):
                break
            data_lines.append(line)

    pairs = []
    for line in data_lines:
        tokens = NUM_RE.findall(line)
        if len(tokens) < 2:
            continue

        values = []
        for tok in tokens:
            try:
                values.append(normalize_num_token(tok))
            except ValueError:
                pass

        if len(values) % 2 != 0:
            values = values[:-1]

        for i in range(0, len(values), 2):
            pairs.append((values[i], values[i + 1]))

    if not pairs:
        return None

    waveform = (
        pd.DataFrame(pairs, columns=["time_ms", "acc_g"])
        .drop_duplicates(subset=["time_ms"])
        .sort_values("time_ms")
        .reset_index(drop=True)
    )

    timestamp = pd.to_datetime(date_text, format=DATE_RE, errors="coerce")

    return {
        "source_file": file_name,
        "block_idx": block_idx,
        "equipment_raw": equipment if equipment else Path(file_name).stem,
        "meas_point_raw": meas_point if meas_point else "unknown",
        "timestamp": timestamp,
        "amp_unit": amp_unit if amp_unit else "unknown",
        "speed_rpm_from_filename": extract_speed_rpm_from_filename(file_name),
        "waveform": waveform,
        "waveform_signature": waveform_signature(waveform),
    }


def parse_waveform_file(file_path: Path) -> list[dict]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    start_idx = [i for i, line in enumerate(lines) if "Equipment:" in line]
    if not start_idx:
        return []

    start_idx.append(len(lines))
    records = []

    for block_idx in range(len(start_idx) - 1):
        block_lines = lines[start_idx[block_idx]: start_idx[block_idx + 1]]
        record = parse_block(block_lines, file_path.name, block_idx + 1)
        if record is not None:
            records.append(record)

    return records


def deduplicate_records(records: list[dict]) -> list[dict]:
    seen = set()
    unique_records = []

    for rec in records:
        key = (
            normalize_meas_point(rec["meas_point_raw"]),
            rec["timestamp"],
            rec["waveform_signature"],
        )
        if key in seen:
            continue
        seen.add(key)
        unique_records.append(rec)

    return unique_records

def estimate_sampling_rate_hz(time_ms: np.ndarray) -> float:
    diffs = np.diff(time_ms)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return np.nan
    dt_s = np.median(diffs) / 1000.0
    return 1.0 / dt_s if dt_s > 0 else np.nan


def dominant_frequency_hz(acc_g: np.ndarray, fs_hz: float) -> float:
    if len(acc_g) < 8 or pd.isna(fs_hz) or fs_hz <= 0:
        return np.nan
    nperseg = min(1024, len(acc_g))
    freqs, psd = signal.welch(acc_g, fs=fs_hz, nperseg=nperseg)
    if len(freqs) < 2:
        return np.nan
    idx = np.argmax(psd[1:]) + 1
    return float(freqs[idx])


def acceleration_to_velocity_rms_mm_s(
    acc_g: np.ndarray,
    fs_hz: float,
    hp_cutoff_hz: float = HP_CUTOFF_HZ,
) -> float:

    if len(acc_g) < 8 or pd.isna(fs_hz) or fs_hz <= 0:
        return np.nan

    acc_ms2 = signal.detrend(acc_g) * 9.80665
    n = len(acc_ms2)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    A = np.fft.rfft(acc_ms2)

    V = np.zeros_like(A, dtype=np.complex128)
    valid = freqs >= hp_cutoff_hz
    V[valid] = A[valid] / (1j * 2 * np.pi * freqs[valid])

    vel_ms = np.fft.irfft(V, n=n)
    return float(np.sqrt(np.mean(vel_ms**2)) * 1000.0)


def summarize_record(record: dict) -> dict:
    df = record["waveform"]
    time_ms = df["time_ms"].to_numpy(dtype=float)
    acc_g = df["acc_g"].to_numpy(dtype=float)

    fs_hz = estimate_sampling_rate_hz(time_ms)
    rms_g = float(np.sqrt(np.mean(acc_g**2)))
    peak_g = float(np.max(np.abs(acc_g)))
    p2p_g = float(np.max(acc_g) - np.min(acc_g))
    crest_factor = float(peak_g / rms_g) if rms_g > 0 else np.nan
    dom_freq_hz = dominant_frequency_hz(acc_g, fs_hz)
    vel_rms_mm_s = acceleration_to_velocity_rms_mm_s(acc_g, fs_hz)

    equipment = normalize_equipment_name(record["equipment_raw"])
    meas_point = normalize_meas_point(record["meas_point_raw"])

    return {
        "source_file": record["source_file"],
        "block_idx": record["block_idx"],
        "equipment": equipment,
        "equipment_group": normalize_name_for_grouping(equipment),
        "meas_point": meas_point,
        "measurement_code": measurement_code(meas_point),
        "timestamp": record["timestamp"],
        "amp_unit": record["amp_unit"],
        "speed_rpm_from_filename": record["speed_rpm_from_filename"],
        "waveform_signature": record["waveform_signature"],
        "n_samples": int(len(df)),
        "duration_ms": float(time_ms.max() - time_ms.min()) if len(df) else np.nan,
        "fs_hz": float(fs_hz) if not pd.isna(fs_hz) else np.nan,
        "rms_g": rms_g,
        "peak_g": peak_g,
        "p2p_g": p2p_g,
        "crest_factor": crest_factor,
        "dominant_freq_hz": dom_freq_hz,
        "velocity_rms_mm_s": vel_rms_mm_s,
        "condition": classify_condition(vel_rms_mm_s),
        "iso_machine_class": infer_iso_machine_class(equipment),
    }

def minmax_scale(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    if s.isna().all():
        return pd.Series(np.nan, index=s.index)
    s_min = s.min()
    s_max = s.max()
    if s_max == s_min:
        return pd.Series(50.0, index=s.index)
    return 100.0 * (s - s_min) / (s_max - s_min)


def add_risk_score(summary_df: pd.DataFrame) -> pd.DataFrame:
    df = summary_df.copy()
    vel_score = minmax_scale(df["velocity_rms_mm_s"])
    rms_score = minmax_scale(df["rms_g"])
    crest_score = minmax_scale(df["crest_factor"])
    df["risk_score"] = (0.60 * vel_score) + (0.25 * rms_score) + (0.15 * crest_score)
    return df.sort_values(["risk_score", "velocity_rms_mm_s"], ascending=[False, False]).reset_index(drop=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def draw_iso_column(ax, x_left, width, thresholds, title):
    ab, bc, cd = thresholds
    y_max = 11.0

    ax.add_patch(Rectangle((x_left, 0.0), width, ab, facecolor=ZONE_COLORS["green"], edgecolor="black", lw=1))
    ax.add_patch(Rectangle((x_left, ab), width, bc - ab, facecolor=ZONE_COLORS["yellow"], edgecolor="black", lw=1))
    ax.add_patch(Rectangle((x_left, bc), width, cd - bc, facecolor=ZONE_COLORS["orange"], edgecolor="black", lw=1))
    if cd < y_max:
        ax.add_patch(Rectangle((x_left, cd), width, y_max - cd, facecolor=ZONE_COLORS["red"], edgecolor="black", lw=1))

    ax.plot([x_left, x_left], [0, y_max], color="black", lw=1)
    ax.plot([x_left + width, x_left + width], [0, y_max], color="black", lw=1)
    ax.text(x_left + width / 2, -0.65, title, ha="center", va="top", fontsize=10)


def plot_risk_bar(summary_df: pd.DataFrame, out_dir: Path | None = None, show: bool = True):
    plot_df = summary_df.copy()
    plot_df["label"] = (
        plot_df["equipment_group"]
        + "\n"
        + plot_df["measurement_code"]
        + "\n"
        + plot_df["timestamp"].dt.strftime("%Y-%m-%d")
    )

    plt.figure(figsize=(14, 6))
    plt.bar(plot_df["label"], plot_df["risk_score"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Risk Score")
    plt.title("Predictive Maintenance Risk Ranking")
    plt.tight_layout()

    if out_dir is not None:
        ensure_dir(out_dir)
        plt.savefig(out_dir / "risk_ranking.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def plot_velocity_trend(summary_df: pd.DataFrame, out_dir: Path | None = None, show: bool = True):
    plot_df = summary_df.dropna(subset=["timestamp"]).sort_values("timestamp")

    for (equipment, meas_point), group in plot_df.groupby(["equipment_group", "meas_point"]):
        if len(group) < 2:
            continue

        plt.figure(figsize=(8, 4))
        plt.plot(group["timestamp"], group["velocity_rms_mm_s"], marker="o")
        plt.title(f"Velocity RMS Trend\n{equipment} | {meas_point}")
        plt.xlabel("Date")
        plt.ylabel("Velocity RMS (mm/s)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if out_dir is not None:
            ensure_dir(out_dir)
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"trend_{equipment}_{meas_point}")
            plt.savefig(out_dir / f"{safe_name}.png", dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close()


def plot_iso10816_chart(summary_df: pd.DataFrame, out_dir: Path | None = None, show: bool = True, latest_only: bool = False):
    plot_df = summary_df.copy()
    plot_df = plot_df.dropna(subset=["velocity_rms_mm_s", "timestamp"])

    if latest_only:
        plot_df = plot_df.sort_values("timestamp").groupby(["equipment_group", "meas_point"], as_index=False).tail(1)

    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(11, 7))
    col_names = list(ISO_COLUMNS.keys())
    col_width = 1.2
    x_positions = np.arange(len(col_names)) * col_width

    for i, col_name in enumerate(col_names):
        draw_iso_column(ax=ax, x_left=x_positions[i], width=col_width, thresholds=ISO_COLUMNS[col_name], title=col_name)

    y_ticks = [0.0, 0.7, 1.4, 2.3, 2.8, 3.5, 4.5, 7.1, 11.0]
    for y in y_ticks:
        ax.axhline(y, color="gray", lw=0.6, alpha=0.4, zorder=0)

    rng = np.random.default_rng(42)

    for _, row in plot_df.iterrows():
        vel = row["velocity_rms_mm_s"]
        ts = row["timestamp"]
        col_name = row["iso_machine_class"]

        if pd.isna(vel) or col_name not in col_names:
            continue

        col_idx = col_names.index(col_name)
        x_center = x_positions[col_idx] + col_width / 2
        x_plot = x_center + rng.uniform(-0.18, 0.18)

        ax.scatter(x_plot, vel, s=100, color="black", zorder=5)

        label = f"{row['equipment_group']}\n{row['measurement_code']}\n{ts.strftime('%Y-%m-%d')}\n{vel:.2f} mm/s"
        ax.text(
            x_plot + 0.05,
            vel + 0.15,
            label,
            fontsize=8,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.9),
        )

    ax.text(1.8, 0.35, "NEWLY COMMISSIONED / GOOD", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(1.8, 1.9, "UNRESTRICTED OPERATION", ha="center", va="center", fontsize=10, weight="bold")
    ax.text(1.8, 5.5, "RESTRICTED OPERATION", ha="center", va="center", fontsize=10, weight="bold", color="white")
    ax.text(1.8, 9.0, "DAMAGE OCCURS", ha="center", va="center", fontsize=10, weight="bold", color="white")

    ax.set_ylim(0, 11.2)
    ax.set_xlim(-0.2, x_positions[-1] + col_width + 0.2)
    ax.set_xticks([])
    ax.set_yticks(y_ticks)
    ax.set_ylabel("Velocity RMS (mm/s)")
    ax.set_title("ISO 10816-3 Vibration Severity Chart with Machine Condition", fontsize=14, weight="bold")

    plt.tight_layout()
    if out_dir is not None:
        ensure_dir(out_dir)
        suffix = "latest" if latest_only else "all"
        plt.savefig(out_dir / f"iso10816_chart_{suffix}.png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()

def build_summary(data_dir: Path, pattern: str, keep_duplicates: bool = False) -> pd.DataFrame:
    txt_files = sorted(data_dir.glob(pattern))
    if not txt_files:
        raise FileNotFoundError(f"ไม่พบไฟล์ {pattern} ใน {data_dir.resolve()}")

    all_records = []
    for file_path in txt_files:
        all_records.extend(parse_waveform_file(file_path))

    if not all_records:
        raise RuntimeError("อ่าน waveform ไม่สำเร็จ")

    if not keep_duplicates:
        all_records = deduplicate_records(all_records)

    summary_rows = [summarize_record(rec) for rec in all_records]
    summary_df = pd.DataFrame(summary_rows)

    summary_df = add_risk_score(summary_df)

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Predictive Maintenance from vibration waveform")
    parser.add_argument("--data-dir", type=str, default="data", help="โฟลเดอร์ที่เก็บไฟล์ .txt")
    parser.add_argument("--pattern", type=str, default="*.txt", help="pattern ของไฟล์ เช่น A_*.txt")
    parser.add_argument("--output", type=str, default="predictive_maintenance_summary.csv", help="ไฟล์ CSV ผลลัพธ์")
    parser.add_argument("--plots-dir", type=str, default="plots", help="โฟลเดอร์สำหรับบันทึกรูป")
    parser.add_argument("--save-plots", action="store_true", help="บันทึกกราฟเป็นไฟล์ PNG")
    parser.add_argument("--show-plots", action="store_true", help="แสดงกราฟบนหน้าจอ")
    parser.add_argument("--keep-duplicates", action="store_true", help="เก็บ duplicate block ไว้ ไม่ลบออก")
    parser.add_argument("--latest-only-iso", action="store_true", help="วาดกราฟ ISO เฉพาะข้อมูลล่าสุดของแต่ละกลุ่ม")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    plots_dir = Path(args.plots_dir) if args.save_plots else None

    summary_df = build_summary(data_dir=data_dir, pattern=args.pattern, keep_duplicates=args.keep_duplicates)

    display_cols = [
        "equipment",
        "equipment_group",
        "meas_point",
        "measurement_code",
        "timestamp",
        "speed_rpm_from_filename",
        "rms_g",
        "peak_g",
        "crest_factor",
        "dominant_freq_hz",
        "velocity_rms_mm_s",
        "condition",
        "risk_score",
        "source_file",
        "block_idx",
    ]

    print("\n===== SUMMARY =====")
    print(summary_df[display_cols].to_string(index=False))

    out_csv = Path(args.output)
    if not out_csv.is_absolute():
        out_csv = data_dir / out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    print(f"\nบันทึกผลลัพธ์แล้ว: {out_csv}")

    if not summary_df.empty:
        top1 = summary_df.iloc[0]
        print("\n===== TOP PRIORITY =====")
        print(f"Equipment       : {top1['equipment_group']}")
        print(f"Measurement Pt. : {top1['meas_point']}")
        print(f"Date            : {top1['timestamp']}")
        print(f"Velocity RMS    : {top1['velocity_rms_mm_s']:.3f} mm/s")
        print(f"Condition       : {top1['condition']}")
        print(f"Risk Score      : {top1['risk_score']:.2f}")

    plot_risk_bar(summary_df, out_dir=plots_dir, show=args.show_plots)
    plot_velocity_trend(summary_df, out_dir=plots_dir, show=args.show_plots)
    plot_iso10816_chart(summary_df, out_dir=plots_dir, show=args.show_plots, latest_only=args.latest_only_iso)


if __name__ == "__main__":
    main()