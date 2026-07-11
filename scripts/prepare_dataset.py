import os
import numpy as np
import pandas as pd


def load_resample(path, col, freq):
    """Loads a single appliance data file, resamples it to the specified frequency, fills missing values and clips negative values."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["ts", col], usecols=[0, 1], dtype={"ts": np.float64, col: np.float32})
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    df = df.set_index("ts")
    df[col] = df[col].clip(lower=0.0)
    return df.resample(freq).mean().ffill(limit=3)


def run_pipeline(config):
    """Runs the main pipeline to load, resample, clean, and preprocess the dataset."""
    np.random.seed(config["SEED"])

    data_dir = config["DATA_DIR"]
    appliances = config["TARGET_APPLIANCES"]
    freq = config["RESAMPLE_FREQ"]

    # Map appliances to their channel files
    labels_df = pd.read_csv(os.path.join(data_dir, "labels.dat"), sep=r"\s+", header=None, names=["channel", "appliance"],)
    app_files = {}
    print("Scanning labels.dat for target appliances...")
    for app in appliances:
        channel = labels_df.loc[labels_df["appliance"] == app, "channel"].values[0]
        app_files[app] = f"channel_{channel}.dat"
        print(f"  {app:<20} -> channel_{channel}.dat")

    # Load and resample mains power
    print("\nLoading and resampling channels...")
    combined = load_resample(os.path.join(data_dir, "channel_1.dat"), "mains_power", freq)
    print(f"  mains               : {combined.index.min()} -> {combined.index.max()} | {len(combined):,} rows")

    # Load and resample target appliances
    app_frames = []
    for app, filename in app_files.items():
        frame = load_resample(os.path.join(data_dir, filename), f"{app}_power", freq)
        print(f"  {app:<20}: {frame.index.min()} -> {frame.index.max()} | {len(frame):,} rows")
        app_frames.append(frame)

    combined = combined.join(app_frames, how="outer")

    # Align all appliance series
    app_cols = [f"{app}_power" for app in appliances]
    combined[app_cols] = (combined[app_cols].interpolate(method="linear", limit=10, limit_direction="forward").clip(lower=0.0).fillna(0.0))
    combined.dropna(subset=["mains_power"], inplace=True)
    print(f"Rows after merge: {len(combined):,}")

    # Apply standby thresholds
    print("\nApplying standby thresholds...")
    for app in appliances:
        col = f"{app}_power"
        threshold = config["STANDBY_THRESHOLDS"].get(app, 10.0)
        n_zeroed = (combined[col] < threshold).sum()
        combined.loc[combined[col] < threshold, col] = 0.0
        print(f"  {app:<20} zeroed {n_zeroed:>7,} rows below {threshold} W")

    # Save as pickle file
    output_file = config["OUTPUT_FILE"]
    combined.reset_index().to_pickle(output_file)
    print(f"\nExported cleaned chronological data: {output_file}")
    print(f"Shape: {combined.shape}")


if __name__ == "__main__":
    PIPELINE_CONFIG = {
        "SEED": 42,
        "DATA_DIR": "./house_2",
        "TARGET_APPLIANCES": ["kettle", "microwave", "washing_machine", "dish_washer"],
        "RESAMPLE_FREQ": "6s",
        "OUTPUT_FILE": "./house2_df.pkl",
        "STANDBY_THRESHOLDS": {"kettle": 200.0, "microwave": 10.0, "washing_machine": 15.0, "dish_washer": 10.0,},
    }

    run_pipeline(PIPELINE_CONFIG)