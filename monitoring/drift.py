import pandas as pd


def detect_drift(old_data_path, new_data_path):

    old_data = pd.read_csv(old_data_path)
    new_data = pd.read_csv(new_data_path)

    old_mean = old_data["toxic"].mean()
    new_mean = new_data["toxic"].mean()

    drift = abs(old_mean - new_mean)

    print("Drift score:", drift)

    if drift > 0.1:
        print("⚠️ Data drift detected!")
    else:
        print("✅ No drift detected")