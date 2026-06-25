# ============================================================
# FILE 2 : USER INPUT PREDICTION SYSTEM (FINAL ORDER FIXED)
# ============================================================

import pickle
import os

import numpy as np
import pandas as pd

# Module-level cache
_MODEL = None
_MODEL_PATH = 'rainfall_model.pkl'


def _load_model():
    global _MODEL
    if _MODEL is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(f"Model not found: {_MODEL_PATH}")
        with open(_MODEL_PATH, 'rb') as f:
            _MODEL = pickle.load(f)
    return _MODEL


def predict_from_features(features):
    """Predict rainfall from features.

    Accepts either:
      - dict with keys matching feature names, or
      - list/iterable of 8 values in UI order:
        [DOY, ALLSKY_SFC_SW_DWN, T2MDEW, T2M_MIN, RH2M, QV2M, WS2M, GWETTOP]

    Returns a non-negative float prediction.
    """
    # model internal order used during training
    model_order = ['RH2M', 'GWETTOP', 'QV2M', 'ALLSKY_SFC_SW_DWN', 'T2MDEW', 'T2M_MIN', 'DOY', 'WS2M']

    if isinstance(features, dict):
        arr = [float(features.get(k, 0)) for k in model_order]
    else:
        # assume iterable/list in UI order
        ui_order = ['DOY', 'ALLSKY_SFC_SW_DWN', 'T2MDEW', 'T2M_MIN', 'RH2M', 'QV2M', 'WS2M', 'GWETTOP']
        arr_list = list(features)
        if len(arr_list) != len(ui_order):
            raise ValueError(f"Expected {len(ui_order)} features in list form, got {len(arr_list)}")
        # map ui_order -> dict then to model_order
        feature_dict = {k: arr_list[i] for i, k in enumerate(ui_order)}
        arr = [float(feature_dict.get(k, 0)) for k in model_order]

    model = _load_model()
    feature_names = ['RH2M', 'GWETTOP', 'QV2M', 'ALLSKY_SFC_SW_DWN', 'T2MDEW', 'T2M_MIN', 'DOY', 'WS2M']
    X = pd.DataFrame([arr], columns=feature_names)
    pred = model.predict(X)[0]
    return float(max(pred, 0))


def _cli():
    print("🌧️ Rainfall Prediction System")
    print("Enter Input Values (Dataset/UI Order):\n")

    try:
        DOY = int(input("DOY (1–365): ") or 0)
        ALLSKY_SFC_SW_DWN = float(input("ALLSKY_SFC_SW_DWN: ") or 0)
        T2MDEW = float(input("T2MDEW: ") or 0)
        T2M_MIN = float(input("T2M_MIN: ") or 0)
        RH2M = float(input("RH2M: ") or 0)
        QV2M = float(input("QV2M: ") or 0)
        WS2M = float(input("WS2M: ") or 0)
        GWETTOP = float(input("GWETTOP: ") or 0)

        ui_list = [DOY, ALLSKY_SFC_SW_DWN, T2MDEW, T2M_MIN, RH2M, QV2M, WS2M, GWETTOP]
        prediction = predict_from_features(ui_list)
        print("\n🌧️ Predicted Rainfall:", round(prediction, 2), "mm")

    except ValueError:
        print("\n❌ Invalid input! Please enter numeric values only.")
    except FileNotFoundError as e:
        print("\n❌ Error:", str(e))
    except Exception as e:
        print("\n❌ Error:", str(e))


if __name__ == '__main__':
    _cli()