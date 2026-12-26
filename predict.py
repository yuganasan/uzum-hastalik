"""Predict the disease in one or more photographs.

Usage: python predict.py examples/esca.jpg [more images...]
"""
import sys, os
import numpy as np, cv2, joblib
from uzum_v2 import from_image
from gvlid_test import CLS, field

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    m = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib"))
    for p in sys.argv[1:]:
        data = np.fromfile(p, np.uint8) if os.path.isfile(p) else np.array([], np.uint8)   # works with Turkish characters in paths
        i = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if i is None: print(f"{p}: could not be read"); continue
        i = cv2.resize(i, (256, 256), interpolation=cv2.INTER_AREA)
        print(f"{p}: {CLS[m.predict([np.r_[from_image(i)[0], field(i)]])[0]]}")
