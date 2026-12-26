"""Final model of the report: audit + leaf (55) and scene (152) features + linear SVM.

Usage: python train.py "C:/path/to/DATASET"
The folder must contain: Black rot, esca, healthy, leaf blight
"""
import sys, os, re, glob, collections
import numpy as np, joblib
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from gvlid_test import CLS, work

HERE = os.path.dirname(os.path.abspath(__file__))

def new_model():
    return make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1, class_weight="balanced"))

def clean(md5, H, y):
    """Keep one image per duplicate group, drop groups that carry two labels."""
    par = list(range(len(y)))
    def find(a):
        while par[a] != a: a = par[a]
        return a
    first = {}
    for i, m in enumerate(md5): par[find(i)] = find(first.setdefault(m, i))
    D = H @ (1 - H).T + (1 - H) @ H.T                       # Hamming distance of dHashes
    for a, b in zip(*np.where(np.triu(D <= 30, 1))): par[find(a)] = find(b)
    G = collections.defaultdict(list)
    for i in range(len(y)): G[find(i)].append(i)
    return np.array(sorted(v[0] for v in G.values() if len(set(y[v])) == 1))

def main(root):
    P, y = [], []
    for k, c in enumerate(CLS):
        fs = sorted(p for p in glob.glob(os.path.join(glob.escape(root), c, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
        if not fs: sys.exit(f"No images found in: {os.path.join(root, c)}")
        P += fs; y += [k] * len(fs)
    y = np.array(y); print(len(P), "images, extracting features (takes a few minutes)...", flush=True)
    with ProcessPoolExecutor() as ex: r = list(ex.map(work, P, chunksize=16))
    keep = clean([q[0] for q in r], np.array([q[1] for q in r]).astype(np.float32), y)
    X = np.array([np.r_[q[2], q[3]] for q in r])[keep]; Y = y[keep]
    print("after cleaning:", len(Y), dict(zip(CLS, np.bincount(Y).tolist())))
    # blocks of 10 consecutive photographs stay in one fold
    num = [int((re.findall(r"\d+", os.path.basename(P[i])) or [0])[-1]) for i in keep]
    g = np.zeros(len(Y), int); c = collections.Counter()
    for i in sorted(range(len(Y)), key=lambda i: (Y[i], num[i])): g[i] = Y[i] * 10000 + c[Y[i]] // 10; c[Y[i]] += 1
    S, cm = [], np.zeros((4, 4))
    for seed in range(5):
        p = np.zeros_like(Y)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, Y, g): p[te] = new_model().fit(X[tr], Y[tr]).predict(X[te])
        S.append([accuracy_score(Y, p), balanced_accuracy_score(Y, p), f1_score(Y, p, average="macro")]); cm += confusion_matrix(Y, p) / 5
    print("accuracy %.1f | balanced accuracy %.1f | macro F1 %.1f" % tuple(np.mean(S, 0) * 100))
    print("confusion matrix, rows = true:", CLS); print(cm.round(1))
    joblib.dump(new_model().fit(X, Y), os.path.join(HERE, "model.joblib")); print("saved model.joblib")

if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    main(sys.argv[1])
