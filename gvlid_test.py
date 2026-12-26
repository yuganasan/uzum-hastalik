"""GVLiD: ham ve temizlenmiş veride adil karşılaştırma. python gvlid_test.py <DATASET klasörü>"""
import sys, os, re, glob, hashlib, collections, csv
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from skimage.feature import local_binary_pattern
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from uzum_v2 import from_image
CLS = ["Black rot", "esca", "healthy", "leaf blight"]

def field(img):
    """Arazi fotoğrafı: tek yaprak yok, o yüzden tüm görüntü + ızgara üzerinden renk/doku."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv); f = []
    h = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel(); f += list(np.sqrt(h / h.sum()))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB); f += list(lab.reshape(-1, 3).mean(0)) + list(lab.reshape(-1, 3).std(0))
    red = (((H < 12) | (H > 165)) & (S > 80) & (V > 40)).astype(np.uint8)      # kızıl-kahve nekroz
    yel = ((H >= 18) & (H < 32) & (S > 70) & (V > 60)).astype(np.uint8)        # sararma
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bh = (cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 25).astype(np.uint8)  # küçük koyu nokta
    for m in (red, yel, bh):
        n, _, st, _ = cv2.connectedComponentsWithStats(m); a = st[1:, 4]; a = a[a > 6]
        cell = cv2.resize(m.astype(np.float32), (4, 4), interpolation=cv2.INTER_AREA).ravel()
        f += [m.mean(), np.log1p(len(a)), np.log1p(a.mean() if len(a) else 0), np.log1p(a.max() if len(a) else 0), cell.max(), cell.std()]
    for P, R in ((8, 1), (16, 3)):
        for ch in (g, lab[..., 1]):
            l = np.histogram(local_binary_pattern(ch, P, R, "uniform"), P + 2, (0, P + 2))[0]; f += list(np.sqrt(l / l.sum()))
    return np.array(f)

def dhash(i):
    s = cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return (s[:, 1:] > s[:, :-1]).ravel()

def work(p):
    i = cv2.imread(p); md = hashlib.md5(i.tobytes()).hexdigest()
    i = cv2.resize(i, (256, 256), interpolation=cv2.INTER_AREA)
    a, bg = from_image(i); return md, dhash(i), a, field(i), bg

if __name__ == "__main__":
    P, y = [], []
    for k, c in enumerate(CLS):
        fs = sorted(p for p in glob.glob(os.path.join(sys.argv[1], c, "*")) if p.lower().endswith((".jpg", ".png"))); P += fs; y += [k] * len(fs)
    y = np.array(y)
    with ProcessPoolExecutor() as ex: r = list(ex.map(work, P, chunksize=16))
    md = [q[0] for q in r]; H = np.array([q[1] for q in r]).astype(np.float32)
    X2, X3, BG = (np.array([q[k] for q in r]) for k in (2, 3, 4))
    # kopya grupları (birebir + neredeyse aynı)
    par = list(range(len(P)))
    def find(a):
        while par[a] != a: a = par[a]
        return a
    first = {}
    for i, m in enumerate(md): par[find(i)] = find(first.setdefault(m, i))
    D = H @ (1 - H).T + (1 - H) @ H.T
    for a, b in zip(*np.where(np.triu(D <= 30, 1))): par[find(a)] = find(b)
    G = collections.defaultdict(list)
    for i in range(len(P)): G[find(i)].append(i)
    keep = np.array(sorted(v[0] for v in G.values() if len(set(y[v])) == 1))
    out = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(out, "gvlid_kopya_listesi.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(["grup", "durum", "sinif", "dosya"])
        for n, v in enumerate(q for q in G.values() if len(q) > 1):
            for i in v: w.writerow([n + 1, "celisen etiket" if len(set(y[v])) > 1 else "kopya", CLS[y[i]], os.path.basename(P[i])])
    print("ham", len(P), np.bincount(y), "| grup", len(G), "| çelişen", sum(len(set(y[v])) > 1 for v in G.values()), "| temiz", len(keep), np.bincount(y[keep]))
    # ardışık kareler (aynı yaprağın serisi) aynı fold'a
    num = [int((re.findall(r"\d+", os.path.basename(p)) or [0])[-1]) for p in P]
    order = np.array(sorted(keep, key=lambda i: (y[i], num[i]))); blk = np.empty(len(P), int); c = collections.Counter()
    for i in order: blk[i] = y[i] * 10000 + c[y[i]] // 10; c[y[i]] += 1
    svm = lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced"))
    def show(t, yy, p): print("%-42s doğruluk %.3f | dengeli %.3f | makro F1 %.3f" % (t, accuracy_score(yy, p), balanced_accuracy_score(yy, p), f1_score(yy, p, average="macro")))
    sk, sg = StratifiedKFold(5, shuffle=True, random_state=0), StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for t, X in (("v2 (tek yaprak)", X2), ("arazi öznitelikleri", X3), ("sadece köşe pikselleri", BG)):
        show("HAM, rastgele: " + t, y, cross_val_predict(svm(), X, y, cv=sk))
    yk = y[keep]
    print("hep çoğunluk sınıfı: %.3f" % (np.bincount(yk).max() / len(yk)))
    for t, X in (("v2 (tek yaprak)", X2), ("arazi öznitelikleri", X3), ("sadece köşe pikselleri", BG)):
        p = cross_val_predict(svm(), X[keep], yk, cv=sg, groups=blk[keep]); show("TEMİZ, gruplu: " + t, yk, p)
        if X is X3: print(CLS); print(confusion_matrix(yk, p))
