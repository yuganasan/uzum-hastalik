"""Üzüm yaprağı hastalık tespiti - klasik görüntü işleme + SVM - sürüm 2 (EEM463)
Kullanım: python uzum_v2.py <veri_klasoru>   (her sınıf ayrı alt klasörde)
"""
import sys, os, glob, time, re, zlib
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def segment(img):
    """Yaprak maskesi: LAB b* kanalı + Otsu (gölge ve gri zemin nötr kaldığı için elenir).
    Lezyon maskesi: yaprağın içinde yeşil olmayan bölge (kenar şeridi hariç)."""
    el = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    b = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 2], (5, 5), 0)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(9)), cv2.MORPH_OPEN, el(5))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf = np.zeros_like(m)
    if cs: cv2.drawContours(leaf, [max(cs, key=cv2.contourArea)], -1, 255, -1)
    hsv = cv2.cvtColor(cv2.medianBlur(img, 5), cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 25, 25), (100, 255, 255))
    glare = cv2.inRange(hsv, (0, 0, 150), (180, 60, 255))      # parlama lezyon değildir
    bad = cv2.bitwise_not(cv2.bitwise_or(green, glare))
    lesion = cv2.morphologyEx(cv2.bitwise_and(cv2.erode(leaf, el(7)), bad), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return leaf, lesion

def features(path):
    return from_image(cv2.resize(cv2.imread(path), (256, 256)))

def from_image(img):
    leaf, lesion = segment(img); L = leaf > 0; S = lesion > 0
    if L.sum() < 500: L[:] = True
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    f = []
    for im in (hsv, lab):                                   # renk istatistikleri
        for c in range(3): f += [im[..., c][L].mean(), im[..., c][L].std()]
    h = np.histogram(hsv[..., 0][L], 18, (0, 180))[0]; f += list(h / h.sum())
    n, _, st, _ = cv2.connectedComponentsWithStats(lesion)  # leke oranı / sayısı / boyutu
    a = st[1:, cv2.CC_STAT_AREA]; a = a[a > 15]
    f += [S.sum() / L.sum(), len(a), a.mean() if len(a) else 0, a.max() if len(a) else 0]
    f += [hsv[..., c][S].mean() if S.any() else 0 for c in range(3)]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); g0 = np.where(L, g, 0).astype(np.uint8)
    q = np.where(L, g // 8 + 1, 0).astype(np.uint8)         # GLCM; 0 = arka plan, atılıyor
    G = graycomatrix(q, [1, 3], [0, np.pi/4, np.pi/2, 3*np.pi/4], 33, symmetric=True)[1:, 1:].astype(float)
    G /= G.sum((0, 1), keepdims=True) + 1e-9
    for p in ("contrast", "homogeneity", "energy", "correlation"): f += list(graycoprops(G, p).mean(1))
    l = np.histogram(local_binary_pattern(g0, 8, 1, "uniform")[L], 10, (0, 10))[0]; f += list(l / l.sum())
    # kontrol: yalnızca 4 köşedeki 12x12 arka plan pikselleri
    bg = np.concatenate([img[y, x].reshape(-1, 3) for y in (slice(0, 12), slice(-12, None))
                                                  for x in (slice(0, 12), slice(-12, None))])
    return np.array(f), np.r_[bg.mean(0), bg.std(0)]

def distort(img, gain, warm, blur):
    """Işık şiddeti, renk sıcaklığı ve bulanıklık değişimi."""
    o = np.clip(img.astype(np.float32) * gain * np.array([1 - warm, 1, 1 + warm]), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(o, (0, 0), blur) if blur > 0.3 else o

TESTS = {"temiz": (1, 0, 0), "karanlik": (.6, 0, 0), "parlak": (1.35, 0, 0), "sari isik": (1, .18, 0), "bulanik": (1, 0, 2)}
N_AUG = 4

def all_features(path):
    img = cv2.resize(cv2.imread(path), (256, 256)); r = np.random.default_rng(zlib.crc32(os.path.basename(path).encode()))
    test = [from_image(distort(img, *t)) for t in TESTS.values()]
    aug = [from_image(distort(img, r.uniform(.5, 1.5), r.uniform(-.25, .25), r.uniform(0, 2.5)))[0] for _ in range(N_AUG)]
    return [t[0] for t in test], aug, test[0][1]

def group(path, c):
    """Art arda çekilen kareler aynı yaprak olabilir; hepsi aynı fold'a gitsin diye 25'lik gruplar."""
    m = re.search(r"(\d+)(?:_final_masked)?\.\w+$", path)
    pre = os.path.basename(path).split("___")[-1]
    return (c, re.sub(r"\d+.*", "", pre), int(m.group(1)) // 25) if m else path

if __name__ == "__main__":
    root = sys.argv[1]; cls = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    P, y, g = [], [], []
    for i, c in enumerate(cls):
        for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(root, c)), "*"))):
            if p.lower().endswith((".jpg", ".jpeg", ".png")): P.append(p); y.append(i); g.append(group(p, i))
    ids = {k: n for n, k in enumerate(dict.fromkeys(g))}; g = np.array([ids[k] for k in g]); y = np.array(y)
    t = time.time()
    with ProcessPoolExecutor() as ex: r = list(ex.map(all_features, P, chunksize=16))
    X, A, BG = (np.array([q[k] for q in r]) for k in range(3))
    print(len(P), "görüntü,", len(ids), "grup, öznitelik süresi %.0f sn" % (time.time() - t))
    svm = lambda: make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced"))
    plain, aug, bg = np.zeros((len(TESTS), len(y)), int), np.zeros((len(TESTS), len(y)), int), np.zeros(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(P, y, g):
        m1 = svm().fit(X[tr, 0], y[tr])
        m2 = svm().fit(np.vstack([X[tr, 0], A[tr].reshape(-1, A.shape[2])]), np.r_[y[tr], np.repeat(y[tr], N_AUG)])
        bg[te] = svm().fit(BG[tr], y[tr]).predict(BG[te])
        for k in range(len(TESTS)): plain[k, te] = m1.predict(X[te, k]); aug[k, te] = m2.predict(X[te, k])
    print("\n%-11s %10s %10s" % ("test", "artirimsiz", "artirimli"))
    for k, n in enumerate(TESTS): print("%-11s %10.4f %10.4f" % (n, accuracy_score(y, plain[k]), accuracy_score(y, aug[k])))
    print("Kontrol, sadece arka plan: %.4f\n" % accuracy_score(y, bg))
    print(classification_report(y, aug[0], target_names=cls, digits=3)); print(confusion_matrix(y, aug[0]))
