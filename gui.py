"""Demo window for the term project.

Usage: python gui.py
Tab 1 runs the model on a photograph and shows every step. The demo models were trained
without the 50 photographs in examples/GVLiD and examples/PlantVillage.
Tab 2 shows the code behind each step. Click a step picture to jump to its code.
"""
import os, glob, inspect, tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np, cv2, joblib
from PIL import Image, ImageTk
import uzum_v2, gvlid_test, train
from gvlid_test import CLS

HERE = os.path.dirname(os.path.abspath(__file__))
GREEN, RED, DARK, TINT, GRAY = "#2E7B4F", "#C92A2A", "#17352A", "#EEF3EF", "#5E6B64"
NAMES = {"Black rot": "Black rot", "esca": "Esca", "healthy": "Healthy", "leaf blight": "Leaf blight"}

# title, object, file, explanation
CODE = [
    ("1. Find duplicates", train.clean, "train.py", "Same pixel hash = exact copy. Difference hash within 30 of 256 bits = same photograph. Groups with two labels are removed."),
    ("2. Difference hash", gvlid_test.dhash, "gvlid_test.py", "256 bits: is each pixel brighter than its left neighbor in a 17 x 16 image?"),
    ("3. Leaf and lesion masks", uzum_v2.segment, "uzum_v2.py", "b* channel, Gaussian 5x5, Otsu, closing 9x9, opening 5x5, largest region, erosion, then not green and not glare."),
    ("4. Leaf features (55)", uzum_v2.from_image, "uzum_v2.py", "Color statistics, hue histogram, lesion size and count, GLCM and LBP texture."),
    ("5. Scene features (152)", gvlid_test.field, "gvlid_test.py", "Hue-saturation histogram, L*a*b* statistics, three symptom maps, LBP at two scales."),
    ("6. Classifier", train.new_model, "train.py", "Standardize the 207 features, then a linear SVM with balanced class weights."),
    ("7. Training and testing", train.main, "train.py", "5-fold cross-validation with 5 seeds. Blocks of 10 consecutive photographs stay in one fold."),
]


def read(path):
    """np.fromfile + imdecode also works with Turkish characters in the path."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def analyze(img, model, scene=True):
    """Run the project code on one photograph and keep the pictures of each step."""
    i = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    leaf_f = uzum_v2.from_image(i)[0]
    x = [np.r_[leaf_f, gvlid_test.field(i)] if scene else leaf_f]          # the PlantVillage model uses the leaf branch only
    leaf, lesion = uzum_v2.segment(i)
    b = cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2LAB)[..., 2], (5, 5), 0)
    _, otsu = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    over = i.copy(); over[leaf == 0] = 255; over[lesion > 0] = (42, 42, 201)
    H, S, V = cv2.split(cv2.cvtColor(i, cv2.COLOR_BGR2HSV)); g = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 25
    sym = cv2.cvtColor((g * .35 + 165).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    sym[(H >= 18) & (H < 32) & (S > 70) & (V > 60)] = (20, 175, 240)
    sym[bh] = (200, 110, 20)
    sym[((H < 12) | (H > 165)) & (S > 80) & (V > 40)] = (42, 42, 201)
    gray = lambda m: cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    pics = [i, gray(cv2.normalize(b, None, 0, 255, cv2.NORM_MINMAX)), gray(otsu), gray(leaf), over, sym]
    return pics, CLS[int(model.predict(x)[0])], model.decision_function(x)[0], leaf_f


class App(tk.Tk):
    # caption, note, index in CODE, text to highlight there
    STEPS = [("Input", "256 x 256 pixels", None, ()),
             ("1. b* channel", "Gaussian 5 x 5", 2, ("GaussianBlur",)),
             ("2. Otsu threshold", "chosen automatically", 2, ("cv2.threshold",)),
             ("3. Leaf mask", "closing, opening, largest", 2, ("MORPH_CLOSE", "findContours", "drawContours")),
             ("4. Lesions in red", "not green, not glare", 2, ("green =", "glare =", "bad =", "lesion =")),
             ("5. Symptom maps", "red-brown, yellow, dark", 4, ("red =", "yel =", "bh ="))]

    def __init__(self):
        super().__init__()
        self.title("Crop Disease Detection for Vineyards  |  EEM 463, Group 45")
        self.configure(bg="white")
        k = self.k = max(1.0, self.winfo_fpixels("1i") / 96)               # Windows display scaling
        w, h = min(int(1280 * k), self.winfo_screenwidth() - 40), min(int(760 * k), self.winfo_screenheight() - 90)
        self.geometry(f"{w}x{h}+20+10"); self.minsize(900, 560)
        self.models = {d: joblib.load(os.path.join(HERE, f)) for d, f in (("GVLiD", "demo_gvlid.joblib"), ("PlantVillage", "demo_plantvillage.joblib"))}
        self.files = {d: sorted(glob.glob(os.path.join(HERE, "examples", d, "*.jpg"))) for d in self.models}
        self.data, self.path = tk.StringVar(value="GVLiD"), None
        self.pics, self.tkpics, self.size = None, [], 0
        st = ttk.Style(self); st.theme_use("clam")
        st.configure("TNotebook", background="white", borderwidth=0)
        st.configure("TNotebook.Tab", font=("Segoe UI", 12, "bold"), padding=(18, 8))
        st.map("TNotebook.Tab", background=[("selected", "white"), ("!selected", TINT)], foreground=[("selected", GREEN), ("!selected", GRAY)])
        self.nb = ttk.Notebook(self); self.nb.pack(fill="both", expand=True)
        self.demo, self.code = tk.Frame(self.nb, bg="white"), tk.Frame(self.nb, bg="white")
        self.nb.add(self.demo, text="Demo"); self.nb.add(self.code, text="Code")
        self.build_demo(); self.build_code(); self.show_code(0)
        self.bind("<Left>", lambda e: self.step(-1)); self.bind("<Right>", lambda e: self.step(1))
        self.after(100, self.switch)

    def label(self, parent, text="", size=11, bold=False, fg=DARK, bg="white", **k):
        return tk.Label(parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"), fg=fg, bg=bg, **k)

    def button(self, parent, text, cmd, main=False):
        return tk.Button(parent, text=text, command=cmd, font=("Segoe UI", 11, "bold"), relief="flat", cursor="hand2", padx=14, pady=6,
                         bg=GREEN if main else TINT, fg="white" if main else DARK, activebackground=DARK, activeforeground="white")

    # ---------------------------------------------------------------- demo tab
    def build_demo(self):
        bar = tk.Frame(self.demo, bg="white"); bar.pack(fill="x", padx=20, pady=(14, 6))
        self.button(bar, "Open photograph...", self.open, True).pack(side="left", padx=(0, 18))
        for d in self.models:
            tk.Radiobutton(bar, text=d, value=d, variable=self.data, command=self.switch, font=("Segoe UI", 11, "bold"), bg="white", fg=DARK,
                           activebackground="white", selectcolor="white", cursor="hand2").pack(side="left", padx=2)
        for f in ("black_rot", "leaf_blight", "esca", "healthy"):
            self.button(bar, f.replace("_", " ").capitalize(), lambda f=f: self.step(1, f)).pack(side="left", padx=(12 if f == "black_rot" else 3, 3))
        self.button(bar, "<", lambda: self.step(-1)).pack(side="left", padx=(12, 3)); self.button(bar, ">", lambda: self.step(1)).pack(side="left", padx=3)
        self.file = self.label(bar, fg=GRAY); self.file.pack(side="right")

        body = tk.Frame(self.demo, bg="white"); body.pack(fill="both", expand=True, padx=20, pady=6)
        right = tk.Frame(body, bg=TINT, width=int(330 * self.k)); right.pack(side="right", fill="y", padx=(16, 0)); right.pack_propagate(False)
        self.grid_ = tk.Frame(body, bg="white"); self.grid_.pack(side="left", fill="both", expand=True)
        self.imgs = []
        for n, (t, d, c, words) in enumerate(self.STEPS):
            cell = tk.Frame(self.grid_, bg="white"); cell.grid(row=n // 3, column=n % 3, sticky="nw", padx=6, pady=4)
            im = tk.Label(cell, bg="white", bd=0); im.pack(anchor="w"); self.imgs.append(im)
            self.label(cell, t, 12, True).pack(anchor="w"); self.label(cell, d, 10, fg=GRAY).pack(anchor="w")
            if c is not None:
                im.configure(cursor="hand2"); im.bind("<Button-1>", lambda e, c=c, w=words: (self.show_code(c, w), self.nb.select(self.code)))
        for c in range(3): self.grid_.columnconfigure(c, weight=1)
        self.grid_.bind("<Configure>", lambda e: self.draw())

        self.label(right, "Prediction", 12, fg=GRAY, bg=TINT).pack(anchor="w", padx=18, pady=(16, 0))
        self.res = self.label(right, "", 28, True, GREEN, TINT); self.res.pack(anchor="w", padx=18)
        self.true = self.label(right, "", 12, True, bg=TINT); self.true.pack(anchor="w", padx=18)
        self.label(right, "SVM score per class", 12, True, bg=TINT).pack(anchor="w", padx=18, pady=(14, 0))
        self.label(right, "The highest score wins. Not a probability.", 10, fg=GRAY, bg=TINT).pack(anchor="w", padx=18)
        self.bars = tk.Canvas(right, bg=TINT, highlightthickness=0, width=int(294 * self.k), height=int(150 * self.k)); self.bars.pack(padx=18, pady=6)
        self.label(right, "Measured on the leaf", 12, True, bg=TINT).pack(anchor="w", padx=18, pady=(8, 0))
        self.meas = self.label(right, "", 11, bg=TINT, justify="left"); self.meas.pack(anchor="w", padx=18)
        self.feat = self.label(right, "", 11, True, GREEN, TINT); self.feat.pack(anchor="w", padx=18, pady=(12, 0))
        self.label(right, "Click a step picture to see its code.", 10, fg=GRAY, bg=TINT).pack(anchor="w", padx=18, pady=(2, 0))

    def open(self):
        p = filedialog.askopenfilename(title="Choose a leaf photograph", filetypes=[("Images", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"), ("All files", "*.*")])
        if p: self.run(p)

    def switch(self):
        self.path = None; self.step(1)

    def step(self, d, cls=""):
        """Next or previous example photograph, if cls is given only from that class."""
        L = [p for p in self.files[self.data.get()] if os.path.basename(p).startswith(cls)]
        if L: self.run(L[(L.index(self.path) + d) % len(L)] if self.path in L else L[0])

    def run(self, path):
        d = self.data.get(); self.path = path
        try:
            img = read(path)
            if img is None: raise ValueError("This file is not a readable image.")
            self.pics, cls, score, f = analyze(img, self.models[d], d == "GVLiD")
        except Exception as e:
            messagebox.showerror("Could not analyze the photograph", f"{path}\n\n{e}"); return
        self.file.configure(text=os.path.basename(path)[:45]); self.res.configure(text=NAMES[cls])
        n = os.path.basename(path).rsplit("_", 1)[0].replace("_", " ").lower() if path in self.files[d] else None
        ok = n == cls.lower()
        self.true.configure(text="Unknown true class" if n is None else f"Correct, true class: {n.capitalize()}" if ok else f"Wrong, true class: {n.capitalize()}", fg=GRAY if n is None else GREEN if ok else RED)
        self.res.configure(fg=RED if n and not ok else GREEN)
        self.feat.configure(text="55 leaf + 152 scene = 207 features\nLinear SVM" if d == "GVLiD" else "55 leaf features, RBF SVM\nStep 5 is not used by this model", justify="left")
        self.meas.configure(text=f"Lesion area: {f[30] * 100:.1f}% of the leaf mask\nNumber of lesions: {int(f[31])}")
        self.bars.delete("all"); lo, hi = min(score.min(), 0), max(score.max(), 1e-6)
        for n, k in enumerate(np.argsort(-score)):
            z = self.k; y = (6 + n * 37) * z; x = 95 * z; w = 130 * z * (score[k] - lo) / (hi - lo)
            self.bars.create_text(0, y + 11 * z, text=NAMES[CLS[k]], anchor="w", font=("Segoe UI", 11, "bold" if n == 0 else "normal"), fill=DARK)
            self.bars.create_rectangle(x, y, x + max(w, 2), y + 22 * z, fill=GREEN if n == 0 else "#B4C2BA", outline="")
            self.bars.create_text(x + 6 * z + max(w, 2), y + 11 * z, text=f"{score[k]:.2f}", anchor="w", font=("Segoe UI", 11), fill=DARK)
        self.size = 0; self.draw()

    def draw(self):
        if not self.pics: return
        s = int(max(120, min((self.grid_.winfo_width() - 40) // 3, (self.grid_.winfo_height() - 120 * self.k) // 2)))
        if s == self.size: return
        self.size = s; self.tkpics = []
        for im, a in zip(self.imgs, self.pics):
            t = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).resize((s, s), Image.LANCZOS))
            self.tkpics.append(t); im.configure(image=t)

    # ---------------------------------------------------------------- code tab
    def build_code(self):
        left = tk.Frame(self.code, bg=TINT, width=int(250 * self.k)); left.pack(side="left", fill="y"); left.pack_propagate(False)
        self.items = []
        for n, (t, *_) in enumerate(CODE):
            b = tk.Button(left, text=t, command=lambda n=n: self.show_code(n), anchor="w", relief="flat", cursor="hand2", font=("Segoe UI", 12), padx=16, pady=9, bd=0)
            b.pack(fill="x", pady=(10 if n == 0 else 0, 0)); self.items.append(b)
        main = tk.Frame(self.code, bg="white"); main.pack(side="left", fill="both", expand=True, padx=16, pady=12)
        self.ctitle = self.label(main, "", 16, True); self.ctitle.pack(anchor="w")
        self.cinfo = self.label(main, "", 11, fg=GRAY, justify="left", wraplength=900); self.cinfo.pack(anchor="w", pady=(2, 8))
        main.bind("<Configure>", lambda e: self.cinfo.configure(wraplength=max(300, e.width - 20)))
        f = tk.Frame(main, bg="white"); f.pack(fill="both", expand=True)
        sy, sx = ttk.Scrollbar(f), ttk.Scrollbar(f, orient="horizontal")
        self.txt = tk.Text(f, font=("Consolas", 12), wrap="none", bg="#FBFCFB", fg="#1C2420", relief="flat", padx=10, pady=8, yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.configure(command=self.txt.yview); sx.configure(command=self.txt.xview)
        sy.pack(side="right", fill="y"); sx.pack(side="bottom", fill="x"); self.txt.pack(side="left", fill="both", expand=True)
        self.txt.tag_configure("num", foreground="#9AA6A0"); self.txt.tag_configure("com", foreground=GREEN); self.txt.tag_configure("hit", background="#FFF1B8")

    def show_code(self, n, words=()):
        t, obj, file, info = CODE[n]
        for k, b in enumerate(self.items): b.configure(bg=GREEN if k == n else TINT, fg="white" if k == n else DARK, activebackground=DARK, activeforeground="white")
        src, start = inspect.getsourcelines(obj)
        self.ctitle.configure(text=t[3:]); self.cinfo.configure(text=f"{file}, lines {start} to {start + len(src) - 1}.  {info}")
        self.txt.configure(state="normal"); self.txt.delete("1.0", "end"); first = None
        for k, line in enumerate(src):
            hit = any(w in line for w in words); a = self.txt.index("end-1c")
            self.txt.insert("end", f"{start + k:4d}  ", "num")
            code, sep, com = line.rstrip("\n").partition("  #") if '"""' not in line else (line.rstrip("\n"), "", "")
            self.txt.insert("end", code); self.txt.insert("end", sep + com + "\n", "com")
            if hit: self.txt.tag_add("hit", a, f"{a} lineend"); first = first or a
        if first: self.txt.see(first)
        self.txt.configure(state="disabled")


if __name__ == "__main__":
    try:
        import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)      # sharp text on Windows
    except Exception: pass
    App().mainloop()
