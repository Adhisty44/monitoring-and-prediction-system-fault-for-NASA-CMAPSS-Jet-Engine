import tkinter as tk
from collections import deque
from tkinter import ttk

from bridge import Bridge

MAX_TITIK = 50
LEBAR, TINGGI = 300, 200
Y_MIN, Y_MAX = -2.0, 5.0
WARNA_STATUS = {"NORMAL": "green", "WASPADA": "orange", "KRITIS": "red"}


class SensorPanel(ttk.LabelFrame):
    """Satu grafik sensor: dropdown + garis simpangan (sigma)."""

    def __init__(self, parent, daftar_sensor, sensor_awal):
        super().__init__(parent, padding=6)
        self.data = deque(maxlen=MAX_TITIK)

        atas = ttk.Frame(self)
        atas.pack(fill="x")
        self.var_sensor = tk.StringVar(value=sensor_awal)
        combo = ttk.Combobox(atas, textvariable=self.var_sensor, values=list(daftar_sensor),
                             width=11, state="readonly")
        combo.pack(side="left")
        combo.bind("<<ComboboxSelected>>", lambda e: self.reset())
        self.label_nilai = ttk.Label(atas, text="-")
        self.label_nilai.pack(side="right")

        self.kanvas = tk.Canvas(self, width=LEBAR, height=TINGGI, bg="white")
        self.kanvas.pack(pady=(6, 0))
        self.gambar()

    @property
    def sensor(self):
        return self.var_sensor.get()

    def tambah(self, nilai, deviasi):
        self.data.append(deviasi)
        self.label_nilai.config(text=f"{nilai:.1f} ({deviasi:+.2f}σ)")
        self.gambar()

    def reset(self):
        self.data.clear()
        self.label_nilai.config(text="-")
        self.gambar()

    def gambar(self):
        c = self.kanvas
        c.delete("all")
        kiri, kanan, atas, bawah = 30, 10, 10, 10

        def ke_y(v):
            r = max(0.0, min(1.0, (v - Y_MIN) / (Y_MAX - Y_MIN)))
            return TINGGI - bawah - r * (TINGGI - atas - bawah)

        for g in range(-1, 5):                      # garis grid -1σ .. 4σ
            y = ke_y(g)
            c.create_line(kiri, y, LEBAR - kanan, y, fill="gray60" if g == 0 else "gray85")
            c.create_text(kiri - 4, y, text=f"{g}σ", anchor="e", font=("Arial", 7))

        if len(self.data) < 2:
            c.create_text(LEBAR / 2, TINGGI / 2, text="Menunggu data...", fill="gray50")
            return

        langkah = (LEBAR - kiri - kanan) / (MAX_TITIK - 1)
        titik = []
        for i, v in enumerate(self.data):
            titik += [kiri + i * langkah, ke_y(v)]
        c.create_line(titik, fill="blue", width=2)
        c.create_oval(titik[-2] - 3, titik[-1] - 3, titik[-2] + 3, titik[-1] + 3, fill="red", outline="")


class App:
    def __init__(self, root):
        self.root = root
        root.title("Monitor Sensor Jet Engine (C-MAPSS)")
        self.bridge = Bridge(unit=1)
        self.jalan = False
        self.status = "NORMAL"
        self._bangun_ui()

    def _bangun_ui(self):
        bar = ttk.Frame(self.root, padding=10)
        bar.pack(fill="x")

        ttk.Label(bar, text="Unit Mesin:").pack(side="left")
        self.var_unit = tk.IntVar(value=self.bridge.unit)
        combo = ttk.Combobox(bar, textvariable=self.var_unit, values=self.bridge.units,
                             width=5, state="readonly")
        combo.pack(side="left", padx=(5, 15))
        combo.bind("<<ComboboxSelected>>", self._ganti_unit)

        ttk.Button(bar, text="Mulai", command=self._mulai).pack(side="left", padx=2)
        ttk.Button(bar, text="Jeda", command=self._jeda).pack(side="left", padx=2)
        ttk.Button(bar, text="Reset", command=self._reset).pack(side="left", padx=2)

        self.label_status = ttk.Label(bar, font=("Arial", 10, "bold"))
        self.label_status.pack(side="right")

        wadah = ttk.Frame(self.root, padding=6)
        wadah.pack(fill="both", expand=True)
        fitur = list(self.bridge.FEATURES)
        self.panels = []
        for i in range(3):
            p = SensorPanel(wadah, fitur, fitur[i % len(fitur)])
            p.grid(row=0, column=i, padx=5, pady=5, sticky="nsew")
            wadah.columnconfigure(i, weight=1)
            self.panels.append(p)

        self._tampil_status(0, "NORMAL")

    def _tampil_status(self, siklus, status):
        self.label_status.config(text=f"Siklus: {siklus} / {self.bridge.total}   |   Status: {status}",
                                 foreground=WARNA_STATUS.get(status, "black"))

    def _mulai(self):
        if not self.jalan:
            self.jalan = True
            self._loop()

    def _jeda(self):
        self.jalan = False

    def _reset(self):
        self.jalan = False
        self.bridge.reset()
        self._kosongkan()

    def _ganti_unit(self, event=None):
        self.jalan = False
        self.bridge.set_unit(self.var_unit.get())
        self._kosongkan()

    def _kosongkan(self):
        for p in self.panels:
            p.reset()
        self.status = "NORMAL"
        self._tampil_status(0, self.status)

    def _loop(self):
        if not self.jalan:
            return
        r = self.bridge.step()
        if r is None:                               # data habis
            self.jalan = False
            self.label_status.config(text=f"Selesai ({self.bridge.total} siklus)   |   Status Akhir: {self.status}")
            return

        for p in self.panels:
            nilai = r.sensors[p.sensor]
            p.tambah(nilai, self.bridge.deviation(p.sensor, nilai))

        self.status = r.status.label.upper()
        self._tampil_status(r.cycle, self.status)
        self.root.after(80, self._loop)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()