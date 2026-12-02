"""Jembatan sederhana: data sensor -> model klasifikasi -> GUI."""
import json
from collections import namedtuple
from pathlib import Path

import pandas as pd

from framework.experiments import ClassificationModels
from plugins.ReplayStream import ReplayStream

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"
DATASET = BASE / "dataset" / "train_FD001.txt"
BASELINE = ARTIFACTS / "baseline.json"
SCALER = ARTIFACTS / "scaler.joblib"

# status = keluaran model (HealthStatus), sensors = {nama: nilai}
Reading = namedtuple("Reading", "cycle sensors status")


def _cari_model():
    """Pakai SVM jika ada, kalau tidak pakai model pertama yang ditemukan."""
    model = sorted(ARTIFACTS.glob("*_status.joblib"), key=lambda p: (p.name != "svm_status.joblib", p.name))
    if not model:
        raise FileNotFoundError("Tidak ada *_status.joblib di artifacts/. Jalankan main_train.py dulu.")
    return model[0]


class Bridge:
    FEATURES = ClassificationModels.FEATURES

    def __init__(self, unit=1):
        df = pd.read_csv(DATASET, sep=r"\s+", header=None, usecols=[0])
        self._lengths = {int(u): int(n) for u, n in df[0].value_counts().items()}
        self.units = sorted(self._lengths)

        with open(BASELINE) as f:
            self._baseline = json.load(f)
        self._clf = ClassificationModels("classification", str(_cari_model()), str(SCALER))

        self.set_unit(unit)

    @property
    def unit(self):
        return self._unit

    @property
    def total(self):
        return self._lengths[self._unit]

    def set_unit(self, unit):
        self._stream = ReplayStream(str(DATASET), unit)
        self._unit = unit

    def reset(self):
        self._stream.reset()

    def deviation(self, sensor, value):
        """Simpangan dari baseline sehat dalam sigma (naik = makin buruk)."""
        b = self._baseline[sensor]
        return b["arah"] * (value - b["mean"]) / b["std"]

    def step(self):
        """Baca 1 siklus. Mengembalikan Reading, atau None jika data habis."""
        row = self._stream.read()
        if row is None:
            return None
        status = self._clf.predict(row[self.FEATURES].to_frame().T)[0]
        sensors = {s: float(row[s]) for s in self.FEATURES}
        return Reading(int(row["cycle"]), sensors, status)