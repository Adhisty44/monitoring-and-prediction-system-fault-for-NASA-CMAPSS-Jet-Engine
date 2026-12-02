"""Kelas dasar trainer. Alur training ditulis sekali di sini."""

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
from sklearn.preprocessing import StandardScaler

from training.preprocessing import TurbofanPreprocessor

ARTIFACT_DIR = ("artifacts/")
RANDOM_STATE = 42


#butuh y_rul dan y biasa


class BaseTrainer(ABC):
    def __init__(self, preprocessor=None, artifact_dir=ARTIFACT_DIR):
        self._preprocessor = preprocessor or TurbofanPreprocessor()
        self._artifact_dir = Path(artifact_dir)

    @property
    @abstractmethod
    def name(self) -> str:
        """Nama pendek model, dipakai untuk nama file (mis. 'svm')."""

    @property
    @abstractmethod
    def model_path(self) -> Path:
        """Path ke file model yang akan disimpan."""

    @property
    @abstractmethod
    def scaler_path(self) -> Path:
        """tujuan path ke file scaler yang akan disimpan."""

    def build_scaler(self) -> StandardScaler:
        return StandardScaler()


    @property
    @abstractmethod
    def ambil_target(self):
        """Fungsi untuk mengambil target class."""


    @abstractmethod
    def build_model(self):
        """Membuat model baru (belum fit)."""

    def _simpan_artifact(self, obj, path: Path):
        path.parent.mkdir(exist_ok=True)
        joblib.dump(obj, path)
        
    def run(self) -> None:
        """"menjalankan training model"""
        data = self._preprocessor.prepare()
        y_target = self.ambil_target(data)

        scaler = self.build_scaler()
        X_scaled = scaler.fit_transform(data.X)

        model = self.build_model()
        model.fit(X_scaled, y_target)


        self._simpan_artifact(model, self.model_path)
        self._simpan_artifact(scaler, self.scaler_path)

class ClassificationTrainer(BaseTrainer) :

    @property
    def model_path(self) -> Path:
        return self._artifact_dir / f"{self.name}_status.joblib"

    @property
    def scaler_path(self) -> Path:
        return self._artifact_dir / f"{self.name}_scaler.joblib"
    

    def ambil_target(self, dataset) :
        return dataset.y

class RegressionExperiment(BaseTrainer) :

    @property
    def model_path(self) -> Path:
        return self._artifact_dir / f"{self.name}_rul.joblib"
    
    @property
    def scaler_path(self) -> Path:
        return self._artifact_dir / f"{self.name}_rul_scaler.joblib"

    def ambil_target(self, dataset) :
        return dataset.y_rul

