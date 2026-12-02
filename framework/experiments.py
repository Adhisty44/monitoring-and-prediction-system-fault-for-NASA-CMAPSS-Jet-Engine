from abc import ABC, abstractmethod
from dataclasses import dataclass
from core.enums import HealthStatus

from training.preprocessing import SENSOR_YANG_DIPAKAI
import joblib
import numpy as np
import pandas as pd




class Experiment(ABC):

    FEATURES = SENSOR_YANG_DIPAKAI


    def __init__(self, name: str, model_path: str, scaler_path: str):
        self._name = name
        self._model_path = model_path
        self._scaler_path = scaler_path
        try :
            self._model = joblib.load(self._model_path)
            self._scaler = joblib.load(self._scaler_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Model atau scaler untuk {self.name} tidak ditemukan. latih model dulu.") 
        except Exception as e:
            raise RuntimeError(f"Terjadi kesalahan saat memuat model atau scaler untuk {self.name}: {e}")


    @property
    def name(self):
        return self._name
        

    @abstractmethod
    def predict(self, features):
        pass

    def _siap_fitur(self, features):
        if isinstance(features, pd.DataFrame):
            if all (col in features.columns for col in self.FEATURES):
                features = features[self.FEATURES]

        else :
            features = features.values

        arr = np.atleast_2d(np.asarray(features, dtype=float))
        return self._scaler.transform(arr)

class ClassificationModels(Experiment):
    def __init__(self, name: str, model_path: str, scaler_path: str):
        super().__init__(name, model_path, scaler_path)

    def predict(self, features):
        X_scaled = self._siap_fitur(features)
        hasil = self._model.predict(X_scaled)
        return [HealthStatus(h) for h in hasil]

class RegressionExperiment(Experiment):
    def __init__(self, name: str, model_path: str, scaler_path: str):
        super().__init__(name, model_path, scaler_path)

    def predict(self, features):
        X_scaled = self._siap_fitur(features)
        return self._model.predict(X_scaled)