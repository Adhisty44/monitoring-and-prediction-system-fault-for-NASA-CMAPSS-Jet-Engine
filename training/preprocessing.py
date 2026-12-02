"""Preprocessing data C-MAPSS: baca data, hitung RUL, buat label."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit

DATASET_PATH = "dataset/train_FD001.txt"
FEATURES_CACHE_PATH = Path("hasil_preprocessing/selected_features.json")

COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]

NORMAL_MIN_RUL = 80
WARNING_MIN_RUL = 30
TEST_SIZE = 0.20
RANDOM_STATE = 42


def _load_cached_features() -> list[str]:
    """Muat daftar fitur hasil seleksi terakhir dari file JSON jika sudah ada."""
    if FEATURES_CACHE_PATH.exists():
        data = json.loads(FEATURES_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    return []


SENSOR_YANG_DIPAKAI: list[str] = _load_cached_features()
FEATURES = SENSOR_YANG_DIPAKAI


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    n_units: int
    y_rul: np.ndarray | None = None

    def __len__(self):
        return len(self.y)


class TurbofanPreprocessor:
    def __init__(
        self,
        dataset_path=DATASET_PATH,
        features=None,
        normal_min_rul=NORMAL_MIN_RUL,
        warning_min_rul=WARNING_MIN_RUL,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    ):
        self._dataset_path = Path(dataset_path)
        self._normal_min_rul = normal_min_rul
        self._warning_min_rul = warning_min_rul
        self._test_size = test_size
        self._random_state = random_state
        self._dropped_features: list[tuple[str, float, float]] = []

        if features:
            self._features = list(features)
        elif SENSOR_YANG_DIPAKAI:
            self._features = list(SENSOR_YANG_DIPAKAI)
        else:
            # Jika belum ada cache JSON sama sekali, langsung seleksi otomatis saat inisialisasi
            df = self.load()
            self._features, _ = self.select_sensors_by_rul(df)

    @property
    def features(self) -> list[str]:
        return list(self._features)

    def set_features(self, features: list[str]):
        if not features:
            raise ValueError("Daftar fitur tidak boleh kosong.")
        self._features = list(features)

        # Sinkronkan ke variabel global & simpan permanen ke JSON
        SENSOR_YANG_DIPAKAI.clear()
        SENSOR_YANG_DIPAKAI.extend(features)
        FEATURES_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FEATURES_CACHE_PATH.write_text(json.dumps(features, indent=2), encoding="utf-8")

    def load(self) -> pd.DataFrame:
        if not self._dataset_path.exists():
            raise FileNotFoundError(f"Dataset tidak ditemukan: {self._dataset_path}")
        df = pd.read_csv(self._dataset_path, sep=r"\s+", header=None, names=COLUMNS)
        df["RUL"] = df.groupby("unit")["cycle"].transform("max") - df["cycle"]
        return df

    def create_labels(self, rul) -> np.ndarray:
        labels = np.where(
            rul > self._normal_min_rul,
            0,
            np.where(rul > self._warning_min_rul, 1, 2),
        )
        return labels.astype(int)

    def select_features_by_rul(
        self, df: pd.DataFrame | None = None, min_corr: float = 0.2, min_std: float = 1e-5
    ) -> list[str]:
        """Seleksi sensor berdasarkan korelasi dengan RUL dan kembalikan list fitur terpilih."""
        if df is None:
            df = self.load()
        selected, _ = self.select_sensors_by_rul(df, min_std=min_std, min_corr=min_corr)
        return selected

    def select_sensors_by_rul(
        self,
        df: pd.DataFrame | None = None,
        output_dir: str = "hasil_preprocessing",
        min_std: float = 1e-5,
        min_corr: float = 0.2,
    ) -> tuple[list[str], list[str]]:
        if df is None:
            df = self.load()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        sensor = [s for s in df.columns if s.startswith("s") and s[1:].isdigit()]
        sensor_dihapus: list[str] = []
        sensor_tetap: list[str] = []
        dropped_detail: list[tuple[str, float, float]] = []

        for s in sensor:
            std = df[s].std()
            if std <= min_std:
                sensor_dihapus.append(s)
                dropped_detail.append((s, float("nan"), float(df[s].var())))
                continue

            corr_rul = df[s].corr(df["RUL"])
            if pd.isna(corr_rul) or abs(corr_rul) < min_corr:
                sensor_dihapus.append(s)
                dropped_detail.append((s, float(corr_rul), float(df[s].var())))
            else:
                sensor_tetap.append(s)

        if not sensor_tetap:
            raise ValueError("Tidak ada sensor yang memenuhi kriteria korelasi.")

        self._dropped_features = dropped_detail
        pd.DataFrame({"sensor_dihapus": sensor_dihapus}).to_csv(
            out_dir / "sensor_dihapus.csv", index=False
        )
        self.set_features(sensor_tetap)
        return sensor_tetap, sensor_dihapus

    def save_eda(self, output_dir: str = "hasil_preprocessing"):
        """Simpan grafik EDA ke folder hasil_preprocessing."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        df = self.load()

        # 1. Distribusi max cycle
        max_cycles = df.groupby("unit")["cycle"].max()
        plt.figure(figsize=(8, 5))
        plt.hist(max_cycles, bins=15, edgecolor="black")
        plt.title("Distribusi Siklus Operasi Mesin FD001")
        plt.xlabel("Jumlah Cycle")
        plt.ylabel("Jumlah Mesin")
        plt.tight_layout()
        plt.savefig(out / "eda_distribusi_cycle.png", dpi=300)
        plt.close()

        # 2. Heatmap korelasi sensor aktif
        valid_sensors = [f"s{i}" for i in range(1, 22) if df[f"s{i}"].std() > 1e-5]
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            df[valid_sensors + ["RUL"]].corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
        )
        plt.title("Korelasi Sensor dengan RUL")
        plt.tight_layout()
        plt.savefig(out / "eda_heatmap_korelasi.png", dpi=300)
        plt.close()

    def plot_correlations_heatmap(
        self,
        df: pd.DataFrame | None = None,
        output_dir: str = "hasil_preprocessing",
        figsize: tuple[int, int] = (12, 8),
        show: bool = False,
    ):
        if df is None:
            df = self.load()

        cols = self._features if self._features else self.select_features_by_rul(df)
        corr_matrix = df[cols + ["RUL"]].corr()
        corr_matrix = corr_matrix.dropna(how="all", axis=0).dropna(how="all", axis=1)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=figsize)
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
        )
        plt.title("Matrix Korelasi yang Terpilih terhadap RUL")
        plt.tight_layout()
        plt.savefig(out_dir / "korelasi_rul_heatmap.png", dpi=300)

        if show:
            plt.show()
        else:
            plt.close()

    def prepare(self) -> Dataset:
        """Menyiapkan dataset untuk Klasifikasi."""
        df = self.load()
        sensor_tetap, sensor_dihapus = self.select_sensors_by_rul(df)
        df = df.drop(columns=sensor_dihapus)
        rul = df["RUL"].to_numpy(dtype=float)

        return Dataset(
            X=df[self._features].to_numpy(dtype=float),
            y=self.create_labels(rul),
            y_rul=rul,
            groups=df["unit"].to_numpy(),
            n_units=int(df["unit"].nunique()),
        )

    def prepare_regression(self, clip_rul: int = 125) -> Dataset:
        """Menyiapkan dataset khusus buat Regresi pakai RUL clipping."""
        df = self.load()
        if not self._features:
            self.select_features_by_rul(df)

        rul = df["RUL"].to_numpy(dtype=float)
        y_clipped = df["RUL"].clip(upper=clip_rul).to_numpy(dtype=float)

        return Dataset(
            X=df[self._features].to_numpy(dtype=float),
            y=y_clipped,
            y_rul=rul,
            groups=df["unit"].to_numpy(),
            n_units=int(df["unit"].nunique()),
        )

    def split(self, dataset: Dataset):
        """Pisah per mesin."""
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=self._test_size, random_state=self._random_state
        )
        return next(splitter.split(dataset.X, dataset.y, groups=dataset.groups))