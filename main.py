import time
from framework.experiments import ClassificationModels, RegressionExperiment
from core.parts import HighPressureCompressor, Fan, Turbine
from plugins.ReplayStream import ReplayStream
from training.preprocessing import NORMAL_MIN_RUL, WARNING_MIN_RUL  # sesuaikan path modul preprocessing-mu

try:
    exp_cls = ClassificationModels(
        "classification",
        "artifacts/svm_status.joblib",
        "artifacts/svm_scaler.joblib",
    )
    exp_reg = RegressionExperiment(
        "regression",
        "artifacts/ridge_rul.joblib",
        "artifacts/ridge_rul_scaler.joblib",
    )

    komponen = [HighPressureCompressor(), Fan(), Turbine()]
    stream = ReplayStream("dataset/train_FD001.txt", unit=None)

    while True:
        row = stream.read()
        if row is None:
            break

        X_row = row[ClassificationModels.FEATURES].to_frame().T

        status = exp_cls.predict(X_row)[0]
        pred_rul = exp_reg.predict(X_row)[0]
        nilai_rul = float(pred_rul.rul if hasattr(pred_rul, "rul") else pred_rul)

        # Hitung sisa siklus menuju batas Waspada (80) dan Kritis (30)
        ke_waspada = max(0, round(nilai_rul - NORMAL_MIN_RUL))
        ke_kritis = max(0, round(nilai_rul - WARNING_MIN_RUL))

        # Format informasi peringatan agar informatif sesuai fase mesin saat ini
        if nilai_rul > NORMAL_MIN_RUL:
            info_siklus = f"ke waspada: {ke_waspada:3d} siklus | ke kritis: {ke_kritis:3d} siklus"
        elif nilai_rul > WARNING_MIN_RUL:
            info_siklus = f"status WASPADA | ke kritis: {ke_kritis:3d} siklus"
        else:
            info_siklus = f"status KRITIS! (sisa umur: {max(0, round(nilai_rul)):2d} siklus)"

        hasil = [f"{k.name}: {k.evaluate(row).health_score:.2f}" for k in komponen]
        print(
            f"unit {int(row['unit']):3d} | siklus {int(row['cycle']):3d} | "
            f"mesin: {status.label:8s} | RUL: {nilai_rul:5.1f} | {info_siklus} | "
            + " | ".join(hasil),
            flush=True,
        )
        time.sleep(0.2)

except FileNotFoundError as e:
    print(f"file tidak ditemukan: {e}")
except ValueError as e:
    print(f"error: {e}")
except Exception as e:
    print(f"terjadi kesalahan: {e}")