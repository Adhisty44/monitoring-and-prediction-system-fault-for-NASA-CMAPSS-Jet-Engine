from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import LinearSVC

from training.base import ARTIFACT_DIR, ClassificationTrainer, RegressionExperiment, RANDOM_STATE
import numpy as np

class SVMTrainer(ClassificationTrainer):
        @property
        def name(self):
            return "svm"

        def build_model(self):
            return LinearSVC(class_weight="balanced", max_iter=20000,
                            random_state=RANDOM_STATE)

class RandomForestTrainer(ClassificationTrainer):
        @property
        def name(self):
            return "random_forest"

        def build_model(self):
            return RandomForestClassifier(
                                n_estimators=200,
                                max_depth=15,
                                class_weight="balanced",
                                n_jobs=-1,
                                random_state=RANDOM_STATE,
                            )





class LinearRegressionModel(RegressionExperiment) :
        @property
        def name(self) :
            return "linear"

        def build_model(self) :
            return LinearRegression()



class RidgeRegressionModel(RegressionExperiment):
    def __init__(self, preprocessor=None, artifact_dir=ARTIFACT_DIR, alpha: float = 10.0):
            super().__init__(preprocessor=preprocessor, artifact_dir=artifact_dir)
            if alpha <= 0.0:
                raise ValueError("Alpha harus > 0.0")
            self._alpha = alpha
        
    @property
    def name(self) :
        return "ridge"

    def build_model(self) :
        return Ridge(alpha=self._alpha, random_state=RANDOM_STATE)



        
        
TRAINERS = {
        "svm": SVMTrainer,
        "random_forest": RandomForestTrainer,
        "ridge": RidgeRegressionModel,
        "linear": LinearRegressionModel,}