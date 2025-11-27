# %%

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, accuracy_score
import lightgbm as lgb


class MLTrainer:
    def __init__(self, model_type: str, params: dict = None):
        """
        Inicializa a classe com o tipo de modelo e hiperparâmetros.

        Args:
            model_type (str): O nome do modelo (ex: 'linear_regression', 'lgbm_regressor').
            params (dict): Dicionário com os hiperparâmetros do modelo.
        """
        self.model_type = model_type
        self.params = params if params else {}
        self.model = self._get_model_instance()
        self.is_trained = False

    def _get_model_instance(self):
        """
        Mapeia a string do modelo para a classe da biblioteca correspondente.
        """
        # Dicionário de despacho (Dispatch Dictionary)
        available_models = {
            # Regressão
            "linear_regression": LinearRegression,
            "decision_tree_regressor": DecisionTreeRegressor,
            "random_forest_regressor": RandomForestRegressor,
            "lgbm_regressor": lgb.LGBMRegressor,
            # Classificação
            "logistic_regression": LogisticRegression,
            "decision_tree_classifier": DecisionTreeClassifier,
            "random_forest_classifier": RandomForestClassifier,
            "lgbm_classifier": lgb.LGBMClassifier,
        }

        if self.model_type not in available_models:
            raise ValueError(
                f"Modelo '{self.model_type}' não suportado. Opções: {list(available_models.keys())}"
            )

        model_class = available_models[self.model_type]

        # Instancia o modelo passando os parâmetros desempacotados (**kwargs)
        return model_class(**self.params)

    def train(
        self,
        df: pd.DataFrame,
        target_col: str,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        """
        Separa os dados e treina o modelo.
        """
        # Separação de features (X) e target (y)
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Divisão treino/teste
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Treinamento
        self.model.fit(self.X_train, self.y_train)
        self.is_trained = True
        print(f"Modelo {self.model_type} treinado com sucesso.")

    def evaluate(self):
        """
        Avalia o modelo com métricas básicas dependendo do tipo (Regressão ou Classificação).
        """
        if not self.is_trained:
            raise Exception("O modelo precisa ser treinado antes de avaliar.")

        predictions = self.model.predict(self.X_test)

        # Lógica simples para decidir qual métrica printar (pode ser aprimorada)
        if "regress" in self.model_type or "linear" in self.model_type:
            rmse = root_mean_squared_error(
                y_true=self.y_test, y_pred=predictions, squared=False
            )
            print(f"RMSE no conjunto de teste: {rmse:.4f}")
            return rmse
        else:
            acc = accuracy_score(self.y_test, predictions)
            print(f"Acurácia no conjunto de teste: {acc:.4f}")
            return acc

    def predict(self, input_data):
        """
        Faz predições em novos dados.
        """
        return self.model.predict(input_data)


if __name__ == "__main__":
    # Parâmetros específicos do LightGBM
    params_lgbm = {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "max_depth": 5,
        "random_state": 42,
        "verbose": -1,
    }

    # Instanciando
    trainer_lgbm = MLTrainer(model_type="lgbm_regressor", params=params_lgbm)

    # Treinando (usando o mesmo dataframe do exemplo anterior)
    trainer_lgbm.train(df=data, target_col="target")

    # Avaliando
    trainer_lgbm.evaluate()
# %%
