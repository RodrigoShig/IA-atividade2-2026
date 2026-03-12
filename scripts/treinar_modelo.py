import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

diretorio_do_script = os.path.dirname(os.path.abspath(__file__))

caminho_csv = os.path.join(diretorio_do_script, "..", "data", "dataset_alunos_evasao.csv")

df = pd.read_csv(caminho_csv)

X = df.drop("status_curso", axis=1)
y = df["status_curso"]

categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(exclude=['object']).columns

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_cols),
        ('num', 'passthrough', numerical_cols)
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
])

model_pipeline.fit(X_train, y_train)

y_pred = model_pipeline.predict(X_test)
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred))

caminho_modelo = os.path.join(diretorio_do_script, "..", "models", "modelo_evasao.joblib")

joblib.dump(model_pipeline, caminho_modelo)
print("\nModelo salvo com sucesso como 'modelo_evasao.joblib'")