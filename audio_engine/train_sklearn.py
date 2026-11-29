import mlflow
import mlflow.sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

from donnees import charger_donnees

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("cardio-benchmark")

X_train, X_test, _, _, y_train, y_test = charger_donnees()


def evaluer_et_enregistrer(nom, modele, params):
    with mlflow.start_run(run_name=nom):
        modele.fit(X_train, y_train)
        y_pred = modele.predict(X_test)

        # classe 1 = pathologique, le recall se calcule sur elle
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_params(params)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1", f1)
        mlflow.sklearn.log_model(modele, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])

        print(nom)
        print("  accuracy :", round(acc, 3), "| recall :", round(rec, 3),
              "| f1 :", round(f1, 3))
        print("  matrice de confusion :")
        print(confusion_matrix(y_test, y_pred))


# 1. Decision Tree
params_dt = {"max_depth": 8, "class_weight": "balanced"}
arbre = DecisionTreeClassifier(max_depth=8, class_weight="balanced",
                               random_state=42)
evaluer_et_enregistrer("decision_tree", arbre, params_dt)

# 2. SVM noyau RBF (on normalise les features avant)
params_svm = {"kernel": "rbf", "C": 1.0, "class_weight": "balanced"}
svm = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, class_weight="balanced")
)
evaluer_et_enregistrer("svm_rbf", svm, params_svm)

