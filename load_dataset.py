# CAD Prediction using Machine Learning

import pandas as pd
import matplotlib.pyplot as plt
import joblib
from seaborn import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load Dataset
df = pd.read_csv(
    "datasets/heart.csv",
    na_values="?",
    header=0
)
print("Dataset loaded successfully!")
print("Column names:", df.columns.tolist())
print("First row:", df.iloc[0].tolist())

# Step 2: Prepare Features and Target
y = (df["num"] > 0).astype(int)

X = df.drop(columns=["num", "id", "dataset"])


# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Step 4: Identify Numerical and Categorical Columns
numerical_cols = X_train.select_dtypes(include="number").columns
categorical_cols = X_train.select_dtypes(exclude="number").columns


# Step 5: Create Preprocessing Function
def make_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])


# Step 6: Create Machine Learning Models
models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("scaler", StandardScaler(with_mean=False)),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ]),

    "SVM": Pipeline([
        ("preprocessor", make_preprocessor()),
        ("scaler", StandardScaler(with_mean=False)),
        ("classifier", SVC(kernel="rbf"))
    ])
}


# Step 7: Train and Evaluate Models
accuracies = {}

for name, model in models.items():

    model.fit(X_train, y_train)
    if name == "SVM":
        joblib.dump(model, "svm_model.pkl ")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    accuracies[name] = accuracy

    print("\n", name, "RESULTS")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))


# Step 8: Compare Model Accuracies
plt.figure(figsize=(9, 5))

plt.bar(accuracies.keys(), accuracies.values())

plt.title("CAD Prediction - Model Accuracy Comparison")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.show()
