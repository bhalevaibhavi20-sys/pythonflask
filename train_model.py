import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load the dataset
df = pd.read_csv("dataset/practice_marks_v3.csv")
print(df.head())

# X = inputs, y = the value to predict
X = df[["subject", "ct1", "ct2", "study_hours", "attendance",
        "prev_year_marks", "assignment"]]
y = df["final"]

# 80% of students for training, 20% for testing
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_index, test_index = next(splitter.split(X, y, groups=df["student_code"]))

X_train, X_test = X.iloc[train_index], X.iloc[test_index]
y_train, y_test = y.iloc[train_index], y.iloc[test_index]

print("Training rows:", X_train.shape)
print("Testing rows:", X_test.shape)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

prepare = ColumnTransformer(
    [("subject", OneHotEncoder(handle_unknown="ignore"), ["subject"])],
    remainder="passthrough"
)

model = Pipeline([("prepare", prepare), ("regression", LinearRegression())])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("RMSE:", round(root_mean_squared_error(y_test, predictions), 2))
print("R2:", round(r2_score(y_test, predictions), 2))
import joblib

joblib.dump(model, "model/marks_model.pkl")
print("Model saved")

# Try one student
sample = pd.DataFrame([{
    "subject": "NIS", "ct1": 22, "ct2": 24, "study_hours": 3,
    "attendance": 80, "prev_year_marks": 70, "assignment": 20
}])

loaded = joblib.load("model/marks_model.pkl")
result = loaded.predict(sample)[0]
print("Predicted final out of 70:", round(min(max(result, 0), 70), 1))