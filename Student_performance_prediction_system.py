print("Hello World!")
print("Student performance prediction system")
import pandas as pd

df = pd.read_csv("dataset/student-mat.csv", sep=";")

print(df.drop(columns=["G3"]).columns.tolist())
