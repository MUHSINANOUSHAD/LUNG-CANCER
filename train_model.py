import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
import joblib

# Load dataset
df = pd.read_csv("lung_cancer_examples.csv")

# Remove unwanted columns
df.drop(['Name', 'Surname'], axis=1, inplace=True)

# Features and target
X = df.iloc[:, :-1]
Y = df.iloc[:, -1]

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Scaling
scaler = MinMaxScaler()

x_train = scaler.fit_transform(x_train)

# Train model
model = SVC(kernel='linear')

model.fit(x_train, y_train)

# Save model + scaler
joblib.dump(model, "lung_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model trained and saved successfully!")