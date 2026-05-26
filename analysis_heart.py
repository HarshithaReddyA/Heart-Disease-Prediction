import nbformat
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Step 1: Load the dataset
file_path = r"C:\Users\Harshitha Reddy\OneDrive\Documents\Heart_Disease_Prediction.ipynb"

# Read the notebook file
with open(file_path, "r", encoding="utf-8") as f:
    notebook = nbformat.read(f, as_version=4)

# Extract and execute code cells
globals_dict = {}
for cell in notebook.cells:
    if cell.cell_type == "code":
        exec(cell.source, globals_dict)

# Save DataFrame if found
if "df" in globals_dict:
    df = globals_dict["df"]
    df.to_csv("Heart_Disease_Prediction.csv", index=False)
    print("CSV file saved successfully!")
else:
    print("No DataFrame found in the notebook.")

# Step 2: Load the CSV file for ML processing
csv_file_path = r"C:\Users\Harshitha Reddy\OneDrive\Documents\Heart_Disease_Prediction2.csv"
data = pd.read_csv(csv_file_path)

# Checking for any missing values
data = data.dropna()

# Encode categorical columns
label_encoder = LabelEncoder()
categorical_cols = ['sex', 'education', 'current smoker', 'diabetes']
for col in categorical_cols:
    data[col] = label_encoder.fit_transform(data[col])

# Splitting data into features and target variable
X = data[['sex', 'age', 'education', 'current smoker', 'cigarettes per day', 
          'diabetes', 'total cholesterol', 'heart rate', 'glucose']]
y = data['heart_disease']  # Assuming 'heart_disease' is the target column

# Splitting dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train the Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 4: Evaluate the Model
y_pred = model.predict(X_test)

# Print accuracy and other metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 5: Make predictions on new data
new_data = pd.DataFrame({
    'sex': [1],  # Male: 1, Female: 0 (depending on encoding)
    'age': [50],
    'education': [2],
    'current smoker': [1],
    'cigarettes per day': [20],
    'diabetes': [0],
    'total cholesterol': [250],
    'heart rate': [80],
    'glucose': [100]
})

# Predicting with the model
prediction = model.predict(new_data)
print("Prediction for new data:", "Heart Disease" if prediction[0] == 1 else "No Heart Disease")
