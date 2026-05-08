import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# ==========================================
# 1. LOAD EXCEL FILE
# ==========================================

file_path = r"/Users/karth/Downloads/road_accident_dataset_india.xlsx"

xls = pd.ExcelFile(file_path)

print("\n📂 Available Sheets:")
print(xls.sheet_names)

# ==========================================
# 2. FIND VALID SHEET (AUTO DETECT)
# ==========================================

df = None

for sheet in xls.sheet_names:
    temp = pd.read_excel(file_path, sheet_name=sheet)

    # Check if it's NOT pivot table
    if not ('Unnamed: 0' in temp.columns and 'Unnamed: 1' in temp.columns):
        df = temp
        print(f"\n✅ Using Sheet: {sheet}")
        break

# If no valid sheet found
if df is None:
    print("\n❌ ERROR: No valid dataset sheet found!")
    sys.exit()

print("\n===== DATA PREVIEW =====")
print(df.head())

# ==========================================
# 3. CLEAN DATA
# ==========================================

df.columns = df.columns.str.strip()

# ==========================================
# 4. ENCODING CATEGORICAL DATA
# ==========================================

categorical_cols = [
    'State','Road_Type','Weather','Light_Condition',
    'Traffic_Density','Vehicle_Type','Speed_Level',
    'Driver_Age_Group','Alcohol_Involved',
    'Road_Condition','Time_Slot'
]

for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# ==========================================
# 5. FEATURES & TARGET
# ==========================================

required_features = [
    'Year','Month','State','Road_Type','Weather',
    'Light_Condition','Traffic_Density','Vehicle_Type',
    'Speed_Level','Driver_Age_Group','Alcohol_Involved',
    'Casualties','Road_Condition','Time_Slot'
]

# keep only available columns
X = df[[col for col in required_features if col in df.columns]]

y = df['Accident_Severity']

# fill missing values
X = X.fillna(0)
y = y.fillna(0)

# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# 7. MODEL TRAINING
# ==========================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print("\n==========================")
print("🤖 MODEL ACCURACY")
print(f"{acc*100:.2f}%")
print("==========================\n")

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

plt.figure(figsize=(10,5))
feat_imp = pd.Series(model.feature_importances_, index=X.columns)
feat_imp.sort_values().plot(kind='barh')
plt.title("Feature Importance")
plt.tight_layout()
plt.show()

# ==========================================
# 9. CHARTS
# ==========================================

if 'State' in df.columns:
    plt.figure(figsize=(10,5))
    df['State'].value_counts().head(10).plot(kind='bar')
    plt.title("Top Accident States")
    plt.tight_layout()
    plt.show()

if 'Weather' in df.columns:
    plt.figure(figsize=(6,6))
    df['Weather'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title("Weather Impact")
    plt.ylabel("")
    plt.show()

if 'Road_Type' in df.columns:
    plt.figure(figsize=(8,4))
    df['Road_Type'].value_counts().plot(kind='bar', color='green')
    plt.title("Road Type vs Accidents")
    plt.show()

if 'Time_Slot' in df.columns:
    plt.figure(figsize=(8,4))
    df['Time_Slot'].value_counts().plot(kind='bar', color='purple')
    plt.title("Time Slot Impact")
    plt.show()

print("\n✅ AccidentZone AI completed successfully!")