import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("CIC_IDS_2017_Cleaned.csv")

# Φιλτράρουμε τις πολύ σπάνιες επιθέσεις (<1000)
label_counts = df['Label'].value_counts()
valid_labels = label_counts[label_counts > 1000].index
df = df[df['Label'].isin(valid_labels)]
print(f"Φορτώθηκαν {df.shape[0]} γραμμές (ΟΛΟΚΛΗΡΟ το dataset).\n")

X = df.drop(columns=['Label'])
y = df['Label']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("Train / Test Split σε όλα τα δεδομένα")
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"Δεδομένα Εκπαίδευσης: {X_train.shape[0]} γραμμές!")
print(f"Δεδομένα Ελέγχου: {X_test.shape[0]} γραμμές!\n")

#Κανονικοποίηση
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Σενάριο Α (Train/Validation)
X_tr, X_val, y_tr, y_val = train_test_split(X_train_scaled, y_train, test_size=0.2, random_state=42, stratify=y_train)

test_fold = np.zeros(X_train_scaled.shape[0])
test_fold[:X_tr.shape[0]] = -1 
ps = PredefinedSplit(test_fold=test_fold)

# Ορισμός Αλγορίθμων 
models = {
    "Logistic Regression": {
        "model": LogisticRegression(max_iter=2000, random_state=42, class_weight='balanced', n_jobs=-1),
        "params": {'C': [1, 10]} 
    },
    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        "params": {'max_depth': [None, 15], 'min_samples_split': [5]}
    },
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
        "params": {'n_estimators': [50], 'max_depth': [15]}
    }
}

# Συνάρτηση Αξιολόγησης 
def evaluate_model(name, scenario, grid_search, X_test, y_test):
    print(f"\n[{scenario}] Καλύτερες παραμετροι: {grid_search.best_params_}")
    y_pred = grid_search.predict(X_test)
    
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("-" * 50)

# Εκπαίδευση 

for name, m in models.items():
    print(f">>> Αλγόριθμος: {name} <<<")
    
    # ΣΕΝΑΡΙΟ Α (Train/Validation)
    print("Τρέχει Σενάριο Α (Validation Split)...")
    clf_split = GridSearchCV(m["model"], m["params"], cv=ps, scoring='f1_macro', n_jobs=-1)
    
    X_combined = np.vstack((X_tr, X_val))
    y_combined = np.hstack((y_tr, y_val))
    clf_split.fit(X_combined, y_combined)
    evaluate_model(name, "Σενάριο A", clf_split, X_test_scaled, y_test)
    
    # ΣΕΝΑΡΙΟ Β (Cross Validation)
    print("Τρέχει Σενάριο Β (5-Fold CV)...")
    clf_cv = GridSearchCV(m["model"], m["params"], cv=3, scoring='f1_macro', n_jobs=-1)
    clf_cv.fit(X_train_scaled, y_train)
    evaluate_model(name, "Σενάριο Β", clf_cv, X_test_scaled, y_test)
