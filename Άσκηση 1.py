import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# ΦΟΡΤΩΣΗ  ΔΕΔΟΜΕΝΩΝ
folder_path = r"C:\Users\User\OneDrive\Desktop\Εργασία Εξόρυξης Δεδομένων 1100632-1100747"
all_files = glob.glob(os.path.join(folder_path, "*.csv"))

print(f"Βρέθηκαν {len(all_files)} CSV αρχεία. \n")

df_list = []
for file in all_files:
    print(f"Φόρτωση: {os.path.basename(file)}...")
    temp_df = pd.read_csv(file)
    df_list.append(temp_df)

df = pd.concat(df_list, ignore_index=True)

# Αφαίρεση κενών από τα ονόματα των στηλών
df.columns = df.columns.str.strip()

if 'Label' in df.columns:
    df['Label'] = df['Label'].str.replace('\ufffd', '-', regex=False)

print(f"\nΑρχικό σχήμα: {df.shape[0]} γραμμές, {df.shape[1]} στήλες\n")

# ΚΑΘΑΡΙΣΜΟΣ ΔΕΔΟΜΕΝΩΝ

# Αφαίρεση διπλότυπων
df = df.drop_duplicates()
# Αντικατάσταση άπειρων τιμών (inf) με NaN
df = df.replace([np.inf, -np.inf], np.nan)
# Διαγραφή γραμμών με NaN
df = df.dropna()

print(f"Τελικό σχήμα μετά τον πλήρη καθαρισμό: {df.shape[0]} γραμμές, {df.shape[1]} στήλες\n")

# ΒΑΣΙΚΗ ΔΟΜΗ ΚΑΙ ΜΕΤΑΒΛΗΤΗ ΣΤΟΧΟΣ

print("Τύποι Δεδομένων  ")
print(df.dtypes.head(100))

print("\nΑνάλυση Μεταβλητής Στόχου (Label) ")
print("Ποσοστιαία κατανομή:")
print(df['Label'].value_counts(normalize=True) * 100)

# ΠΛΗΡΗΣ ΣΤΑΤΙΣΤΙΚΗ ΑΝΑΛΥΣΗ 
print("\n Υπολογισμός Πλήρων Στατιστικών ")
numeric_df = df.select_dtypes(include=[np.number])

# Εξαγωγή όλων των στατιστικών σε CSV
stats = numeric_df.describe().T
stats.to_csv("all_statistics.csv")
print("Τα στατιστικά για ΟΛΕΣ τις στήλες αποθηκεύτηκαν στο: 'all_statistics.csv'")

# Συσχετίσεις μεταξύ των ΣΤΑΤΙΣΤΙΚΩΝ μεγεθών
plt.figure(figsize=(8, 6))
stats_no_count = stats.drop(columns=['count']) 
sns.heatmap(stats_no_count.corr(), annot=True, cmap='viridis', fmt=".2f")
plt.title('Συσχέτιση Μεταξύ των Στατιστικών Μεγεθών')
plt.show()

# ΠΛΗΡΕΙΣ ΣΥΣΧΕΤΙΣΕΙΣ 
print("\n Υπολογισμός Πίνακα Συσχετίσεων Χαρακτηριστικών ")
full_corr_matrix = numeric_df.corr()
full_corr_matrix.to_csv("all_correlations.csv")
print("Ο πλήρης πίνακας συσχετίσεων (78x78) αποθηκεύτηκε στο: 'all_correlations.csv'")

# Δημιουργία Heatmap για ένα υποσύνολο ώστε να είναι ευανάγνωστο στην οθόνη
corr_features = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets', 
                 'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 
                 'Fwd Packet Length Max', 'Bwd Packet Length Max']
plt.figure(figsize=(10, 8))
sns.heatmap(df[corr_features].corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Πίνακας Συσχέτισης Βασικών Χαρακτηριστικών')
plt.show()

# ΓΡΑΦΙΚΕΣ ΠΑΡΑΣΤΑΣΕΙΣ 
features_to_plot = ['Flow Duration', 'Total Fwd Packets', 'Total Length of Fwd Packets', 'Fwd Packet Length Max']
plt.figure(figsize=(10, 5))
sns.boxplot(data=df[features_to_plot])
plt.yscale('log') 
plt.title('Κατανομή & Ακραίες Τιμές (Boxplots με Log Scale)')
plt.xticks(rotation=15)
plt.show()

# αποθήκευση ιστογραμμάτων για ΟΛΕΣ τις στήλες
print("\n Δημιουργία Γραφημάτων για κάθε στήλη ")
plots_folder = "All_Plots"
if not os.path.exists(plots_folder):
    os.makedirs(plots_folder)

# Δείγμα 100.000 γραμμών για ταχύτητα στα γραφήματα
sample_df = numeric_df.sample(n=100000, random_state=42) if numeric_df.shape[0] > 100000 else numeric_df

print(f"Γίνεται αποθήκευση των ιστογραμμάτων στον φάκελο '{plots_folder}'")
for col in sample_df.columns:
    safe_col_name = col.replace("/", "_").replace("\\", "_").replace(" ", "_")
    plt.figure(figsize=(6, 4))
    sns.histplot(sample_df[col], bins=30, log_scale=(False, True)) 
    plt.title(f'Κατανομή: {col}')
    plt.ylabel('Συχνότητα (Log Scale)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_folder, f"{safe_col_name}.png"))
    plt.close()

#ΕΠΙΛΟΓΗ ΧΑΡΑΚΤΗΡΙΣΤΙΚΩΝ 
print("\n Επιλογή Χαρακτηριστικών (Feature Selection) ")
# Αφαιρούμε στήλες με συσχέτιση ~1.00 για μείωση πλεονασμού
columns_to_drop = ['Total Backward Packets', 'Total Length of Bwd Packets']
df = df.drop(columns=columns_to_drop, errors='ignore')

print(f"Αφαιρέθηκαν επιτυχώς οι στήλες: {columns_to_drop}")
print(f"Το τελικό σχήμα των δεδομένων  είναι: {df.shape[0]} γραμμές και {df.shape[1]} στήλες\n")

# Αποθηκεύουμε το καθαρό DataFrame σε ένα νέο αρχείο.
df.to_csv("CIC_IDS_2017_Cleaned.csv", index=False)