#Dimitris Antoniou - Script ofr DDos Detection in SDN and ML 3.2
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

COMMON_FEATURES = [
    'protocol',
    'pkt_len',
    'dst_port',
    'syn_flag',
    'tcp_window',
    'inter_arrival_time'
]

def get_col(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def load_and_harmonize_public(file_path, max_per_class=50000):
    print(f"[*] Φόρτωση δημόσιου dataset: {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)
    df.columns = df.columns.str.strip()

    # Καθαρισμός άπειρων/ελλιπών τιμών και επαναφορά δεικτών
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    port_col = get_col(df, ['Destination Port', 'Dst Port'])
    pkt_col = get_col(df, ['Packet Length Mean', 'Fwd Packet Length Mean'])
    syn_col = get_col(df, ['SYN Flag Count', 'SYN Flag Cnt'])
    win_col = get_col(df, ['Init_Win_bytes_forward', 'Init Fwd Win Byts'])
    iat_col = get_col(df, ['Flow IAT Mean'])
    proto_col = get_col(df, ['Protocol'])
    label_col = get_col(df, ['Label'])

    harmonized = pd.DataFrame()

    if proto_col is not None:
        harmonized['protocol'] = df[proto_col].astype(int).values
    else:
        harmonized['protocol'] = np.where(df[win_col].values >= 0, 6, 17)

    harmonized['pkt_len'] = df[pkt_col].astype(float).values
    harmonized['dst_port'] = df[port_col].astype(int).values
    harmonized['syn_flag'] = (df[syn_col].values > 0).astype(int)
    harmonized['tcp_window'] = df[win_col].clip(lower=0).astype(int).values
    harmonized['inter_arrival_time'] = (df[iat_col].astype(float).values / 1e6).round(6)

    labels_clean = df[label_col].astype(str).str.strip().str.upper()
    harmonized['label'] = np.where(labels_clean.isin(['BENIGN', 'NORMAL']), 0, 1)

    harmonized = harmonized.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    # Εξισορρόπηση κλάσεων (Random Undersampling)
    df_benign = harmonized[harmonized['label'] == 0]
    df_attack = harmonized[harmonized['label'] == 1]
    n_samples = min(len(df_benign), len(df_attack), max_per_class)

    df_balanced = pd.concat([
        df_benign.sample(n=n_samples, random_state=42),
        df_attack.sample(n=n_samples, random_state=42)
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"[+] Δημόσιο dataset εναρμονίστηκε: {df_balanced.shape[0]} εγγραφές ({n_samples} ανά κλάση)\n")
    return df_balanced

def load_and_harmonize_custom(file_path):
    print(f"[*] Φόρτωση προσαρμοσμένου SDN dataset: {file_path}...")
    df = pd.read_csv(file_path)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    # Εξαγωγή δυαδικής ένδειξης σημαίας SYN (bit 0x02) από το πεδίο tcp_flags
    df['syn_flag'] = ((df['tcp_flags'].astype(int) & 2) > 0).astype(int)

    harmonized = df[COMMON_FEATURES + ['label']].copy().reset_index(drop=True)
    print(f"[+] Custom SDN dataset εναρμονίστηκε: {harmonized.shape[0]} εγγραφές\n")
    return harmonized

if __name__ == "__main__":
    df_public = load_and_harmonize_public("public_dataset.csv", max_per_class=50000)
    df_custom = load_and_harmonize_custom("custom_sdn_dataset.csv")

    # Διαχωρισμός Δημόσιου Dataset: 80% Training, 20% Public Testing
    X_pub = df_public[COMMON_FEATURES].values
    y_pub = df_public['label'].values
    X_pub_train, X_pub_test, y_pub_train, y_pub_test = train_test_split(
        X_pub, y_pub, test_size=0.20, random_state=42, stratify=y_pub
    )

    # Διαχωρισμός Custom SDN Dataset: 70% Hybrid Training, 30% Unseen SDN Validation
    X_cust = df_custom[COMMON_FEATURES].values
    y_cust = df_custom['label'].values
    X_cust_train, X_cust_val, y_cust_train, y_cust_val = train_test_split(
        X_cust, y_cust, test_size=0.30, random_state=42, stratify=y_cust
    )

    # Συνένωση στο Υβριδικό Σύνολο Εκπαίδευσης (Public + Custom SDN)
    X_train = np.vstack([X_pub_train, X_cust_train])
    y_train = np.concatenate([y_pub_train, y_cust_train])

    # Ανακάτεμα του υβριδικού συνόλου εκπαίδευσης
    rng = np.random.default_rng(42)
    shuffle_idx = rng.permutation(len(X_train))
    X_train = X_train[shuffle_idx]
    y_train = y_train[shuffle_idx]

    # Κανονικοποίηση (StandardScaler) αποκλειστικά πάνω στο Training Set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_pub_test)
    X_custom_scaled = scaler.transform(X_cust_val)

    assert not np.isnan(X_train_scaled).any(), "Βρέθηκαν τιμές NaN στο X_train!"
    assert not np.isnan(X_test_scaled).any(), "Βρέθηκαν τιμές NaN στο X_test!"
    assert not np.isnan(X_custom_scaled).any(), "Βρέθηκαν τιμές NaN στο X_custom_val!"

    os.makedirs("processed_data", exist_ok=True)
    np.save("processed_data/X_train.npy", X_train_scaled)
    np.save("processed_data/y_train.npy", y_train)
    np.save("processed_data/X_test.npy", X_test_scaled)
    np.save("processed_data/y_test.npy", y_pub_test)
    np.save("processed_data/X_custom_val.npy", X_custom_scaled)
    np.save("processed_data/y_custom_val.npy", y_cust_val)
    joblib.dump(scaler, "processed_data/scaler.pkl")

    print("==========================================================")
    print("ΟΛΟΚΛΗΡΩΣΗ ΥΒΡΙΔΙΚΗΣ ΠΡΟΕΠΕΞΕΡΓΑΣΙΑΣ & ΚΑΝΟΝΙΚΟΠΟΙΗΣΗΣ")
    print(f"Κοινά Χαρακτηριστικά ({len(COMMON_FEATURES)}): {COMMON_FEATURES}")
    print(f"Hybrid Training Set (80% Pub + 70% SDN): {X_train_scaled.shape}")
    print(f"Public Testing Set (20% Public):         {X_test_scaled.shape}")
    print(f"SDN Validation Set (30% Unseen Custom):  {X_custom_scaled.shape}")
    print("Τα αρχεία αποθηκεύτηκαν στον φάκελο: processed_data/")
    print("==========================================================")