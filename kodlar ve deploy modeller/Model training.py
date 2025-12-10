import pandas as pd
import numpy as np
import joblib
import os
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_absolute_percentage_error
import warnings

warnings.filterwarnings('ignore')

print("--- 🏁 MODEL OPTİMİZASYONU VE FİNAL EĞİTİM 🏁 ---")

# 1. Veri Yükleme
try:
    df = pd.read_csv('cleaned_car_data.csv', delimiter=';')
except FileNotFoundError:
    print("Hata: 'cleaned_car_data.csv' dosyası bulunamadı.")
    exit()

# --- ÖZELLİK MÜHENDİSLİĞİ ---
current_year = df['year'].max() + 1
df['car_age'] = current_year - df['year']
df = df.drop('year', axis=1)

df['km_per_year'] = df['km_driven'] / df['car_age'].replace(0, 1)

top_15_brands = df['brand'].value_counts().index[:15]
df['brand'] = df['brand'].apply(lambda x: x if x in top_15_brands else 'Other')

top_50_models = df['model'].value_counts().index[:50]
df['model'] = df['model'].apply(lambda x: x if x in top_50_models else 'Other_Model')

# Encoding & Dönüşüm
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand', 'model']
df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
df_processed['selling_price'] = np.log1p(df_processed['selling_price'])

# Veri Hazırlığı
X = df_processed.drop('selling_price', axis=1)
y = df_processed['selling_price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ölçeklendirme
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# XGBoost sütun isimlerini kaybetmesin diye DataFrame'e geri çevirelim
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)

# --- MODELLER ---
model_params = {
    "Linear Regression": {
        "model": LinearRegression(),
        "params": {}
    },
    "Random Forest": {
        "model": RandomForestRegressor(random_state=42, n_jobs=-1),
        "params": {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_leaf': [1, 2]
        }
    },
    "XGBoost": {
        "model": XGBRegressor(random_state=42, n_jobs=-1, objective='reg:squarederror'),
        "params": {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 6]
        }
    }
}

results = []
best_mae = float('inf')  # En iyi skoru takip etmek için
champion_model = None  # En iyi modeli saklamak için
champion_name = ""

# --- GRID SEARCH DÖNGÜSÜ ---
for model_name, mp in model_params.items():
    print(f"\n{model_name} için en iyi ayarlar aranıyor...")

    clf = GridSearchCV(mp['model'], mp['params'], cv=3, scoring='neg_mean_absolute_error', n_jobs=-1)
    clf.fit(X_train_scaled, y_train)

    current_best_model = clf.best_estimator_
    print(f"   -> En İyi Parametreler: {clf.best_params_}")

    y_pred_log = current_best_model.predict(X_test_scaled)
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred_log)

    mae = mean_absolute_error(y_test_orig, y_pred_orig)
    r2 = r2_score(y_test_orig, y_pred_orig)
    mape = mean_absolute_percentage_error(y_test_orig, y_pred_orig)

    results.append({
        "Model": model_name,
        "MAE (TL)": mae,
        "MAPE (%)": mape * 100,
        "R2 Score": r2
    })

    # Şampiyonu belirle (En düşük hata)
    if mae < best_mae:
        best_mae = mae
        champion_model = current_best_model
        champion_name = model_name

# --- SONUÇLARI GÖSTER ---
print("\n--- KARŞILAŞTIRMALI SONUÇLAR ---")
results_df = pd.DataFrame(results).sort_values(by="MAE (TL)")
print(results_df.to_markdown(index=False, floatfmt=".2f"))

print(f"\n🏆 KAZANAN MODEL: {champion_name} (MAE: {best_mae:,.0f} TL)")

# --- 💾 KAYIT İŞLEMİ (EKSİK OLAN KISIM BURASIYDI) ---
print("\nDosyalar Kaydediliyor...")
model_file = 'final_model_car_price.pkl'
joblib.dump(champion_model, model_file)
# Tahmin scripti için sütun isimlerini de kaydedelim
joblib.dump(list(X.columns), 'model_columns.pkl')
print(f"✅ '{model_file}' başarıyla oluşturuldu.")

# --- 📊 BONUS: TRADE-OFF ANALİZİ ---
print("\n--- 📊 BONUS: TRADE-OFF ANALİZİ ---")

# 1. MODEL BOYUTU
size_bytes = os.path.getsize(model_file)
size_mb = size_bytes / (1024 * 1024)
print(f"💾 Model Boyutu: {size_mb:.2f} MB")

# 2. TAHMİN HIZI
print("⏱️ Hız testi yapılıyor (1000 tahmin ortalaması)...")
single_sample = X_test_scaled.iloc[[0]]

start_time = time.time()
for _ in range(1000):
    champion_model.predict(single_sample)
end_time = time.time()

avg_latency = ((end_time - start_time) / 1000) * 1000
print(f"⚡ Çıkarım Hızı (Latency): {avg_latency:.4f} ms")