import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
import joblib
import os
import time
import joblib

warnings.filterwarnings('ignore')

print("--- MODEL OPTİMİZASYONU: GRID SEARCH & FEATURE SELECTION ---")

# 1. Veri Yükleme
df = pd.read_csv('cleaned_car_data.csv', delimiter=';')

# --- ÖZELLİK MÜHENDİSLİĞİ ---

# A) Araba Yaşı
current_year = df['year'].max() + 1
df['car_age'] = current_year - df['year']
df = df.drop('year', axis=1)

# B) Yıllık Kilometre (Sinyal Güçlendirici)
df['km_per_year'] = df['km_driven'] / df['car_age'].replace(0, 1)

# C) MARKALAR (Top 15 - Gürültü Azaltma)
top_15_brands = df['brand'].value_counts().index[:15]
df['brand'] = df['brand'].apply(lambda x: x if x in top_15_brands else 'Other')

# D) MODELLER (Top 50 - Altın Orta Yol)
# Tüm modelleri alıp overfitting yapmak yerine sadece en yaygın 50 tanesini alıyoruz.
top_50_models = df['model'].value_counts().index[:50]
df['model'] = df['model'].apply(lambda x: x if x in top_50_models else 'Other_Model')

print("Özellik mühendisliği tamamlandı (Top 15 Brand, Top 50 Model).")

# One-Hot Encoding
categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand', 'model']
df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

# Hedef Değişken Logaritması
df_processed['selling_price'] = np.log1p(df_processed['selling_price'])

# Veriyi Hazırla
X = df_processed.drop('selling_price', axis=1)
y = df_processed['selling_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Eğitim Verisi Boyutu: {X_train.shape}")
print("-" * 30)

# --- GRID SEARCH (EN İYİ PARAMETRELERİ BULMA) ---
print("En iyi model ayarları aranıyor (Bu işlem 1-2 dakika sürebilir)...")

# Denenecek Parametreler
param_grid = {
    'n_estimators': [100, 200],       # Ağaç sayısı
    'max_depth': [10, 20, None],      # Ağaç derinliği (Ezberlemeyi kontrol eder)
    'min_samples_split': [2, 5, 10],  # Bölünme hassasiyeti
    'min_samples_leaf': [1, 2, 4]     # Yaprak hassasiyeti
}

# Modeli Tanımla
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

# Arama Motorunu Başlat (3 katlı doğrulama ile)
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid,
                           cv=3, n_jobs=-1, verbose=1, scoring='neg_mean_absolute_error')

grid_search.fit(X_train, y_train)

# En iyi modeli al
best_rf = grid_search.best_estimator_

print("\nEN İYİ PARAMETRELER BULUNDU:")
print(grid_search.best_params_)

# --- DEĞERLENDİRME ---
y_pred_log = best_rf.predict(X_test)

# Geri Dönüşüm
y_test_orig = np.expm1(y_test)
y_pred_orig = np.expm1(y_pred_log)

mae = mean_absolute_error(y_test_orig, y_pred_orig)
r2 = r2_score(y_test_orig, y_pred_orig)

print("\n--- OPTİMİZE EDİLMİŞ MODEL SONUÇLARI ---")
print(f"R-Kare (R2) Skoru: {r2:.4f}")
print(f"Ortalama Hata (MAE): {mae:,.0f} TL")

print("\n--- 8. & 9. BONUS: DEPLOYMENT VE OPTİMİZASYON ANALİZİ ---")

# --- A) MODELİ KAYDETME (Save Model in Reproducible Format) ---
# Modeli 'pickle' formatında (joblib kütüphanesi ile) sıkıştırarak kaydediyoruz.
model_filename = 'final_model_car_price.pkl'
joblib.dump(best_rf, model_filename)

print(f"1. Model Kaydedildi: '{model_filename}' dosyası oluşturuldu.")
print("   (Bu dosya artık Flask/Django/Streamlit gibi uygulamalarda kullanılabilir.)")

# --- B) BOYUT ANALİZİ (Size Analysis) ---
model_size_bytes = os.path.getsize(model_filename)
model_size_mb = model_size_bytes / (1024 * 1024)
print(f"2. Model Boyutu: {model_size_mb:.2f} MB")

# --- C) HIZ (LATENCY) TESTİ (Inference Efficiency) ---
# Canlı sistemlerde modelin ne kadar hızlı cevap verdiği kritiktir.
# Tek bir tahminin süresini ölçelim.

# Rastgele bir örnek seç (Test setinden)
single_sample = X_test.iloc[[0]]

start_time = time.time()
# 1000 kez tahmin yapıp ortalamasını alalım (daha hassas ölçüm için)
for _ in range(1000):
    best_rf.predict(single_sample)
end_time = time.time()

avg_latency_ms = ((end_time - start_time) / 1000) * 1000 # milisaniye cinsinden
print(f"3. Çıkarım Hızı (Inference Latency): {avg_latency_ms:.4f} ms (milisaniye)")
print("   (Bu, bir kullanıcının 'Fiyatı Gör' butonuna bastığında bekleme süresidir.)")

# --- D) TRADE-OFF ANALİZİ (Accuracy vs Speed) ---
# Raporunuza eklenecek yorum:
print("\n--- RAPOR İÇİN NOTLAR (TRADE-OFF ANALİZİ) ---")
print(f"Modelimiz {model_size_mb:.2f} MB boyutunda ve yaklaşık {avg_latency_ms:.2f} ms hızında çalışıyor.")
print("Lineer Regresyon modelimiz daha hızlıydı (< 0.1 ms) ve daha küçüktü (< 1 KB),")
print("ancak hata payı (MAE) 163.000 TL idi.")
print(f"Random Forest modelimiz ise {mae:,.0f} TL hata payı sunuyor.")
print("SONUÇ: 45.000 TL'lik doğruluk kazancı için, birkaç MB boyut ve birkaç milisaniye gecikme kabul edilebilir bir maliyettir.")

# --- E) PRUNING (BUDAMA) AÇIKLAMASI ---
# Grid Search parametrelerindeki 'max_depth' aslında bir 'Pre-Pruning' (Ön Budama) işlemidir.
best_params = grid_search.best_params_
if best_params.get('max_depth') is not None:
    print(f"\n4. Optimizasyon (Pruning):")
    print(f"   Modelde 'max_depth={best_params['max_depth']}' kullanılarak ağaçların sonsuza kadar büyümesi engellenmiştir.")
    print("   Bu bir 'Structured Pruning' (Yapısal Budama) yöntemidir ve modelin boyutunu küçültüp hızını artırır.")



# Eğitimde kullandığımız sütunların listesini kaydediyoruz
model_columns = list(X_train.columns)
joblib.dump(model_columns, 'model_columns.pkl')

print("Sütun isimleri 'model_columns.pkl' olarak kaydedildi.")