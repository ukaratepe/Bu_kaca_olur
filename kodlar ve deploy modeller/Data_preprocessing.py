import pandas as pd
import numpy as np

# Veri setini yükle
file_path = 'cleaned_car_data.csv'
try:
    df = pd.read_csv(file_path, delimiter=';')
    print(f"'{file_path}' başarıyla yüklendi. Orijinal boyut: {df.shape}")
    print("-" * 30)

    # --- 1. ÖZELLİK MÜHENDİSLİĞİ (Feature Engineering) ---
    print("\nAdım 1: Özellik Mühendisliği (Feature Engineering) başlıyor...")

    # 'car_age' (Araba Yaşı) özelliğini oluşturma
    current_year = df['year'].max() + 1
    df['car_age'] = current_year - df['year']

    # Artık 'year' sütununa ihtiyacımız yok
    df = df.drop('year', axis=1)

    print(f"'car_age' sütunu oluşturuldu (Hesaplama yılı: {current_year}).")
    print(f"'year' sütunu silindi.")

    # --- 2. KATEGORİK VERİLERİ DÖNÜŞTÜRME (Encoding) ---
    print("\nAdım 2: Kategorik Verileri Dönüştürme (Encoding) başlıyor...")

    # A) Yüksek Kardinaliteli Sütunların Ele Alınması

    # 'model' sütununu silme (Çok fazla benzersiz değer var)
    df = df.drop('model', axis=1)
    print(f"'model' sütunu (yüksek kardinalite nedeniyle) silindi.")

    # 'brand' sütununu ele alma
    # En sık görülen 10 markayı bul
    top_10_brands = df['brand'].value_counts().index[:10]

    # Bu 10 marka dışındaki tüm markaları 'Other' olarak işaretle
    df['brand'] = df['brand'].apply(lambda x: x if x in top_10_brands else 'Other')
    print(f"'brand' sütunundaki ilk 10 marka dışındakiler 'Other' olarak gruplandı.")

    # B) Kalan Tüm Kategorik Sütunları One-Hot Encoding ile Dönüştürme

    # Kalan kategorik sütunları (object tipindekiler) bul
    categorical_cols = df.select_dtypes(include='object').columns

    # 'pd.get_dummies()' bu sütunları otomatik olarak bulur ve
    # 'transmission_Manual', 'fuel_Petrol' gibi 0/1 içeren sütunlara dönüştürür.
    df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

    print(f"Kalan kategorik sütunlar One-Hot Encoding ile sayısala dönüştürüldü.")

    # --- 3. HEDEF DEĞİŞKENİ (selling_price) DÖNÜŞTÜRME ---
    print("\nAdım 3: Hedef Değişkeni (selling_price) Dönüştürme başlıyor...")

    # Fiyat dağılımı sağa çarpık (right-skewed) olduğu için logaritmik dönüşüm uyguluyoruz.
    df_processed['selling_price'] = np.log1p(df_processed['selling_price'])

    print(f"'selling_price' sütununa np.log1p (logaritmik) dönüşüm uygulandı.")

    # --- SONUÇ ---
    print("-" * 30)
    print("\nVeri Ön İşleme Tamamlandı.")
    print(f"Yeni veri setinin boyutu: {df_processed.shape}")

    # İşlenmiş veriyi yeni bir CSV dosyasına kaydet
    output_filename = 'preprocessed_car_data.csv'
    # Bu satır dosyayı oluşturacaktır:
    df_processed.to_csv(output_filename, index=False, sep=';')

    print(f"\nİşlenmiş veri başarıyla '{output_filename}' dosyasına kaydedildi.")

except FileNotFoundError:
    print(
        f"Hata: '{file_path}' dosyası bulunamadı. 'cleaned_car_data.csv' dosyasının projenizle aynı klasörde olduğundan emin olun.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")