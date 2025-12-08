import pandas as pd
import numpy as np
import joblib


def predict_car_price(new_data):
    """
    Bu fonksiyon, ham araba verisini alır, modelin anlayacağı formata sokar
    ve tahmini fiyatı (TL) döndürür.
    """

    # 1. GEREKLİ DOSYALARI YÜKLE
    try:
        model = joblib.load('final_model_car_price.pkl')
        model_columns = joblib.load('model_columns.pkl')
    except FileNotFoundError:
        return "Hata: Model dosyaları bulunamadı. Lütfen önce modeli eğitin."

    # 2. VERİYİ DATAFRAME'E ÇEVİR
    # Kullanıcıdan gelen tek satırlık veriyi DataFrame yapıyoruz
    input_df = pd.DataFrame([new_data])

    # 3. ÖZELLİK MÜHENDİSLİĞİ (Feature Engineering)
    # Eğitimde ne yaptıysak AYNISINI burada da yapmalıyız.

    # a) Araba Yaşı Hesapla (Şu anki yıl 2021 varsayalım veya dinamik alalım)
    # Eğitim setindeki max yıl 2020 idi, current_year = 2021 yapmıştık.
    current_year = 2021
    input_df['car_age'] = current_year - input_df['year']

    # b) Yıllık Kilometre
    # 0'a bölünme hatasını önlemek için yaş 0 ise 1 yap
    age_safe = input_df['car_age'].copy()
    age_safe[age_safe == 0] = 1
    input_df['km_per_year'] = input_df['km_driven'] / age_safe

    # 4. KATEGORİK İŞLEMLER (One-Hot Encoding Simülasyonu)
    # Burası kritik: Model 80 tane sütun bekliyor (brand_Maruti, fuel_Diesel vs.)
    # Bizim elimizde sadece ham "Maruti", "Diesel" var.

    # Önce boş bir DataFrame oluştur, sütunları modelin bildiği sütunlar olsun
    processed_df = pd.DataFrame(columns=model_columns)

    # Boş satıra 0'ları doldur
    processed_df.loc[0] = 0

    # Sayısal değerleri yerine koy
    processed_df['km_driven'] = input_df['km_driven']
    processed_df['car_age'] = input_df['car_age']
    processed_df['km_per_year'] = input_df['km_per_year']

    # Kategorik değerleri işaretle (Manuel One-Hot Encoding)
    # Örnek: Eğer gelen marka 'Honda' ise, 'brand_Honda' sütununu 1 yap.

    categorical_cols = ['fuel', 'seller_type', 'transmission', 'owner', 'brand', 'model']

    for col in categorical_cols:
        val = input_df.iloc[0][col]  # Örn: "Diesel"
        col_name = f"{col}_{val}"  # Örn: "fuel_Diesel"

        # Eğer bu sütun modelin tanıdığı sütunlar içindeyse 1 yap
        if col_name in processed_df.columns:
            processed_df[col_name] = 1
        else:
            # Eğer model bu markayı/modeli eğitimde hiç görmediyse (veya 'Other' grubundaysa)
            # Hiçbir şeyi 1 yapma (Hepsi 0 kalsın -> Bu 'Other' demektir)
            pass

    # 5. TAHMİN YAP
    # Model logaritmik tahmin yapıyordu
    log_prediction = model.predict(processed_df)

    # 6. GERÇEK FİYATA DÖN (Log -> TL)
    price_tl = np.expm1(log_prediction)[0]

    return price_tl


# --- TEST ETME ---
if __name__ == "__main__":
    print("--- 2. EL ARABA FİYAT TAHMİN ROBOTU ---")

    # ÖRNEK ARABA: 2015 Model, Dizel, Manuel, Honda City (Eğitimde var mıydı bakalım)
    sample_car = {
        'year': 2015,
        'km_driven': 80000,
        'fuel': 'Diesel',
        'seller_type': 'Individual',
        'transmission': 'Manual',
        'owner': 'First Owner',
        'brand': 'Honda',
        'model': 'City i DTEC VX'
        # Tam model ismini tutturmak zor olabilir, eğitimdekiyle eşleşmezse 'Other' muamelesi görür.
    }

    fiyat = predict_car_price(sample_car)

    print(f"\nGirilen Araç Özellikleri:\n {sample_car}")
    print(f"\nTAHMİNİ FİYAT: {fiyat:,.0f} TL")