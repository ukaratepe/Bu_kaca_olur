import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

file_path = 'cleaned_car_data.csv'
try:
    df = pd.read_csv(file_path, delimiter=';')
    print(f"'{file_path}' başarıyla yüklendi.")
    print("-" * 30)

    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi']=100

    print("\n--- Sayısal vs. Hedef Değişken Analizi (Scatter Plot) ---")

    numeric_features=['year', 'km_driven']

    for col in numeric_features:
        print(f"\nAnaliz ediliyor: {col} vs. selling_price")

        # regplot, bir saçılım grafiği üzerine regresyon doğrusu çizer.
        # Bu, trendi görmek için harikadır.
        plt.figure(figsize=(10, 6))
        sns.regplot(data=df, x=col, y='selling_price',
                    scatter_kws={'alpha': 0.3, 's': 10},  # noktaları yarı-saydam ve küçük yap
                    line_kws={'color': 'red'})  # regresyon doğrusunu kırmızı yap

        plt.title(f'{col} vs. selling_price İlişkisi', fontsize=14)
        plt.xlabel(col, fontsize=12)
        plt.ylabel('Satış Fiyatı (selling_price)', fontsize=12)

        # Grafiği kaydet
        plt.tight_layout()
        plot_filename = f'bivariate_scatter_{col}_vs_price.png'
        plt.savefig(plot_filename)
        print(f"'{plot_filename}' dosyası kaydedildi.")
        plt.close()

    print("-" * 30)
    print("\n--- Kategorik vs. Hedef Değişken Analizi (Box Plot) ---")

    # --- 2. KATEGORİK vs. HEDEF (selling_price) ANALİZİ ---

    # Düşük kardinaliteli kategorik sütunlar
    categorical_features = ['fuel', 'seller_type', 'transmission']

    for col in categorical_features:
        print(f"\nAnaliz ediliyor: {col} vs. selling_price")

        # Fiyatı logaritmik ölçekte göstermek (y_log=True)
        # fiyat dağılımı çok çarpık (skewed) olduğu için kutu grafiklerini daha okunaklı hale getirir.

        # Kategorileri, medyan fiyata göre sıralayalım
        median_prices = df.groupby(col)['selling_price'].median().sort_values()

        plt.figure(figsize=(10, 6))
        # order=median_prices.index ile kutuları medyan fiyata göre sıralı çiz
        sns.boxplot(data=df, x=col, y='selling_price', order=median_prices.index)

        # Y eksenini logaritmik ölçeğe al, çünkü fiyat dağılımı sağa çarpıktı (univariate analizden biliyoruz)
        # Bu, aykırı değerlerin grafiği sıkıştırmasını engeller ve karşılaştırmayı kolaylaştırır.
        plt.yscale('log')

        plt.title(f'{col} vs. Satış Fiyatı (Log Ölçek)', fontsize=14)
        plt.xlabel(col, fontsize=12)
        plt.ylabel('Satış Fiyatı (selling_price - Log Ölçek)', fontsize=12)
        plt.xticks(rotation=45)

        # Grafiği kaydet
        plt.tight_layout()
        plot_filename = f'bivariate_boxplot_{col}_vs_price.png'
        plt.savefig(plot_filename)
        print(f"'{plot_filename}' dosyası kaydedildi.")
        plt.close()

    # --- 'owner' sütunu için özel sıralı analiz ---
    print(f"\nAnaliz ediliyor: owner vs. selling_price")
    # 'owner' sütununu mantıksal bir sıraya koyalım
    owner_order = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car']

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='owner', y='selling_price', order=owner_order)
    plt.yscale('log')  # Log ölçek

    plt.title(f'owner vs. Satış Fiyatı (Log Ölçek)', fontsize=14)
    plt.xlabel('Sahip Durumu (owner)', fontsize=12)
    plt.ylabel('Satış Fiyatı (selling_price - Log Ölçek)', fontsize=12)
    plt.xticks(rotation=45)

    # Grafiği kaydet
    plt.tight_layout()
    plot_filename = f'bivariate_boxplot_owner_vs_price.png'
    plt.savefig(plot_filename)
    print(f"'{plot_filename}' dosyası kaydedildi.")
    plt.close()

    # --- 'brand' sütunu (Yüksek Kardinalite) için Top 15 analizi ---
    print(f"\nAnaliz ediliyor: brand vs. selling_price (En Sık Görülen 15 Marka)")
    TOP_N = 15

    # En sık görülen 15 markayı bul
    top_n_brands = df['brand'].value_counts().index[:TOP_N]

    # Veri setini sadece bu markaları içerecek şekilde filtrele
    df_top_n_brands = df[df['brand'].isin(top_n_brands)]

    # Bu Top 15 markayı medyan fiyatlarına göre sırala
    brand_median_prices = df_top_n_brands.groupby('brand')['selling_price'].median().sort_values()

    plt.figure(figsize=(15, 8))
    # order=brand_median_prices.index ile markaları medyan fiyata göre sıralı çiz
    sns.boxplot(data=df_top_n_brands, x='brand', y='selling_price', order=brand_median_prices.index)
    plt.yscale('log')  # Log ölçek

    plt.title(f'En Sık Görülen {TOP_N} Marka vs. Satış Fiyatı (Log Ölçek)', fontsize=14)
    plt.xlabel('Marka (brand)', fontsize=12)
    plt.ylabel('Satış Fiyatı (selling_price - Log Ölçek)', fontsize=12)
    plt.xticks(rotation=45)

    # Grafiği kaydet
    plt.tight_layout()
    plot_filename = f'bivariate_boxplot_brand_top15_vs_price.png'
    plt.savefig(plot_filename)
    print(f"'{plot_filename}' dosyası kaydedildi.")
    plt.close()

    print("-" * 30)
    print("\nÇift değişkenli analiz (Bivariate Analysis) tamamlandı.")

except FileNotFoundError:
    print(f"Hata: '{file_path}' dosyası bulunamadı.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")