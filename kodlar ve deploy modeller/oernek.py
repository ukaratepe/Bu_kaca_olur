import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Veri setini yükle
file_path = 'cleaned_car_data.csv'
try:
    df = pd.read_csv(file_path, delimiter=';')
    print(f"'{file_path}' başarıyla yüklendi.")
    print("-" * 30)

    # Görsel stil ayarı
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 100  # Çözünürlüğü artır

    # --- 1. SAYISAL DEĞİŞKEN ANALİZİ ---
    # Hedef değişken 'selling_price' dahil
    numeric_cols = ['selling_price', 'year', 'km_driven']

    print("\n--- Sayısal Değişkenlerin İstatistikleri ---")
    # Sayısal sütunlar için temel istatistikler
    # 'year' bir sayı olsa da, kategorik gibi de düşünülebilir, ama describe() görmek faydalıdır.
    print(df[numeric_cols].describe().to_markdown(numalign="left", stralign="left"))
    print("-" * 30)

    for col in numeric_cols:
        print(f"\nAnaliz ediliyor: {col}")

        # Her sayısal sütun için 1 satır, 2 sütunlu bir grafik alanı oluştur
        # (Sol: Histogram, Sağ: Box Plot)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Sol Grafik: Histogram ve KDE (Yoğunluk Eğrisi)
        sns.histplot(data=df, x=col, kde=True, ax=axes[0], bins=30)
        axes[0].set_title(f'{col} Dağılımı (Histogram)', fontsize=14)
        axes[0].set_xlabel(col, fontsize=12)
        axes[0].set_ylabel('Frekans', fontsize=12)

        # Sağ Grafik: Box Plot (Kutu Grafiği)
        sns.boxplot(data=df, x=col, ax=axes[1])
        axes[1].set_title(f'{col} Aykırı Değer Analizi (Box Plot)', fontsize=14)
        axes[1].set_xlabel(col, fontsize=12)

        # Grafiği kaydet
        plt.tight_layout()  # Grafiğin düzgün sığmasını sağlar
        plot_filename = f'univariate_analysis_{col}.png'
        plt.savefig(plot_filename)
        print(f"'{plot_filename}' dosyası kaydedildi.")
        plt.close(fig)  # Hafızadan temizle

    print("-" * 30)
    print("\n--- Düşük Kardinaliteli Kategorik Değişken Analizi ---")

    # --- 2. DÜŞÜK KARDİNALİTELİ KATEGORİK DEĞİŞKEN ANALİZİ ---
    # Az sayıda benzersiz değere sahip sütunlar
    low_cardinality_cols = ['fuel', 'seller_type', 'transmission', 'owner']

    for col in low_cardinality_cols:
        print(f"\nAnaliz ediliyor: {col}")

        # Değer sayılarını (value counts) yazdır
        print(f"'{col}' Sütunu İçin Değer Sayıları:")
        print(df[col].value_counts().to_markdown(numalign="left", stralign="left"))

        # Çubuk Grafik (Count Plot)
        plt.figure(figsize=(10, 6))
        # Kategorileri frekanslarına göre büyükten küçüğe sırala
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order)

        plt.title(f'{col} Frekans Dağılımı (Bar Chart)', fontsize=14)
        plt.xlabel(col, fontsize=12)
        plt.ylabel('Adet (Count)', fontsize=12)
        plt.xticks(rotation=45)  # Eksen etiketlerini döndür

        # Grafiği kaydet
        plt.tight_layout()
        plot_filename = f'univariate_analysis_{col}.png'
        plt.savefig(plot_filename)
        print(f"'{plot_filename}' dosyası kaydedildi.")
        plt.close()

    print("-" * 30)
    print("\n--- Yüksek Kardinaliteli Kategorik Değişken Analizi (Top 15) ---")

    # --- 3. YÜKSEK KARDİNALİTELİ KATEGORİK DEĞİŞKEN ANALİZİ ---
    # Çok sayıda benzersiz değere sahip sütunlar ('brand', 'model')
    # Sadece en yaygın 15 tanesini alacağız
    high_cardinality_cols = ['brand', 'model']
    TOP_N = 15

    for col in high_cardinality_cols:
        print(f"\nAnaliz ediliyor: {col} (En Sık Görülen {TOP_N})")

        # En yaygın TOP_N kategorinin değer sayılarını yazdır
        print(f"'{col}' Sütunu İçin En Sık Görülen {TOP_N} Değer:")
        print(df[col].value_counts().head(TOP_N).to_markdown(numalign="left", stralign="left"))

        # En yaygın TOP_N kategoriyi al
        top_n_categories = df[col].value_counts().index[:TOP_N]

        # Çubuk Grafik (Count Plot) - Yatay (y=col) çizmek daha okunaklı
        plt.figure(figsize=(12, 8))
        sns.countplot(data=df, y=col, order=top_n_categories)

        plt.title(f'En Sık Görülen {TOP_N} {col} Dağılımı', fontsize=14)
        plt.xlabel('Adet (Count)', fontsize=12)
        plt.ylabel(col, fontsize=12)

        # Grafiği kaydet
        plt.tight_layout()
        plot_filename = f'univariate_analysis_{col}_top{TOP_N}.png'
        plt.savefig(plot_filename)
        print(f"'{plot_filename}' dosyası kaydedildi.")
        plt.close()

    print("-" * 30)
    print("\nTek değişkenli analiz tamamlandı.")

except FileNotFoundError:
    print(f"Hata: '{file_path}' dosyası bulunamadı.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")