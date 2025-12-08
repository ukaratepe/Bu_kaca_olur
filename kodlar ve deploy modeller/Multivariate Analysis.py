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

    # --- 3. ÇOK DEĞİŞKENLİ ANALİZ (Multivariate Analysis) ---
    print("\n--- Korelasyon Isı Haritası (Correlation Heatmap) ---")

    # Sadece sayısal sütunları seçiyoruz
    numeric_cols = ['selling_price', 'year', 'km_driven']

    # Bu sütunlar arasındaki korelasyon matrisini hesapla
    # .corr() metodu varsayılan olarak Pearson korelasyon katsayısını hesaplar
    correlation_matrix = df[numeric_cols].corr()

    # Korelasyon matrisini konsola yazdır
    print("Sayısal Değişkenler Arasındaki Korelasyon Matrisi:")
    # 'tabulate' paketinin kurulu olduğunu varsayıyoruz
    print(correlation_matrix.to_markdown(numalign="left", stralign="left", floatfmt=".3f"))
    print("-" * 30)

    # Isı Haritasını (Heatmap) çizdir
    plt.figure(figsize=(8, 6))

    # annot=True: Korelasyon değerlerini karelerin içine yazar
    # fmt='.2f': Değerleri 2 ondalık basamakla formatlar
    # cmap='coolwarm': Renk paletini belirler (Pozitif için kırmızı/sıcak, Negatif için mavi/soğuk)
    sns.heatmap(correlation_matrix,
                annot=True,
                fmt='.2f',
                cmap='coolwarm',
                linewidths=0.5,
                annot_kws={"size": 12})

    plt.title('Sayısal Değişkenler Arası Korelasyon Isı Haritası', fontsize=14)

    # Grafiği kaydet
    plt.tight_layout()
    plot_filename = 'multivariate_correlation_heatmap.png'
    plt.savefig(plot_filename)
    print(f"'{plot_filename}' dosyası kaydedildi.")
    plt.close()

    print("\nEDA'nın korelasyon adımı tamamlandı.")

except FileNotFoundError:
    print(f"Hata: '{file_path}' dosyası bulunamadı.")
except Exception as e:
    print(f"Bir hata oluştu: {e}")