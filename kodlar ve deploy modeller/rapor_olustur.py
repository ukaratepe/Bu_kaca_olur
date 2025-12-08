from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Dokümanı oluştur
document = Document()

# Başlık
title = document.add_heading('AutoMarket - Veritabanı Tasarım ve Analiz Dokümanı', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

# 1. BÖLÜM
document.add_heading('1. Kavramsal Tasarım (EER Modeli)', level=1)
document.add_paragraph(
    'Bu aşamada sistemin varlıkları, bu varlıkların nitelikleri ve aralarındaki ilişkiler belirlenmiştir. '
    'Veri tekrarını önlemek ve yönetilebilirliği artırmak adına "Rol Tabanlı" (Role-Based) bir yapı tercih edilmiş, '
    'kalıtım (inheritance) yerine kompozisyon kullanılmıştır.'
)

document.add_heading('1.1. Varlık Listesi ve Tanımları', level=2)
items = [
    ('Marka', 'Araç üreticileri (Örn: BMW, Audi).'),
    ('Model', 'Markaya bağımlı alt türler (Örn: 320i, A3). Zayıf varlık adayı.'),
    ('Sehir', 'İlanların bulunduğu lokasyonlar.'),
    ('Rol', 'Kullanıcı yetki seviyeleri (Admin, Normal Kullanıcı).'),
    ('Kullanici', 'Sisteme giriş yapan kişiler.'),
    ('Araba', 'Satışa çıkarılan taşıtlar (Ana Varlık).'),
    ('Siparis', 'Alım-satım talepleri.'),
    ('Yorum', 'Kullanıcıların araçlara yaptığı yorumlar.'),
    ('Favori', 'Kullanıcıların kaydettiği araçlar.')
]
for item, desc in items:
    p = document.add_paragraph(style='List Bullet')
    p.add_run(item).bold = True
    p.add_run(f': {desc}')

document.add_heading('1.2. EER Diyagramı Notları', level=2)
document.add_paragraph(
    'EER Diyagramı çiziminde aşağıdaki ilişkiler kurgulanmıştır:'
)
eer_notes = [
    'MARKALAR ||--|{ MODELLER (1:N)',
    'MODELLER ||--|{ ARABALAR (1:N)',
    'KULLANICILAR ||--o{ ARABALAR (1:N - Opsiyonel)',
    'KULLANICILAR ||--o{ SIPARISLER (1:N)',
    'Favoriler ilişkisi, M:N yapısını çözmek için "Favoriler" varlığına bölünmüştür.'
]
for note in eer_notes:
    document.add_paragraph(note, style='List Bullet')

# 2. BÖLÜM
document.add_heading('2. Mantıksal Tasarım ve Normalizasyon', level=1)
document.add_paragraph(
    'Veritabanı şeması oluşturulurken Veri Bütünlüğü (Data Integrity) ve Anomali Yönetimi için normalizasyon kuralları uygulanmıştır.'
)

document.add_heading('2.1. Fonksiyonel Bağımlılıklar (FDs)', level=2)
document.add_paragraph('Arabalar Tablosu:', style='List Number')
document.add_paragraph('araba_id -> {fiyat, yil, aciklama, kullanici_id, model_id, sehir_id}')
document.add_paragraph('Analiz: Marka bilgisi model_id üzerinden erişildiği için burada tutulmamıştır (3NF).')

document.add_paragraph('Modeller Tablosu:', style='List Number')
document.add_paragraph('model_id -> {ad, marka_id}')

document.add_paragraph('Kullanıcılar Tablosu:', style='List Number')
document.add_paragraph('kullanici_id -> {ad, soyad, email, sifre, rol_id}')

document.add_heading('2.2. Normalizasyon Seviyeleri', level=2)
norm_items = [
    ('1NF', 'Tüm nitelikler atomiktir. Çoklu değer içeren sütunlar yoktur.'),
    ('2NF', 'Kısmi bağımlılık yoktur. Tüm nitelikler Primary Key’e tam bağımlıdır.'),
    ('3NF', 'Geçişli bağımlılıklar (Marka -> Model -> Araba) engellenmiştir.'),
    ('BCNF', 'Tüm tablolarda yapay tekil anahtarlar (Surrogate Keys) kullanılmıştır.')
]
for item, desc in norm_items:
    p = document.add_paragraph(style='List Bullet')
    p.add_run(item).bold = True
    p.add_run(f': {desc}')

# 3. BÖLÜM
document.add_heading('3. Fiziksel Şema (Tablo Listesi)', level=1)

# Tablo Oluşturma
table = document.add_table(rows=1, cols=4)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Tablo Adı'
hdr_cells[1].text = 'PK'
hdr_cells[2].text = 'FK'
hdr_cells[3].text = 'Açıklama'

# Tablo Verileri
data = [
    ('markalar', 'marka_id', '-', 'Araç markaları'),
    ('modeller', 'model_id', 'marka_id', 'Markaya bağlı modeller'),
    ('sehirler', 'sehir_id', '-', '81 İl listesi'),
    ('roller', 'rol_id', '-', 'Admin / User yetkileri'),
    ('kullanicilar', 'kullanici_id', 'rol_id', 'Üye bilgileri (Email Unique)'),
    ('arabalar', 'araba_id', 'kullanici_id, model_id, sehir_id', 'İlanın ana verisi'),
    ('arac_fotolar', 'foto_id', 'araba_id', 'Araç fotoğrafları'),
    ('yorumlar', 'yorum_id', 'araba_id, kullanici_id', 'İlan yorumları'),
    ('siparisler', 'siparis_id', 'araba_id, alici_id', 'Satın alma talepleri'),
    ('favoriler', 'favori_id', 'araba_id, kullanici_id', 'Favori kayıtları')
]

for ad, pk, fk, aciklama in data:
    row_cells = table.add_row().cells
    row_cells[0].text = ad
    row_cells[0].paragraphs[0].runs[0].bold = True
    row_cells[1].text = pk
    row_cells[2].text = fk
    row_cells[3].text = aciklama

document.add_paragraph('\nBu rapor, AutoMarket projesi için 3NF ve BCNF standartlarına uygun veritabanı tasarımını içerir.')

# Kaydet
document.save('AutoMarket_Veritabani_Raporu.docx')
print("Rapor başarıyla 'AutoMarket_Veritabani_Raporu.docx' olarak oluşturuldu!")