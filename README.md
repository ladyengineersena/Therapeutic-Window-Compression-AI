# Therapeutic Window Compression AI

Bu proje, kronik tedavi gören hastalarda zamanla daralan **güvenli tedavi aralığını (Therapeutic Window)** tespit etmek için geliştirilmiş bir yapay zeka modelidir.

## Proje Amacı

Bazı hastalıklarda (örneğin; antikoagülasyon tedavisi, kemoterapi, nörolojik ilaçlar) zaman geçtikçe tedavinin fayda sağladığı doz ile yan etkilerin başladığı doz arasındaki aralık daralabilir. Bu durum "Therapeutic Window Compression" (Tedavi Aralığı Sıkışması) olarak adlandırılır.

**Bu AI modelinin temel görevi:**
- Hastanın geçmiş verilerini analiz ederek fayda-risk dengesini izlemek.
- Aralığın kapandığı noktaları tespit ederek "Bu hastada fayda–risk aralığı kapanıyor" uyarısını üretmek.
- **KRİTİK NOT:** Bu sistem kesinlikle bir **doz önerisi yapmaz**. Sadece stabilite kaybı riskini bildirir.

## Teknik Özellikler

- **Dual-head Transformer:** Aynı model gövdesi üzerinden hem "Fayda" hem de "Risk" trendlerini eş zamanlı olarak öğrenen mimari.
- **Benefit-risk Embedding:** Klinik verileri doğrudan fayda ve risk boyutlarına indirgeyen özel gömme katmanı.
- **Time-to-instability Modeling:** Tedavi aralığının ne zaman istikrarsızlaşacağını tahmin eden zaman serisi analizi.

## Kurulum

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

2. Modeli eğitmek için (Simüle edilmiş veri ile):
   ```bash
   python train.py
   ```

3. Analiz sonucunu görmek için:
   ```bash
   python demo.py
   ```

4. Detaylı zaman serisi analizi ve görselleştirme için:
   ```bash
   python visualize.py
   ```

## Örnek Çıktı

### Terminal Çıktısı
```text
Senaryo: Riskli Seyir (Aralık Daralıyor)
Tahmini Fayda Skoru: 0.5295
Tahmini Risk Skoru: 0.8074
Instability (Aralık Kapanma Riski): %99.89

>>> UYARI: BU HASTADA FAYDA–RİSK ARALIĞI KAPANIYOR. <<<
```

### Görsel Analiz
`visualize.py` çalıştırıldığında `window_analysis.png` dosyası oluşturulur. Bu grafikte:
- **Üst Panel**: Fayda ve Risk eğrilerinin zamanla nasıl yaklaştığı ve güvenli aralığın (yeşil bölge) nasıl daraldığı gösterilir.
- **Alt Panel**: Modelin aralık kapanma riskini (instability) zaman içindeki artışı izlenir.

## Mimari Detaylar

- `models/transformer.py`: Dual-head Transformer, Benefit-risk Embedding ve **Positional Encoding** katmanlarını içerir.
- `data/simulation.py`: Zamanla daralan tedavi aralığı senaryolarını simüle eden sentetik veri üreticisi.
- `train.py`: Modeli eğitiir, doğrulama (validation) yapar ve en iyi modeli `therapeutic_model.pth` olarak kaydeder.
- `demo.py`: Eğitilmiş modeli kullanarak temel risk analizi yapar.
- `visualize.py`: Daralan aralığı grafiksel olarak raporlar.
