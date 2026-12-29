# Edge AI Görüntü İşleme ve Performans Paneli — Aşama 1: Araştırma ve Mimari Plan

> Bu dosya, Claude Docs'taki canlı dokümanın 29 Aralık 2026 tarihli dışa aktarılmış kopyasıdır (Aşama 1 araştırma raporu). · Sahibi: Dilara Bilişik

## Yönetici özeti

Bu proje bir “YOLO ile kutu çizme” demosu olmayacak. Kısıtlı donanımda çalışan bir görüntü işleme hattının gecikme bütçesini milisaniye ve persentil düzeyinde ölçen, nicemleme (quantization) kararını kanıtla veren ve kaynak koptuğunda ayakta kalan bir sistem olacak. Hedef okuyucu, README’ye 30 saniye bakıp “bu kişi ölçmeyi biliyor mu?” diye soran teknik lider.

Araştırmadan çıkan beş belirleyici bulgu:

1. **Lisans gerçek bir mühendislik kararı.** Ultralytics YOLO (YOLOv8, YOLO11, YOLO26) AGPL-3.0 ile geliyor. Kapalı kaynak ürün ya da şirket içi araçta kullanmak Enterprise lisans gerektiriyor ve bu, kendi eğittiğin ağırlıkları da kapsıyor ([Ultralytics lisans sayfası](https://www.ultralytics.com/license)). Apache-2.0 alternatifler var: RF-DETR (Nano–Large), D-FINE, DEIM. Savunma firmaları kapalı kaynak çalıştığı için bu farkındalığı göstermek tek başına bir olgunluk sinyali.
2. **Kullanılabilir en güncel model YOLO26.** Eylül 2025’te duyuruldu, dokümana göre Ocak 2026’da yayımlandı. NMS’siz (end-to-end) başlık seçeneği ve DFL’nin kaldırılmasıyla dışa aktarım ve INT8 dostu ([YOLO26 dokümanı](https://docs.ultralytics.com/models/yolo26/)). YOLO27 duyuruldu ama ağırlıkları henüz yayımlanmadı, bu yüzden kapsam dışı ([YOLO27 dokümanı](https://docs.ultralytics.com/models/yolo27)).
3. **INT8 her zaman hızlandırmaz.** ONNX Runtime dokümanına göre kazanç donanıma bağlı. VNNI gibi int8 komutları olmayan işlemcilerde quantize/dequantize yükü performansı düşürebiliyor ([ORT quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)). Bu yüzden “INT8 daha hızlı” demeyeceğiz, ölçeceğiz.
4. **Windows + Docker’da GPU var, webcam pratikte yok.** Docker Desktop GPU’yu yalnızca WSL2 backend’i ile veriyor ([Docker GPU dokümanı](https://docs.docker.com/desktop/features/gpu/)). USB kamerayı konteynere geçirmek usbipd ile kırılgan. Çözüm: sabit test videosu + MediaMTX ile simüle edilen RTSP akışı. Bu kısıt aslında bir tekrarlanabilirlik avantajı.
5. **Python GIL burada asıl darboğaz değil.** OpenCV ve ONNX Runtime ağır işlerde GIL’i bırakıyor, bu yüzden sınırlı kuyruklu thread mimarisi yeterli. Asıl risk, thread sayısının çekirdek sayısını aşması (oversubscription).

Dürüstlük notu: Projeyi “savunma standardına uygun” diye sunmayacağız. README’de “savunma ve otonom sistem ihtiyaçlarından esinlenen mühendislik disiplini: çevrimdışı çalışma, öngörülebilir gecikme, izlenebilir ölçüm” ifadesini kullanacağız. Abartılı iddia, teknik mülakatta ilk sorgulanan şeydir.

## Mevcut projeler ve rekabet analizi

GitHub’daki projelerin çoğu “modeli çalıştırdım” aşamasında kalıyor; “sistemi ölçtüm ve sınırlarını biliyorum” aşamasına geçen az. Üretim kalitesindeki tek açık kaynak referanslar (Frigate gibi) ise gecikme bilimine değil, ürün özelliklerine odaklanıyor. Bizim boşluğumuz tam ortada: üretim disiplini + ölçüm bilimi, küçük ve okunabilir bir kod tabanında.

| Kategori | Örnek | Ne yapıyor | Eksik bıraktığı |
| --- | --- | --- | --- |
| Resmî örnek betikler | [Ultralytics YOLOv8-ONNXRuntime örneği](https://dagshub.com/Ultralytics/ultralytics/src/main/examples/YOLOv8-ONNXRuntime) | Tek görüntü/video üzerinde ONNX Runtime ile çıkarım | Boru hattı, kuyruk, ölçüm, hata yönetimi yok |
| Hazır benchmark araçları | [Ultralytics benchmark modu](https://huggingface.co/spaces/vaishanthr/Simultaneous-Segmented-Depth-Prediction/blob/6db41f0cc979d27ea500393b3e743a388443f3e7/yolov8/docs/modes/benchmark.md?code=true) | Format başına dosya boyutu, mAP ve çıkarım süresi | Sadece model süresi; ön/son işleme, kuyrukta bekleme ve kuyruk gecikmesi (p95/p99) yok |
| Akademik kıyaslamalar | [YOLO26 Jetson benchmark makalesi](https://arxiv.org/html/2509.25164v5) | Modelleri farklı kenar cihazlarda kıyaslıyor | Uçtan uca sistem yok; tekrar üretilebilir kod genelde yok |
| FastAPI + WebSocket demoları | [Packt: FastAPI ile gerçek zamanlı tespit](https://www.packtpub.com/en-us/product/building-data-science-applications-with-fastapi-second-edition-16-9781837632749/chapter/chapter-13-implementing-a-real-time-object-detection-system-using-websockets-with-fastapi) | Tarayıcıdan kare gönderip kutuları geri çiziyor | Backpressure, telemetri, nicemleme kıyası yok |
| Üretim sınıfı NVR | [Frigate NVR](https://docs.frigate.video/configuration/object_detectors) | Hareket algılayıp yalnızca aktif bölgeleri dedektöre gönderiyor; OpenVINO, ONNX, TensorRT backend’leri | Ürün odaklı ve büyük; gecikme dağılımı ve nicemleme bilimi raporlamıyor |
| İleri seviye edge hatları | [detr-mmap (Rust)](https://awesome.ecosyste.ms/projects/github.com%2Fjordandelbar%2Fdetr-mmap) | RF-DETR + TensorRT, süreçler arası paylaşımlı bellek, WebSocket akışı | Öğrenme eğrisi yüksek; benchmark metodolojisi ön planda değil |

### Yaygın mühendislik zaafları

1. **Sadece ortalama FPS.** Ortalama, ara sıra gelen 200 ms’lik takılmaları gizler. Otonom bir sistemde önemli olan en kötü durumlardır: p95, p99 ve maksimum.
2. **“Uçtan uca” denen şey aslında model süresi.** Zamanlayıcı yalnızca `session.run()` çağrısını sarıyor; ön işleme, NMS, kuyrukta bekleme ve görüntü kodlama yok sayılıyor. Ultralytics’in YOLO26 tablosundaki CPU gecikmesi bile ön işlemeyi ve harici NMS’i hariç tutuyor; bu model kıyası için doğru, sistem gecikmesi için eksik.
3. **Isınma yok, tek koşu, ortam kaydı yok.** İlk çıkarımlar yavaştır; tek koşunun varyansı bilinmez; hangi CPU, hangi sürüm, kaç thread olduğu yazılmadığı için sayılar tekrarlanamaz.
4. **Sınırsız kuyruk ya da senkron döngü.** Kaynak işlemeden hızlıysa kareler birikir: gecikme dakikalar içinde büyür, bellek şişer, ekranda “geçmişi” görürsün.
5. **Nicemleme doğruluğu ölçülmüyor.** Etiketsiz videoda “kutular aynı görünüyor” deniyor; mAP yok, kalibrasyon seti ile test seti aynı (veri sızıntısı).
6. **Coordinated omission.** Sistem takıldığında düşen kareler ölçüme hiç girmez; böylece en kötü örnekler kaybolur ve p99 olduğundan iyi görünür ([Gil Tene’nin açıklaması](https://groups.google.com/g/mechanical-sympathy/c/icNZJejUHfE)).
7. **Hata yönetimi yok.** RTSP koptuğunda süreç çöker ya da sonsuza dek bekler; sağlık durumu, yeniden bağlanma, olay kaydı yok.
8. **Lisans körlüğü.** AGPL lisanslı model, ticari bağlam sorgulanmadan “endüstriyel çözüm” diye sunuluyor.
9. **Test, Docker ve CI yok.** Kod yalnızca yazarın bilgisayarında çalışıyor.

### Bir teknik lider neden “sıradan” bulur?

Çünkü bu projeler bir **sonuç** gösteriyor (kutular ekranda), bir **iddiayı kanıtlamıyor**. Savunma ve otonom sistem ekiplerinde günlük soru şu: “Bu hat 33 ms bütçeyi kaç karede aşıyor, neden aşıyor ve sistem o anda ne yapıyor?” Bu soruya cevap veren bir README, yüzlerce “YOLO + webcam” reposundan ayrışır.

## Mühendislik farkımız ve ek özellikler

Farkımız tek cümlede: her performans iddiasını tekrarlanabilir bir ölçümle, her mimari kararı yazılı bir gerekçeyle (ADR) destekliyoruz. Aşağıdaki beş fark, önceki bölümdeki zaafların doğrudan karşılığı.

1. **Gecikme bütçesi ve kuyruk gecikmesi profili.** Her kare bir `frame_id` ve monotonik zaman damgası taşır; her aşama (bekleme, ön işleme, çıkarım, son işleme, takip, kodlama) ayrı ölçülür. Ortalama yerine p50/p95/p99/maks ve “bütçe aşım oranı” raporlanır: örneğin 30 FPS kaynakta 33 ms’yi aşan karelerin yüzdesi. Kanıt: canlı paneldeki histogram ve rapordaki aşama kırılımı grafiği.
2. **Backpressure ve “son kareyi işle” stratejisi.** Kaynak ile çıkarım arasında kapasitesi 1 olan bir slot bulunur; yeni kare gelince eskisi atılır ve sayacı artar. Böylece gecikme sınırlı kalır, bellek büyümez. Kanıt: sınırlı ve sınırsız kuyruğun aynı videoda gecikme–zaman grafiği yan yana.
3. **Bilimsel nicemleme raporu.** FP32, INT8 ve (GPU’da) FP16 aynı girdide; hız, mAP, model boyutu ve bellek birlikte ölçülür. Isınma, tekrarlı koşular ve güven aralığı vardır; kalibrasyon seti test setinden ayrıdır. Kanıt: tek komutla üretilen benchmark raporu ve ortam manifesti.
4. **Model ve donanımdan bağımsız mimari.** Dedektör, kaynak ve takipçi birer arayüz (port) arkasındadır; ONNX Runtime CPU, CUDA ya da OpenVINO yalnızca birer adaptördür. README’de modellerin lisans tablosu bulunur. Kanıt: tüm dedektör adaptörlerinin geçtiği ortak sözleşme testleri ve `docs/adr/` klasörü.
5. **Kanıtlanmış çevrimdışılık ve arıza dayanıklılığı.** Çalışma anında hiçbir ağ çağrısı yoktur; CI’da konteyner `--network none` ile başlatılıp test edilir. RTSP koparılır ve sistemin kendi kendine dönmesi test edilir (fault injection). Kanıt: CI rozeti ve kopma senaryosunun kayıtlı olay günlüğü.

Kritik bir tasarım kuralı: çalışma anındaki kod `ultralytics` ya da `torch` içe aktarmaz. Model bir kez ONNX’e dönüştürülür; çalışma anında yalnızca `onnxruntime`, `numpy` ve `opencv` kullanılır. Bu, Docker imajını küçültür ve gerçek bir edge dağıtımına benzer.

### Ek özellikler: MVP, MVP+ ve bonus

MVP olmadan proje anlamını kaybeder. MVP+ plana dahildir ama son sprintte yapılır. Bonus yalnızca tampon zaman kalırsa ele alınır. Efor sütunu benim tahminimdir.

| Özellik | Kapsam | Neden “vay be” dedirtir | Efor (gün, tahmini) |
| --- | --- | --- | --- |
| Thread’li boru hattı + kapasite-1 “son kare” slotu | MVP | Gecikmeyi sınırlar; düşen kare sayısı görünür | 1 |
| Aşama bazlı telemetri: p50/p95/p99, bütçe aşım oranı | MVP | Projenin çekirdek iddiası | 1 |
| ONNX Runtime FP32 + INT8 (static QDQ), CPU | MVP | Nicemleme trade-off’unun kanıtı | 1 |
| Benchmark CLI + otomatik rapor + ortam manifesti | MVP | Sayılar başkası tarafından tekrar üretilebilir | 1,5 |
| Dosya + RTSP kaynağı, otomatik yeniden bağlanma | MVP | Kaynak kopunca sistem ayakta kalır | 0,5 |
| Web paneli: FastAPI + MJPEG + WebSocket metrikleri | MVP | Canlı, hafif, çevrimdışı çalışan demo | 1 |
| CI’da `--network none` çevrimdışı doğrulama testi | MVP | “Air-gapped” iddiasının otomatik kanıtı | 0,25 |
| ByteTrack takibi (kütüphane, arayüz arkasında) | MVP+ | Kimlik sürekliliği; olayların tekilleştirilmesi | 0,5 |
| ROI / sanal çit ihlali + JSONL olay günlüğü | MVP+ | Ham tespitten karara geçiş (kural motoru) | 0,5 |
| CUDA EP ile GPU koşuları (FP32 ve FP16) | MVP+ | CPU ile GPU arasındaki farkı aynı protokolle gösterir | 0,5 |
| YOLO26 NMS’li ve NMS’siz başlık: nesne yoğunluğuna göre gecikme | MVP+ | Literatürdeki bir iddiayı kendi ölçümünle sınar | 0,5 |
| İhlal anında öncesi/sonrası 5 sn klip kaydı (ring buffer) | Bonus | Gerçek bir gözetleme sisteminin davranışı | 0,5 |
| OpenVINO backend + NNCF doğruluk kontrollü INT8 | Bonus | Intel işlemcide ek hız; ikinci backend ile mimari kanıtı | 1 |
| Hareket algılama ile çıkarım kapısı (Frigate tarzı) | Bonus | Ölçülebilir CPU ve enerji tasarrufu | 0,5 |
| BoT-SORT kamera hareketi telafisi kıyası | Bonus | Hareketli İHA kamerası için anlamlı | 0,5 |
| Prometheus `/metrics` uç noktası | Bonus | Endüstri standardı gözlemlenebilirlik | 0,25 |
| Free-threaded Python 3.14 deneyi | Bonus | GIL’siz Python’un gerçek etkisini ölçer | 0,5 |
| TensorRT EP, STANAG 4609 / KLV video metaverisi | Gelecek iş | Gerçek İHA video hattına bir adım daha | — |

## Teknoloji yığını ve trade-off analizi

Önerilen yığın: YOLO26n (ONNX) + ONNX Runtime (CPU EP, GPU’da CUDA EP) + thread’li producer–consumer hattı + FastAPI (MJPEG video, WebSocket metrikler) + ByteTrack. Her kararın alternatifleri ve gerekçesi aşağıda; son söz senin.

### Model

| Model | Lisans | Güçlü yanı | Zayıf yanı | Önerim |
| --- | --- | --- | --- | --- |
| YOLO26n | AGPL-3.0 | COCO’da 40,9 mAP; 8 çekirdek EPYC’de ONNX CPU 5,49 ms; NMS’li ve NMS’siz başlık; küçük nesne için STAL ([doküman](https://docs.ultralytics.com/models/yolo26/)) | AGPL; dokümandaki gecikme sunucu işlemcisinde, dizüstünde daha yavaş olacak | **Ana model** |
| YOLOv8n | AGPL-3.0 | En çok kıyaslanan referans; örnek kod bol | 2023 mimarisi; NMS zorunlu | Gerekirse referans (baseline) |
| RF-DETR Nano | Apache-2.0 | Kod ve ağırlıklar ticari kullanıma açık ([lisans](https://roboflow.com/model-licenses/rf-detr)) | Yayımlanan gecikmeler T4 + TensorRT FP16 ile; CPU ve INT8 davranışını biz ölçmeliyiz | Lisans açısından güvenli ikinci model |
| D-FINE-N / DEIM-N | Apache-2.0 | Ticari kullanıma açık ([D-FINE](https://roboflow.com/model/d-fine), [DEIM](https://roboflow.com/model/deim)) | Hazır edge/ONNX örneği daha az | Yedek |
| YOLO27n | Açıklanmadı | Ön sonuçlar iyi | Ağırlıklar yayımlanmadı | Kapsam dışı |

Neden YOLO26n: Hem NMS’li hem NMS’siz başlığı olduğu için aynı model içinde “NMS kuyruk gecikmesini nasıl etkiliyor?” sorusunu deneysel olarak cevaplayabiliyoruz. NMS’nin kalabalık sahnelerde gecikme değişkenliği yarattığı literatürde iddia ediliyor ([analiz](https://arxiv.org/html/2601.12882v2)); biz bunu kendi verimizle sınayacağız. Giriş çözünürlüğü de bir karar: İHA görüntüsünde nesneler küçük olduğu için 640 yerine 320 piksel hızı artırır ama küçük nesneleri kaybettirir. Bunu 320/480/640 taramasıyla ölçeceğiz.

### Çıkarım motoru

| Motor | Rolü | Artı | Eksi | Önerim |
| --- | --- | --- | --- | --- |
| PyTorch (.pt) | Referans | Eğitimle aynı ortam | Çalışma imajını gigabaytlarca büyütür | Yalnızca ONNX’e dönüştürmek için |
| ONNX Runtime CPU EP | Edge simülasyonu | Hafif, taşınabilir; static INT8 (QDQ) | INT8 hızı işlemcinin VNNI desteğine bağlı | **Çekirdek** |
| ONNX Runtime CUDA EP | GPU | Aynı API; WSL2 + Docker’da çalışır | GPU’da INT8 için TensorRT EP ve Tensor Core gerekir | **GPU yolu (FP32, FP16)** |
| OpenVINO | Intel CPU/iGPU | NNCF ile doğruluk kontrollü INT8 ([doküman](https://docs.openvino.ai/2024/notebooks/yolov8-quantization-with-accuracy-control-with-output.html)) | Intel donanımına odaklı | İşlemci Intel ise bonus |
| TensorRT | NVIDIA GPU | En yüksek GPU hızı | Motor dosyası GPU’ya ve sürüme bağlı; kurulum süresi | Gelecek iş |

ONNX Runtime dokümanından uygulayacağımız kurallar ([kaynak](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)):

- CNN’ler için dynamic değil **static** nicemleme; format olarak **QDQ**. x86’da S8S8 + QOperator yavaş olduğu için kullanılmaz.
- Önce `quant_pre_process` (şekil çıkarımı + optimizasyon), sonra nicemleme.
- Kalibrasyon yöntemleri MinMax, Entropy ve Percentile; en az ikisini karşılaştıracağız.
- Doğruluk düşerse önce per-channel, VNNI yoksa `reduce_range`; hassas katmanları `qdq_loss_debug` ile bulup FP32’de bırakacağız (karma hassasiyet).

FP16 notu: Dizüstü x86 işlemcilerde FP16 genelde hız kazandırmaz. FP16’yı yalnızca GPU deneyi olarak tutuyoruz.

### Paralellik (concurrency)

| Yaklaşım | Artı | Eksi | Önerim |
| --- | --- | --- | --- |
| Threading (producer–consumer) | Düşük ek yük, kare kopyalama yok; ONNX Runtime çıkarım sırasında GIL’i bırakır ([kaynak](https://ak11105.github.io/Inference-Engine/integrations/onnx/)) | NMS ve takip gibi saf Python kodu sıraya girer; thread fazla olursa thrashing | **Önerilen** |
| Multiprocessing | Gerçek paralellik ve izolasyon; Frigate dedektörleri ayrı süreçte çalıştırır | 1080p BGR kare ≈ 6,2 MB; 30 FPS’te süreçler arası ≈ 187 MB/s kopyalama ya da shared memory karmaşıklığı | Gelecek iş |
| Asyncio | Ağ I/O’su için ideal | CPU yoğun çıkarım event loop’u kilitler | Yalnızca web katmanında |
| Free-threaded Python 3.14 | GIL yok; 3.14 ile resmî destekli ama opsiyonel ([PEP 779](https://peps.python.org/pep-0779/)) | Bağımlılıkların bu build ile uyumu belirsiz | Bonus deney |

Karar: 3–4 thread (yakalama, çıkarım + son işleme + takip, kodlama) ve yalnızca web için asyncio. ONNX Runtime `intra_op_num_threads` ve OpenCV thread sayısı sabitlenecek. Kenar cihaz deneylerinde fazla thread’in tek çekirdekli yapılandırmada Python iş yükünde %40’a varan verim kaybı yarattığı raporlanmış ([makale](https://arxiv.org/pdf/2601.10582)). GIL’in bırakıldığı iddiasını Sprint 1’de kendi ölçümümüzle doğrulayacağız.

### Arayüz ve video akışı

| Seçenek | Artı | Eksi | Önerim |
| --- | --- | --- | --- |
| FastAPI + MJPEG + WebSocket + sade HTML/JS | Hafif; tarayıcı MJPEG’i doğrudan gösterir; video ve metrik kanalları ayrı; JS kütüphaneleri imaja gömülür, CDN yok | MJPEG bant genişliği yüksek; JPEG kodlama CPU harcar (ayrı ölçülür) | **Önerilen** |
| Streamlit | Hızlı prototip | Her etkileşimde betiği baştan çalıştırır; sürekli video için uygun değil, ölçümü kirletir | Hayır |
| WebRTC (aiortc) | En düşük ekran gecikmesi | Kurulum ve hata ayıklama karmaşık | Kapsam dışı |
| OpenCV GUI (`imshow`) | Sıfır ek katman | Docker’da ekran yok, uzaktan izlenemez | Yalnızca yerel hata ayıklama |
| React / Next.js | Zengin arayüz | Node derleme zinciri; 1,5 haftada odak kaybı | Hayır |

İki tasarım kuralı: izleyen yoksa JPEG kodlanmaz; arayüz yavaş kalırsa yalnızca son kare gönderilir, boru hattı arayüzü beklemez.

### Takip (tracking)

| Algoritma | MOT17 HOTA | Artı | Eksi |
| --- | --- | --- | --- |
| Kendi IoU takipçimiz | — | Öğretici, kısa kod | Kalman filtresi yok; örtüşmede kimlik değişir |
| SORT | 58,4 | Basit, hızlı | Düşük skorlu tespitleri atar |
| ByteTrack | 60,1 | Düşük skorlu tespitleri ikinci turda eşler; hız–doğruluk dengesi | Kamera hareketini hesaba katmaz |
| OC-SORT | 61,9 | Örtüşme sonrası kurtarma | Biraz daha karmaşık |
| BoT-SORT | 63,7 | Kamera hareketi telafisi (hareketli İHA için anlamlı) | Daha ağır |

Skorlar Roboflow trackers kütüphanesinin varsayılan ayarlarla doğrulama setlerindeki sonuçları ([sürüm notları](https://github.com/roboflow/trackers/releases)); kütüphane Apache-2.0 lisanslı. Önerim: ByteTrack’i bu kütüphaneden bir `Tracker` arayüzü arkasında kullanmak, kendi IoU takipçimizi yazmak yerine zamanı ölçüme ayırmak. BoT-SORT kıyası bonus.

## Sistem mimarisi ve veri akışı

Hat iki sınırlı slot ile üç bağımsız hıza bölünür: kaynak hızı, çıkarım hızı ve izleyici hızı. Hiçbiri diğerini bekletmez; her aşama telemetriye bir ölçüm aralığı (span) gönderir. Benchmark aracı aynı hattı kare düşürmeden çalıştırır; böylece panelde gördüğün sayı ile raporda gördüğün sayı aynı koddan gelir.

```mermaid
flowchart LR
    subgraph SRC["Video kaynağı"]
        F["Dosya"]
        R["RTSP (MediaMTX)"]
        W["Webcam (yalnızca yerel)"]
    end
    F --> CAP
    R --> CAP
    W --> CAP
    CAP["Yakalama thread'i<br/>decode + frame_id + t_capture"] --> SLOT[("Son kare slotu<br/>kapasite 1, drop-old")]
    SLOT --> PRE["Ön işleme<br/>letterbox + normalize"]
    PRE --> INF["Çıkarım<br/>ONNX Runtime CPU / CUDA<br/>FP32 / FP16 / INT8"]
    INF --> POST["Son işleme<br/>decode + NMS ya da NMS'siz"]
    POST --> TRK["Takip<br/>ByteTrack"]
    TRK --> RULE["Kural motoru<br/>ROI / sanal çit"]
    RULE --> EVT[("Olay günlüğü<br/>JSONL")]
    TRK --> OUT[("Çizilmiş kare slotu")]
    OUT --> ENC["JPEG kodlama<br/>yalnızca izleyici varsa"]
    ENC --> API["FastAPI<br/>MJPEG + WebSocket"]
    API --> UI["Tarayıcı paneli"]
    CAP -. span .-> TEL
    PRE -. span .-> TEL
    INF -. span .-> TEL
    POST -. span .-> TEL
    TRK -. span .-> TEL
    ENC -. span .-> TEL
    SYS["Sistem izleyici<br/>CPU, RAM, VRAM"] --> TEL
    TEL["Telemetri toplayıcı<br/>histogram, p50 / p95 / p99"] --> API
    TEL --> REP[("Sonuç JSON + rapor")]
    SUP["Supervisor<br/>yeniden bağlanma, sağlık"] -.-> CAP
    SUP -.-> INF
    BENCH["Benchmark CLI<br/>aynı hat, kare düşürmeden"] -.-> PRE
```

### Hangi metrik nerede, nasıl ölçülür?

| Metrik | Ölçüm aralığı | Yöntem | Not |
| --- | --- | --- | --- |
| Kare yaşı / kuyruk bekleme (ms) | Yakalama → ön işleme başlangıcı | `t_pre_start − t_capture` | Drop-old stratejisinin etkisini gösterir |
| Preprocess (ms) | Letterbox + normalize | `perf_counter_ns` farkı | Önceden ayrılmış tampon kullanılır |
| Inference (ms) | `session.run` | Aynı | GPU’da CPU↔GPU kopyaları dahil; tanım README’de yazılı |
| Postprocess (ms) | Decode + NMS ya da NMS’siz | Aynı | Tespit sayısı da kaydedilir (NMS maliyeti nesne sayısına bağlı) |
| Tracking (ms) | `tracker.update` | Aynı | Aktif iz sayısı da kaydedilir |
| Tespit uçtan uca (ms) | Yakalama → takip sonucu hazır | Toplam süre | **Ana metrik**: p50, p95, p99, maksimum |
| Görüntü uçtan uca (ms) | Yakalama → JPEG hazır | Toplam süre | Lensten ekrana (glass-to-glass) gecikme değildir; o harici ölçüm ister |
| İşlenen FPS, kaynak FPS, düşen kare oranı | Sayaçlar | 1 sn’lik pencere | Kaynak hızı ile işleme hızı ayrı gösterilir |
| Bütçe aşım oranı (%) | Uçtan uca > 1000 / kaynak FPS | Yüzde | Öngörülebilirliğin tek sayılık özeti |
| CPU (%) | Süreç ve sistem | `psutil`, 1 sn örnekleme | Docker’da Windows değil WSL2 sanal makinesi görülür |
| RAM (RSS, MB) | Süreç | `psutil` | Sızıntı testi: 30 dk koşuda RSS eğimi |
| VRAM ve GPU kullanımı | Cihaz | NVML (`nvidia-ml-py`) | WSL’de `nvidia-smi` özellikleri sınırlı ([NVIDIA](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)); süreç bazında bellek okunamayabilir |
| Sıcaklık ve saat frekansı | Ana makine | Konteyner içinden güvenilir okunamaz | Dolaylı tespit: gecikmenin zamanla kayması |

Ölçüm kuralları:

- Zaman yalnızca monotonik saatle (`time.perf_counter_ns`) alınır; duvar saati (`time.time`) kullanılmaz.
- Zaman damgaları kare nesnesinin içinde taşınır; böylece bir kareyi hattın sonunda bile tek tek izleyebiliriz.
- Canlı panel son 1.000 karelik halka tampondan persentil hesaplar; benchmark tüm örnekleri saklar.
- Ölçümün kendi maliyeti (boş span süresi) bir kez ölçülüp raporlanır.
- Coordinated omission’a karşı: düşen kareler ayrı sayılır, kare yaşı her zaman raporlanır ve canlı mod (gerçek zamanlı kaynak) ile çevrimdışı mod (her kare işlenir) ayrı sunulur.

## Model optimizasyonu ve bilimsel benchmark metodolojisi

Adil kıyasın kuralı: değişen tek şey hassasiyet (precision) olmalı. Aynı girdi, aynı ön/son işleme kodu, aynı thread ayarı, aynı donanım durumu. Hız ve doğruluk ayrı deneylerde, ayrı verilerle ölçülür; çünkü etiketsiz bir videoda doğruluk ölçülemez.

### Ölçmeden önce yazılan hipotezler

Hipotezleri ölçümden önce yazıp sonra doğrulamak ya da çürütmek, “sonuç çıktıktan sonra hikaye uydurma” riskini kaldırır. Eşikler bizim belirlediğimiz hedeflerdir.

1. **H1:** Static INT8, CPU’da FP32’den hızlıdır; kazancın büyüklüğü işlemcinin VNNI desteğine bağlıdır.
2. **H2:** Kanal başına (per-channel) INT8’in COCO mAP50-95 kaybı 1,5 puanı aşmaz.
3. **H3:** NMS’li başlıkta son işleme süresi ve p99, sahnedeki tespit sayısıyla artar; NMS’siz başlıkta eğri daha düzdür.
4. **H4:** Sınırsız kuyrukta kare yaşı zamanla büyür; kapasite-1 slotta sabit kalır.

### Deney A: Doğruluk

- **Ana ölçüt:** COCO val2017 (5.000 görüntü) üzerinde mAP50-95 ve mAP50, `pycocotools` ile. Bu aynı zamanda kodumuzun doğruluk testi: FP32 sonucumuz dokümandaki değere yakın çıkmalı. Çıkmazsa ön/son işlemede bir hata vardır.
- **Alan verisi (opsiyonel):** VisDrone-DET doğrulama kümesi, COCO ile eşleşen sınıflar (insan, araba, otobüs, kamyon, bisiklet, motosiklet). Mutlak mAP düşük çıkacak (küçük nesne, alan farkı) ama FP32–INT8 göreli farkı anlamlı. Resmî sayfa lisans belirtmiyor ([VisDrone](https://github.com/VisDrone/VisDrone-Dataset)); Hugging Face kopyası CC BY-NC-SA 3.0 diyor ([kart](https://huggingface.co/datasets/ObversaryStudiosOrg/VisDrone2019-DET)). Portfolyo ve araştırma için uygun, ticari kullanım için değil; README’de yazılacak.
- **Kalibrasyon seti test setinden ayrı:** COCO train2017’den sabit tohumla (seed) seçilen 100 ve 300 görüntü. İkisi kıyaslanır; kalibrasyon sayısının etkisi de bir bulgu olur.
- **Test videosunda tutarlılık:** FP32 çıktısı referans alınır, INT8 tespitlerinin IoU ≥ 0,5 ile eşleşme oranı (F1) hesaplanır. Bu bir doğruluk değil tutarlılık ölçüsüdür ve raporda bu adla geçer.

### Deney B: Hız, üç modda

1. **Model mikro benchmark:** Önceden hazırlanmış sabit tensörlerle yalnızca `session.run`. Motorun saf hızını verir.
2. **Hat benchmark (çevrimdışı mod):** Sabit test videosu, her kare işlenir, kare düşmez. Aşama kırılımını verir.
3. **Canlı mod:** Video gerçek zamanlı hızda RTSP’den akar. Düşen kare oranını, kare yaşını ve bütçe aşımını verir.

Protokol:

- **Isınma:** İlk 50 çağrı ölçüme girmez.
- **Süre:** Her koşu en az 1.024 örnek ve 60 saniye. Bu eşikler MLPerf Inference Edge’in SingleStream senaryosundan alındı; MLPerf bu senaryoda 90. persentil gecikmeyi raporlar ([MLCommons](https://mlcommons.org/?p=100)).
- **Tekrar ve sıralama:** Varyant başına 5 koşu, ABAB düzeninde (FP32, INT8, FP32, INT8…). Böylece ısınma ve termal kayma bir varyantı haksız yere cezalandırmaz. Koşular arası 60 sn soğuma.
- **Sabitler:** Adaptör takılı, Windows güç modu “En iyi performans”, arka plan uygulamaları kapalı, `intra_op_num_threads` sabit, aynı giriş boyutu.
- **Ortam manifesti** (her sonuç JSON’una eklenir): CPU modeli ve komut setleri (AVX2, AVX-512, VNNI), çekirdek sayısı, RAM, GPU ve sürücü, Docker/WSL bilgisi, Python ve paket sürümleri, model dosyasının SHA-256 özeti, git commit.
- **İstatistik:** Koşu başına p50/p95/p99; koşular arası medyan ve bootstrap ile %95 güven aralığı. Hızlanma = medyan FP32 / medyan INT8, güven aralığıyla. Aralıklar örtüşürse raporda “anlamlı fark yok” yazılır.
- **Bellek:** Model dosya boyutu, oturum açılışındaki tepe RSS, kararlı durum RSS.

### Varyant matrisi

| Varyant | Cihaz | Amacı |
| --- | --- | --- |
| FP32 | CPU | Referans |
| INT8 static QDQ, tensör başına | CPU | Temel nicemleme |
| INT8 static QDQ, kanal başına | CPU | Doğruluğu geri kazanma |
| INT8 karma hassasiyet (hassas katmanlar FP32) | CPU | H2 tutmazsa kurtarma yolu |
| INT8 dynamic | CPU | Negatif kontrol: CNN için önerilmediği gösterilir |
| FP32 | GPU (CUDA EP) | GPU referansı |
| FP16 | GPU (CUDA EP) | GPU hız kazancı |
| INT8 (NNCF, doğruluk kontrollü) | CPU (OpenVINO) | Bonus: ikinci backend |

Ek deneyler: NMS’li ve NMS’siz başlık için tespit sayısı–son işleme süresi saçılım grafiği (H3); 320/480/640 çözünürlük taramasıyla doğruluk–gecikme Pareto eğrisi; `intra_op_num_threads` 1/2/4/çekirdek sayısı taramasıyla ölçeklenme ve oversubscription noktası.

### Otomatik rapor

Tek komut (`make bench`) şunları üretir: varyant tablosu (mAP, p50/p95/p99, hızlanma ve güven aralığı, model MB, RSS MB), gecikme dağılımı (CDF), aşama kırılımı (yığılmış çubuk), doğruluk–gecikme Pareto grafiği, RSS–zaman grafiği ve “Sınırlamalar” paragrafı (dizüstü termal davranışı, WSL2 sanallaştırması). Hipotezlerin her biri “doğrulandı / çürütüldü” diye işaretlenir.

## Klasör yapısı (Clean Architecture)

Temel kural: iç katmanlar dış katmanları tanımaz. `domain` ve `ports` saf Python’dur; OpenCV, ONNX Runtime ya da FastAPI içe aktarmaz. Bu sayede boru hattının tamamı sahte bir dedektör ve sahte bir kaynakla, GPU’suz ve videosuz test edilebilir. Proje adı öneridir.

```text
edge-vision-bench/
├── README.md                  # sonuç tablosu, mimari, sınırlamalar, lisans tablosu
├── LICENSE
├── pyproject.toml             # bağımlılıklar + ruff + mypy + pytest ayarları
├── Makefile                   # make test | make bench | make up | make report
├── docker/
│   ├── Dockerfile.cpu
│   ├── Dockerfile.gpu         # CUDA EP
│   └── compose.yaml           # uygulama + MediaMTX + ffmpeg yayıncısı
├── configs/
│   ├── default.yaml
│   ├── bench_cpu.yaml
│   └── zones/example_zone.json
├── models/                    # git'e girmez; manifest.json: SHA-256, kaynak, lisans
├── scripts/                   # tek seferlik geliştirme araçları
│   ├── export_onnx.py         # ultralytics yalnızca burada kullanılır
│   ├── quantize.py            # quant_pre_process + static QDQ
│   └── fetch_eval_data.py
├── src/edgevision/
│   ├── domain/                # Frame, Detection, Track, Event, Span (saf Python)
│   ├── ports/                 # FrameSource, Detector, Tracker, EventSink, MetricsSink
│   ├── adapters/
│   │   ├── sources/           # file, rtsp, webcam (OpenCV)
│   │   ├── detectors/         # ort_yolo, openvino_yolo (bonus), fake
│   │   ├── trackers/          # bytetrack (trackers kütüphanesi), iou (referans)
│   │   └── sinks/             # jsonl_events, prometheus (bonus)
│   ├── pipeline/              # latest_slot, stages, runner, supervisor
│   ├── telemetry/             # span kaydı, histogram, system_monitor
│   ├── rules/                 # zone (poligon içinde nokta), ihlal olayları
│   ├── api/                   # FastAPI: mjpeg, ws_metrics, health
│   │   └── static/            # HTML/JS/CSS ve grafik kütüphanesi (CDN yok)
│   ├── bench/                 # protokol, doğruluk (pycocotools), rapor
│   └── config.py              # pydantic-settings ile doğrulanan ayarlar
├── tests/
│   ├── unit/                  # letterbox, NMS, zone, latest_slot, persentil
│   ├── contract/              # her Detector adaptörü aynı testleri geçer
│   ├── integration/           # sahte kaynak + sahte dedektör ile uçtan uca hat
│   ├── fault/                 # kaynak kopması, bozuk kare, GPU yok
│   └── fixtures/              # 5 sn'lik video, referans (golden) çıktılar
├── benchmarks/results/        # koşu JSON'ları + ortam manifestleri
├── docs/
│   ├── architecture.md        # Mermaid diyagramı
│   ├── adr/                   # 0001-onnx-runtime.md, 0002-threading.md ...
│   └── benchmark-report.md    # otomatik üretilir
└── .github/workflows/ci.yml   # lint + test + docker build + --network none testi
```

Bu yapının teknik lidere söyledikleri:

- **Port ve adaptör:** Yeni bir backend eklemek yalnızca `adapters/detectors/` altına bir dosya eklemek demektir; hatta dokunulmaz.
- **Sözleşme testleri:** Her dedektör adaptörü aynı test paketini geçmek zorundadır (çıktı şekli, koordinat sistemi, boş görüntüde boş sonuç).
- **Referans (golden) testler:** Ön ve son işleme, Ultralytics’in kendi çıktısıyla bir kez karşılaştırılıp dondurulur; sayısal bir regresyon anında yakalanır.
- **ADR’ler:** Her büyük kararın bağlamı, alternatifleri ve sonucu yazılıdır. Mülakatta “neden bunu seçtin?” sorusunun cevabı repoda hazırdır.
- **Araçlar:** `ruff` (lint ve biçim), `mypy` (tip kontrolü), `pytest` + `pytest-cov`, `pre-commit`.

## Uç durumlar ve güvenilirlik

Genel ilke: sistem çökmez, durumunu açıkça söyler ve kendini toparlar. Her durumun bir durum adı (örneğin `RECONNECTING`, `DEGRADED`), bir olay kaydı ve onu kanıtlayan bir testi vardır. Sağlık durumu `/health` uç noktasından ve panelden okunur.

| Durum | Sistem davranışı | Nasıl test edilir |
| --- | --- | --- |
| RTSP kaynağı koptu | Durum `RECONNECTING`; üstel bekleme (0,5 sn → 8 sn tavan, rastgele sapmalı); panelde son kare “ESKİ” damgasıyla durur; olay kaydedilir. OpenCV okuma çağrısı uzun süre bloklayabildiği için yakalama kendi thread’inde ve zaman aşımı bekçisiyle çalışır. | Testte MediaMTX konteyneri durdurulup yeniden başlatılır; birim testte sahte kaynak hata fırlatır |
| Video dosyası bitti | Canlı modda başa sarar, benchmark modunda düzgünce durur ve rapor yazar | Fixture videoyla entegrasyon testi |
| İşleme kaynaktan yavaş | Eski kareler atılır, düşen kare oranı ve kare yaşı panelde görünür; oran eşiği aşarsa `DEGRADED` uyarısı. Bonus: giriş çözünürlüğünü düşüren uyarlamalı mod | Sahte dedektöre yapay gecikme eklenir |
| Kuyruk dolması / bellek sızıntısı | Hatta sınırsız yapı yok: slotlar kapasite-1, telemetri halka tampon, kayıp izler süre sonunda silinir; letterbox tamponu yeniden kullanılır | 30 dk dayanıklılık (soak) testi; RSS eğimi eşiğin altında kalmalı; gerekirse `tracemalloc` ile karşılaştırma |
| GPU yok ya da CUDA EP yüklenemedi | `--device auto` ise CPU’ya düşer, panelde “CPU (yedek)” rozeti ve uyarı kaydı; kullanıcı `--device cuda` dediyse açık hata mesajıyla başlamaz | GPU’suz Docker imajında birim + entegrasyon testi |
| Termal kısıtlama (throttling) | Kayan medyan gecikme, başlangıç değerinin 1,3 katını geçerse “performans düşüşü” uyarısı; benchmarkta ABAB sıralama ve soğuma araları | Uzun koşuda gecikme–zaman grafiği; eşik mantığı sahte zaman serisiyle test edilir |
| Kalabalık sahne (yüzlerce tespit) | Tespit sayısına üst sınır (`max_det`), NMS öncesi en iyi k aday; NMS’siz başlık seçeneği | Yoğun sahneli fixture ile son işleme süresi sınırı |
| Bozuk kare veya decode hatası | Kare atlanır, sayacı artar; art arda N hata ise yeniden bağlanma | Bozuk bayt enjekte eden sahte kaynak |
| Model dosyası bozuk ya da yanlış | Açılışta SHA-256 manifestle karşılaştırılır; uymazsa net hata ile başlamaz (fail fast) | Değiştirilmiş model dosyasıyla test |
| Yavaş tarayıcı istemcisi | İstemciye yalnızca en son kare ve metrik gider; yavaş istemci hattı asla bekletmez | Kasıtlı yavaş WebSocket istemcisi |
| Kapatma sinyali (SIGTERM) | Yakalama durur, hat boşaltılır, günlükler diske yazılır, süreç temiz çıkar | `docker stop` sonrası günlük dosyası kontrolü |
| Ağ yok (air-gapped) | Çalışma anında indirme yok; modeller ve JS dosyaları imajın içinde | CI’da `docker run --network none` ile uçtan uca test |
| Windows’ta konteyner içinde webcam | Desteklenmez; webcam yalnızca yerel (Docker’sız) modda. Konteyner dosya veya RTSP kullanır | README’de açıkça belgelenir |

Webcam notu: USB kamerayı WSL2’ye usbipd ile bağlamak mümkün ama çekirdek sürücüsü ve Docker Desktop kısıtları nedeniyle kırılgan; kullanıcılar `/dev/video0` cihazının WSL dağıtımında görünüp konteynerde görünmediğini bildiriyor ([usbipd tartışması](https://www.github.com/dorssel/usbipd-win/discussions/879)). Bu yüzden Docker senaryosunu dosya ve RTSP üzerine kuruyoruz; RTSP’yi MediaMTX ve ffmpeg ile bir video dosyasını döngüde yayınlayarak simüle ediyoruz ([MediaMTX](https://github.com/aler9/mediamtx)).

## Sprint planı (yaklaşık 9 iş günü)

Plan, en riskli kısmı (sayısal doğruluk ve ölçüm) en başa, en görünür kısmı (panel) sona koyar. Panel güzel ama ölçüm yanlışsa proje çöker; tersi olursa yalnızca süs eksik kalır. Her sprintin bir çıkış kriteri var; kriter sağlanmadan sonrakine geçilmez.

1. **Sprint 0 – Kararlar ve iskelet (0,5 gün).** Bu dokümandaki soruların cevaplanması, ilk dört ADR, repo iskeleti, CI (lint + test), boş CPU Docker imajı.
   - Çıkış kriteri: `make test` yeşil; imaj `--network none` ile açılıyor.
2. **Sprint 1 – Doğru çıkarım (1,5 gün).** Domain ve port’lar, sahte dedektör, ONNX’e dönüştürme betiği, ONNX Runtime adaptörü (FP32), letterbox ve son işleme (NMS’li ve NMS’siz), referans testler. GIL’in gerçekten bırakıldığı burada ölçülür.
   - Çıkış kriteri: kutular Ultralytics çıktısıyla eşleşiyor; COCO val FP32 mAP dokümandaki değere yakın.
3. **Sprint 2 – Boru hattı ve telemetri (2 gün).** Yakalama thread’i, kapasite-1 slot, çıkarım işçisi, span kaydı ve histogramlar; dosya ve RTSP kaynakları (MediaMTX ile compose), supervisor ve yeniden bağlanma.
   - Çıkış kriteri: 10 dk koşuda bellek sabit; RTSP koparılınca sistem kendi dönüyor; sınırlı ve sınırsız kuyruk grafiği üretildi (H4).
4. **Sprint 3 – Nicemleme ve benchmark (2 gün).** `quantize.py` (static QDQ, tensör ve kanal başına), doğruluk değerlendirmesi, protokol çalıştırıcısı, ortam manifesti, otomatik rapor.
   - Çıkış kriteri: tek komutla FP32–INT8 raporu üretiliyor; H1, H2, H3 işaretlendi.
5. **Sprint 4 – Panel, takip ve kurallar (2 gün).** FastAPI MJPEG ve WebSocket metrikleri, gömülü grafik kütüphanesiyle panel, ByteTrack adaptörü, ROI ihlali ve JSONL olay günlüğü, GPU (CUDA EP) koşuları.
   - Çıkış kriteri: panelde canlı p95 ve düşen kare oranı; ROI’ye giren her iz için tek bir olay.
6. **Sprint 5 – Cilalama ve tampon (1 gün, gerekirse +2).** 30 dk dayanıklılık testi, README (GIF, mimari, sonuç tablosu, sınırlamalar, lisans tablosu), kısa demo videosu; zaman kalırsa seçtiğin 1–2 bonus özellik.
   - Çıkış kriteri: yabancı biri README’yi okuyup tek komutla demoyu ve benchmark’ı çalıştırabiliyor.

Risk: Sprint 1’deki sayısal eşleşme beklenenden uzun sürerse ilk kesilecek şey bonuslar, sonra GPU koşuları olur; ölçüm ve benchmark kesilmez.

## Birlikte karar vermemiz gereken sorular

Bu beş soru cevaplanmadan Sprint 0’a geçmiyoruz. Her birinde önerimi ve cevabın neyi değiştirdiğini yazdım.

1. **HP Victus’un tam işlemci ve ekran kartı modeli ne?** (Görev Yöneticisi → Performans sekmesinden görülebilir.) Intel mi AMD mi, VNNI var mı, NVIDIA RTX var mı? Bu cevap INT8 beklentimizi (H1), OpenVINO’nun bonus olarak anlamlı olup olmadığını ve GPU sprintini belirler.
2. **Hedef senaryo hangisi?** (a) İHA perspektifi: yukarıdan, küçük nesneler, hareketli kamera (VisDrone tarzı); (b) sabit gözetleme kamerası / İKA perspektifi: yer seviyesi, büyük nesneler. Önerim (a), çünkü savunma bağlamıyla daha güçlü bağ kurar; ama küçük nesne yüzünden mutlak mAP düşük çıkar. Lisansı net bir test videosu da seçmemiz gerekiyor.
3. **Model ve repo lisansı nasıl olsun?** (a) YOLO26n, repo AGPL-3.0 (açık kaynak olduğu için uyumlu); (b) Apache-2.0 hattı: RF-DETR Nano ya da D-FINE-N, repo Apache-2.0; (c) ikisi birden: ana model YOLO26n, ikinci adaptör olarak Apache-2.0 bir model. Önerim (a) ile başlayıp zaman kalırsa (c)’ye genişlemek; README’de lisans tablosu her durumda olacak.
4. **Arayüz ve sunum dili:** FastAPI + MJPEG + WebSocket + sade HTML/JS önerisini onaylıyor musun? README ve kod yorumları İngilizce mi olsun, Türkçe mi? Önerim İngilizce README (uluslararası değerlendiriciler) + Türkçe Medium yazısı.
5. **Hangi 1–2 bonus özellik?** Seçenekler: ihlal anında öncesi/sonrası klip kaydı, OpenVINO + NNCF, hareket algılama ile çıkarım kapısı, BoT-SORT kıyası, Prometheus `/metrics`, free-threaded Python deneyi. Önerim: İntel işlemciysen OpenVINO + NNCF, değilse klip kaydı + hareket kapısı.

Onayını ve bu sorulara cevaplarını bekliyorum. Cevaplar gelince ilk dört ADR’yi yazıp Sprint 0’ı başlatacağız.

## Kaynaklar

Modeller ve lisanslar

- [Ultralytics YOLO26 dokümanı](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics YOLO27 dokümanı (yayımlanmadı)](https://docs.ultralytics.com/models/yolo27)
- [Ultralytics lisans sayfası](https://www.ultralytics.com/license)
- [YOLO26 mimari ve benchmark makalesi (arXiv 2509.25164)](https://arxiv.org/html/2509.25164v5)
- [YOLO26 NMS’siz çerçeve analizi (arXiv 2601.12882)](https://arxiv.org/html/2601.12882v2)
- [RF-DETR lisansları](https://roboflow.com/model-licenses/rf-detr)
- [D-FINE](https://roboflow.com/model/d-fine) ve [DEIM](https://roboflow.com/model/deim)

Çıkarım ve nicemleme

- [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [ONNX Runtime thread yönetimi](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [OpenVINO: YOLOv8 doğruluk kontrollü nicemleme](https://docs.openvino.ai/2024/notebooks/yolov8-quantization-with-accuracy-control-with-output.html)

Metodoloji ve paralellik

- [MLPerf Inference Edge senaryoları](https://mlcommons.org/?p=100)
- [MLPerf Inference Benchmark makalesi](https://arxiv.org/abs/1911.02549)
- [Gil Tene: Coordinated Omission](https://groups.google.com/g/mechanical-sympathy/c/icNZJejUHfE)
- [Mitigating GIL Bottlenecks in Edge AI Systems (arXiv 2601.10582)](https://arxiv.org/pdf/2601.10582)
- [PEP 779: free-threaded Python](https://peps.python.org/pep-0779/)

Altyapı, veri ve referans projeler

- [Docker Desktop GPU desteği](https://docs.docker.com/desktop/features/gpu/)
- [CUDA on WSL kullanım kılavuzu](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [usbipd-win: konteynerde USB kamera tartışması](https://www.github.com/dorssel/usbipd-win/discussions/879)
- [MediaMTX](https://github.com/aler9/mediamtx)
- [VisDrone veri seti](https://github.com/VisDrone/VisDrone-Dataset)
- [Roboflow trackers sürüm notları](https://github.com/roboflow/trackers/releases)
- [Frigate NVR object detectors](https://docs.frigate.video/configuration/object_detectors)
- [Ultralytics YOLOv8-ONNXRuntime örneği](https://dagshub.com/Ultralytics/ultralytics/src/main/examples/YOLOv8-ONNXRuntime)
