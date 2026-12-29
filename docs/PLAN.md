# Edge Vision Bench — Aşama 2: Dokümantasyon ve Uygulama Planı

> Bu dosya, Claude Docs'taki canlı dokümanın 29 Aralık 2026 tarihli dışa aktarılmış kopyasıdır (Aşama 2 uygulama planı). · Sahibi: Dilara Bilişik

Bu doküman projenin tek doğruluk kaynağıdır (single source of truth). Kod bu plana göre yazılır; plandan sapma ancak yazılı bir ADR ve senin onayınla olur. Araştırma gerekçeleri Aşama 1 dokümanındadır; burada kararların uygulanabilir hali var.

## Çalışma sözleşmesi

Bu bölüm projeyi nasıl yürüteceğimi tanımlar. Her çalışma oturumuna bu bölümü ve sprint durumunu okuyarak başlarım; bir kural ile acele arasında kalırsam kural kazanır.

### Doğrulama işaretleri

Dokümandaki her teknik iddia üç etiketten birini taşır:

- **\[Doğrulandı\]**: Resmî doküman, PyPI kaydı ya da kurulu paketin kendisi üzerinde kontrol edildi; kaynağı yanında yazılı.
- **\[Doğrulanmalı\]**: Henüz kanıtlanmadı. Hangi sprintte, hangi komutla doğrulanacağı yazılı. Doğrulanmadan üzerine kod inşa edilmez.
- **\[Hedef\]**: Bizim koyduğumuz eşik (ör. bellek eğimi). Dış kaynaklı bir iddia değil, kabul ölçütü.

Bu dokümandaki \[Doğrulandı\] maddeleri 29 Aralık 2026’da kontrol edildi: PyPI sürüm ve bağımlılık kayıtları okundu; ONNX Runtime 1.32.0, OpenCV 5.1.0.95 ve FastAPI 0.170.1 geçici bir ortama kurulup fonksiyon imzaları doğrudan incelendi.

### Onay beklemeden yapacaklarım

- Dokümantasyon, klasör ve repo iskeleti kurulumu
- Onaylanmış plana göre kodlama
- Test yazma ve çalıştırma
- Küçük hataları (import, tip, yazım, test kırılması) düzeltip yeniden deneme; en fazla 3 deneme

### Durup onayını bekleyeceğim durumlar

- Ana mimariyi, bir kütüphane seçimini ya da bir ADR kararını değiştirmek
- Büyük dosya veya klasör silmek
- 2–3 denemede çözülemeyen bir hata
- Bir \[Doğrulanmalı\] maddesinin yanlış çıkması ve bunun planı değiştirmesi
- GitHub’a push, dışarıya dokunan her işlem ve maliyet doğuran her şey

### Halüsinasyona karşı beş kural

1. Bir API adını veya parametresini kullanmadan önce kurulu paket üzerinde (introspection) ya da resmî dokümanda doğrularım.
2. Sürüm numaraları lock dosyasından gelir; ezberden sürüm yazılmaz.
3. Bir test geçmeden “çalışıyor” denmez. Özet, çalıştırılan komutu ve çıktısını içerir.
4. Performans sayıları yalnızca benchmark aracının ürettiği dosyalardan alınır; elle yazılmaz, yuvarlanarak güzelleştirilmez.
5. Plan dışı bir fikir önce ADR taslağı olarak yazılır, onayından sonra uygulanır.

### Her adımın sonunda bırakacağım özet

- **Yapılanlar:** Ne bitti?
- **Değişen dosyalar:** Liste
- **Testler:** Çalıştırılan komut ve sonucu (geçen / kalan sayısı)
- **Ölçümler:** Varsa, hangi sonuç dosyasından geldiğiyle
- **Riskler ve açık konular:** Doğrulanamayan ya da ertelenen şeyler
- **Sıradaki adım:** Bir sonraki görev ve onay gerekip gerekmediği

### Bitti tanımı (Definition of Done)

Bir görev şu beş koşul sağlanınca biter: kod ve testi yazıldı; `ruff` ve `mypy` temiz; testler ilgili gereksinim kimliğiyle (REQ-…) işaretli; ilgili doküman ve ADR güncel; özet yazıldı.

### Commit kuralları

Commit’ler senin adınla (Dilara Bilişik) atılır, Claude adıyla değil. Mesajlar Conventional Commits biçimindedir (`feat:`, `fix:`, `test:`, `docs:`). Push için onayın gerekir; hangi e-posta adresinin kullanılacağı açık sorular bölümünde.

## Bölüm 1 — Proje manifestosu ve fark yaratma stratejisi

**Manifesto:** Edge Vision Bench; kısıtlı donanımda ve ağsız çalışan, her performans iddiasını ölçümle, her kararı yazılı gerekçeyle, her arızayı olay kaydıyla kanıtlayan bir görüntü işleme hattıdır. “Model çalışıyor” demez; “bu bütçeyi, bu donanımda, bu olasılıkla tutuyor; tutmadığında şunu yapıyor” der.

### Fark yaratacak dört mühendislik fikri

Her fikir Aşama 1’deki temel planın (ölçüm, backpressure, nicemleme raporu, dayanıklılık) üstüne kurulur ve aynı kodu yeniden kullanır. Maliyetler benim tahminimdir.

**1. Gereksinimden kanıta izlenebilirlik zinciri**

- **Ne:** Her davranış bir gereksinim kimliği taşır (ör. `REQ-REL-001: RTSP koparsa kaynak geri geldiğinde 10 sn içinde otomatik dönüş`). Her test, doğruladığı kimliği bir pytest işaretiyle taşır. Bir betik bu ikisini eşleştirip `docs/traceability.md` matrisini üretir: gereksinim → test → son sonuç → kanıt dosyası. Performans gereksinimleri `budgets.yaml` dosyasında sayısal eşiklerdir; benchmark çıktısı bunlara karşı GEÇTİ/KALDI yazar.
- **Neden etkili:** Savunma projeleri gereksinim izlenebilirliğiyle yürür; öğrenci projelerinin neredeyse hiçbiri gereksinimle düşünmez. Bu matris “bu kişi sistem mühendisliğini biliyor” mesajını tek sayfada verir. Standarda uyum iddiası yapmayız; yalnızca disiplini gösteririz.
- **Kanıt:** Üretilen matris; CI, testi olmayan bir gereksinim bulursa başarısız olur.
- **Maliyet:** Yaklaşık 0,5 gün.

**2. Kuyruk gecikmesi adli analizi ve kara kutu kaydı**

- **Ne:** Her karenin aşama zaman damgaları kompakt bir CSV’ye yazılır (uçuş kayıt cihazı mantığı). Sistem en yavaş 20 kareyi; aşama kırılımı, tespit sayısı, o anki CPU ve bellek durumu ve küçük bir görüntüsüyle saklar. Rapor her biri için baskın aşamayı otomatik yazar: “#1: 212 ms, %81’i son işleme, sahnede 143 tespit” gibi.
- **Neden etkili:** Projelerin çoğu ortalamayı gösterir. Biz en kötü durumu açıklarız; teknik liderin asıl sorusu budur.
- **Kanıt:** Kasıtlı bir takılma enjekte eden test, o kareyi doğru aşamayla birinci sırada bulmalı.
- **Maliyet:** Yaklaşık 0,5–1 gün.

**3. Çalışma zarfı (operating envelope) haritası**

- **Ne:** Docker’ın CPU ve bellek sınırlarıyla birkaç “edge profili” tanımlanır (ör. 2 çekirdek/2 GB, 4 çekirdek/4 GB, tam dizüstü). Her profil, model varyantlarıyla (FP32/INT8 × 320/480/640 piksel) çaprazlanır. Çıktı bir ısı haritasıdır: hangi donanım bütçesinde hangi varyant p99 bütçesini tutuyor ve kaç mAP kaybediyor.
- **Neden etkili:** Bir sistem mühendisinin gerçek sorusu “model kaç FPS?” değil, “şu kartı seçersek hangi modeli çalıştırabiliriz?” sorusudur.
- **Dürüstlük sınırı:** x86 çekirdek sınırlamak, ARM ya da NPU’lu gerçek bir kenar cihazı birebir taklit etmez; README bunu açıkça yazar.
- **Kanıt:** README’de ısı haritası ve tablo.
- **Maliyet:** Yaklaşık 0,5 gün (benchmark aracını yeniden kullanır).

**4. Kendini koruyan hat: kademeli bozulma kontrolcüsü**

- **Ne:** Gecikme bütçesi üst üste aşılırsa sistem bir merdivenden iner. L0 normal; L1 arayüz kodlamasını seyreltir; L2 önceden yüklenmiş INT8 modele geçer; L3 her ikinci karede çıkarım yapar, arada takipçi tahminiyle devam eder. Durum düzelince histerezisle geri çıkar; her geçiş bir olaydır.
- **Neden etkili:** Otonom sistemler geri kalmak yerine kontrollü biçimde kabiliyet düşürür. Demo güçlüdür: çalışırken konteynerin CPU’su kısılır, panel seviyenin yükseldiğini ve p95’in bütçeye döndüğünü gösterir.
- **Kanıt:** Karar mantığı saf bir fonksiyondur; yapay gecikme serileriyle (yükselme, salınım, toparlanma) birim testi yapılır. Demo GIF’i ve olay günlüğü.
- **Maliyet:** Yaklaşık 1 gün.

### Her durumda olacak hijyen öğeleri

- **Çevrimdışılık kanıtı:** CI’da konteyner `--network none` ile uçtan uca çalıştırılır.
- **Tedarik zinciri:** Her sürümde SBOM (`cyclonedx-bom`) ve bağımlılık lisans raporu (`pip-licenses`) üretilir; model dosyaları SHA-256 manifestiyle doğrulanır.
- **ADR’ler:** Her büyük kararın bağlamı, alternatifleri ve sonucu yazılıdır.
- **Dürüst negatif sonuçlar:** Örneğin “dynamic INT8 daha yavaş çıktı, nedeni şu” raporda saklanmaz, açıklanır.

### 30 saniye testi: teknik lider README’de sırayla ne görmeli?

1. Tek cümlelik değer önerisi ve donanım: “Dizüstü CPU’da, ağsız, p99 X ms” (X benchmark’tan gelir).
2. Rozetler: CI, test kapsamı, lisans, “offline-verified”, SBOM.
3. 10 saniyelik GIF: canlı panel, p99 göstergesi, bozulma seviyesinin değiştiği an.
4. Sonuç tablosu: varyant, mAP, p50/p95/p99, güven aralıklı hızlanma, model MB. Tamamı otomatik üretilir.
5. Dört maddelik “Engineering highlights”; her madde kanıt dosyasına bağlanır.
6. Mermaid mimari diyagramı.
7. Tek komutla çalıştırma: `make demo`, `make bench`.
8. “Limitations” bölümü: neyin ölçülmediği, neyin taklit olduğu.
9. Bağlantılar: ADR’ler, izlenebilirlik matrisi, benchmark protokolü.

Kodda da görünmesi gerekenler: temiz commit geçmişi, görünür bir `tests/` klasörü, tip ipuçları, notebook’a gömülü mantık olmaması.

### Mülakatta anlatacağın üç hikâye

- **NMS ve kuyruk gecikmesi:** “Kalabalık sahnede p99 neden artıyor? Ölçtüm, NMS’siz başlıkla karşılaştırdım.”
- **INT8 gerçeği:** “INT8 benim işlemcimde şu kadar hızlandı (ya da hızlanmadı), çünkü VNNI…”
- **Arıza anı:** “Kamera koptuğunda sistem şu durumlara geçiyor, şu olayları yazıyor, şu sürede dönüyor; testi burada.”

### Yapmayacaklarımız

- Savunma standardına uygunluk iddiası
- Model eğitimi ya da ince ayar (fine-tuning)
- Bulut servisi, çalışma anında indirme
- TensorRT, WebRTC, React (gelecek iş olarak not düşülür)

## Bölüm 2.1 — Mimari ilkeler, veri modelleri ve port sözleşmeleri

Mimari, “iç katmanlar dış katmanları tanımaz” kuralına dayanır. Bu sayede hattın tamamı; sahte kaynak, sahte dedektör ve sahte saatle GPU’suz, videosuz ve deterministik biçimde test edilir.

### Yedi ilke

1. **Bağımlılık yönü:** `domain` ← `ports` ← `vision`, `pipeline`, `telemetry`, `rules`, `bench` ← `adapters` ← `app` (runtime, CLI, API). `domain` ve `ports` yalnızca standart kütüphaneyi ve NumPy’yi içe aktarır. Bunu `ast` ile importları tarayan bir test zorlar; ek araç gerekmez.
2. **Dosya başına tek sorumluluk:** Bir dosyanın değişmesi için tek bir nedeni olur (Bölüm 2.3).
3. **Sınırlı yapılar:** Çalışma yolunda sınırsız kuyruk, sınırsız liste ya da sınırsız sözlük yoktur. Her tampon kapasitesiyle tanımlanır.
4. **Enjekte edilen zaman:** Hiçbir modül saati doğrudan okumaz; `Clock` portunu kullanır. Testlerde `FakeClock` zamanı elle ilerletir.
5. **Başlarken sert, çalışırken yumuşak:** Geçersiz ayar, bozuk model dosyası ya da zorunlu tutulan GPU’nun bulunmaması başlangıçta açık bir hatayla durdurur. Çalışırken oluşan hatalar ise durum değişikliğine ve olaya dönüşür.
6. **Çalışma anında ağ ve ağır bağımlılık yok:** Çalışma kodu `ultralytics`, `torch` ya da `requests` içe aktarmaz. Bunu da bir import testi doğrular.
7. **Tek süreç, çok thread:** Tüm zaman damgaları aynı süreçteki monotonik saatten gelir; bu yüzden birbirleriyle doğrudan karşılaştırılabilir.

### Koordinat ve veri kuralları

- Kutular `xyxy` biçimindedir, `float32`, kaynak görüntünün piksel koordinatlarındadır; orijin sol üst köşe.
- Bölge (zone) poligonları görüntü boyutuna göre normalleştirilmiş \[0, 1\] koordinatlardadır; çözünürlük değişse de geçerli kalır.
- Görüntüler OpenCV’nin doğal biçimi olan `uint8` BGR, `H×W×3` dizilerdir.
- Tespitler nesne başına Python nesnesi olarak değil, dizi kümesi olarak taşınır (struct-of-arrays). Böylece IoU ve NMS vektörel hesaplanır, çöp toplayıcı baskısı azalır.

### Domain veri modelleri

| Model | Alanlar | Değişmezler (invariants) |
| --- | --- | --- |
| `Frame` | `frame_id`, `image`, `t_capture_ns`, `source_pos_ms` (dosyada), `trace` | `frame_id` kaynak başına kesin artan; `image` yazılmaz, çizim kopya üzerinde yapılır |
| `FrameTrace` | `frame_id`; aşama damgaları (`t_capture`, `t_dequeue`, `t_pre_done`, `t_infer_done`, `t_post_done`, `t_track_done`, `t_rules_done`); `n_detections`, `n_tracks`, `dropped_before` | Damgalar monoton artan; `durations_ms()` saf fonksiyon |
| `PreprocessMeta` | `scale`, `pad_x`, `pad_y`, `src_w`, `src_h`, `input_w`, `input_h` | Letterbox dönüşümünü tersine çevirmek için yeterli bilgi |
| `Detections` | `boxes (N,4) float32`, `scores (N,) float32`, `class_ids (N,) int32` | Üç dizinin uzunluğu aynı; N = 0 geçerli |
| `Tracks` | `Detections` alanları + `track_ids (N,) int64` | Bir karede aynı kimlik iki kez yok |
| `Event` | `kind`, `t_ns`, `frame_id` (isteğe bağlı), `data` (düz anahtar–değer) | JSON’a doğrudan yazılabilir |
| `EventKind` | `ZONE_ENTER`, `ZONE_EXIT`, `SOURCE_LOST`, `SOURCE_RECOVERED`, `BACKEND_FALLBACK`, `DEGRADATION_CHANGED`, `BUDGET_BREACH`, `WORKER_RESTARTED` | Kapalı liste; yeni tür ADR ister |
| `HealthState` | `STARTING`, `RUNNING`, `DEGRADED`, `RECONNECTING`, `STOPPING`, `STOPPED`, `FAILED` | Geçişler Bölüm 2.2’deki durum makinesine uyar |
| `DegradationLevel` | `L0`–`L3` | Bir tikte en fazla bir seviye değişir |

### Port sözleşmeleri

Portlar `typing.Protocol` ile tanımlanır. Her adaptör ilgili sözleşme test paketini (`tests/contract/`) geçmek zorundadır.

| Port | Metotlar | Sözleşme |
| --- | --- | --- |
| `FrameSource` | `open()`, `read() → Frame veya None`, `close()`; özellikler `name`, `nominal_fps`, `is_live` | `None` = şu an kare yok; kopma `SourceLostError`, dosya sonu `EndOfStream` fırlatır; `close()` iki kez çağrılabilir |
| `Detector` | `warmup(n)`, `preprocess(image) → (tensor, PreprocessMeta)`, `infer(tensor) → ham çıktılar`, `postprocess(ham, meta) → Detections`; özellikler `name`, `precision`, `input_size`, `active_provider` | Üç adım ayrı çağrılır ki hat her birini aynı biçimde zamanlayabilsin; tensör `float32`, NCHW, \[0, 1\]; kutular kaynak koordinatında; tek thread’den kullanılır |
| `Tracker` | `update(detections, frame_id) → Tracks`, `predict_only(frame_id) → Tracks`, `reset()` | `predict_only`, bozulma seviyesi L3’te atlanan kareler içindir; kayıp izler süre sonunda silinir |
| `EventSink` | `emit(event)` | Bloklamaz, hata fırlatmaz; hattı asla durdurmaz |
| `TraceSink` | `record(trace)` | Bloklamaz; kapasitesi sınırlıdır |
| `Clock` | `now_ns()`, `sleep_until_ns(t)` | Monotonik; gerçek uygulama `time.perf_counter_ns` kullanır |

### Hata sınıfları

| Hata | Kim fırlatır | Kim yakalar | Sonuç |
| --- | --- | --- | --- |
| `ConfigError` | Ayar yükleyici | CLI | Başlamaz, hatalı alanı yazar |
| `ModelIntegrityError` | Model doğrulayıcı | Runtime | Başlamaz (SHA-256 uyuşmazlığı) |
| `BackendUnavailableError` | ONNX Runtime oturum kurucusu | Runtime | Zorunlu modda başlamaz; otomatik modda CPU’ya düşer ve olay üretir |
| `SourceOpenError` | Kaynak adaptörü | Supervisor | Canlı kaynakta yeniden deneme; benchmark modunda başlamaz |
| `SourceLostError` | Kaynak adaptörü | Yakalama işçisi → Supervisor | `RECONNECTING` durumu, üstel bekleme |
| `EndOfStream` | Dosya kaynağı | Yakalama işçisi | Döngü (canlı demo) ya da düzgün kapanış (benchmark) |
| Beklenmeyen hata | Herhangi bir işçi | İşçi sarmalayıcısı → Supervisor | Kayıt + olay + işçinin yeniden başlatılması; dakikada N’den fazlaysa `FAILED` |

## Bölüm 2.2 — Eşzamanlılık, zaman damgaları ve arıza tasarımı

Hat beş thread ve üç adet kapasitesi 1 olan slottan oluşur. Hiçbir aşama bir sonrakini beklemez; canlı modda bellekte aynı anda en fazla dört kare bulunur. Bu, 1080p’de yaklaşık 25 MB’lık sabit bir üst sınır demektir (1920 × 1080 × 3 bayt ≈ 6,2 MB/kare).

### Thread ve slot modeli

```mermaid
flowchart LR
    SRC["FrameSource"] --> CAP["capture thread"]
    CAP -- "put: üzerine yaz ya da bekle" --> SIN[("slot_in, kapasite 1")]
    SIN -- "get, zaman aşımı 0,5 sn" --> INF["inference thread<br/>pre, infer, post, track, rules"]
    INF --> SOUT[("slot_out, kapasite 1")]
    INF --> TR[("TraceRingBuffer")]
    INF --> EV["EventSink"]
    SOUT -- "yalnızca izleyici varsa" --> ENC["encoder thread<br/>çizim + JPEG"]
    ENC --> SJ[("slot_jpeg, kapasite 1")]
    SJ --> MJ["MJPEG istemcileri<br/>threadpool"]
    TR --> WS["WebSocket yayıncısı<br/>asyncio"]
    MON["system-monitor thread"] --> WS
    SUP["supervisor thread, 2 Hz"] -. "heartbeat, durum" .-> CAP
    SUP -. "bozulma seviyesi" .-> INF
```

| Thread | Girdi | Çıktı | Engelleme politikası |
| --- | --- | --- | --- |
| `capture` | `FrameSource.read()` | `slot_in` | Canlı mod: üzerine yazar, eski kare atılır. Çevrimdışı mod: tüketici alana kadar bekler |
| `inference` | `slot_in` | `slot_out`, `TraceSink`, `EventSink` | 0,5 sn zaman aşımlı `get`; böylece durdurma sinyalini ve heartbeat’i kaçırmaz |
| `encoder` | `slot_out` | `slot_jpeg` | Yalnızca izleyici varsa ve en fazla `max_ui_fps` hızında çalışır; çizim kare kopyasına yapılır |
| `system-monitor` | `psutil`, NVML | Sistem örnekleri halka tamponu | 1 Hz |
| `supervisor` | Heartbeat’ler, pencere istatistikleri | Durum değişimi, olay, yeniden bağlanma | 2 Hz tik |
| Ana thread (uvicorn) | HTTP, WebSocket | — | Asenkron. MJPEG üreteci senkron yazılır; Starlette senkron iteratörleri threadpool’da çalıştırır \[Doğrulandı: Starlette 1.11.2 kaynağında `iterate_in_threadpool`\]. Bu yüzden eş zamanlı MJPEG istemcisi sayısı sınırlanır (`max_stream_clients`, varsayılan 4) |

### LatestSlot tasarımı

- **Arabirim:** `put(item) → üzerine yazıldı mı`, `put_blocking(item, timeout)`, `get(timeout) → (öğe, aradan düşen kare sayısı)` ya da `None`, `close()`, `stats()`.
- **İç yapı:** Tek bir `threading.Condition`; tutulan öğe, bir sıra numarası, `closed` bayrağı ve `puts`, `drops`, `gets` sayaçları.
- **Neden `queue.Queue(maxsize=1)` değil:** “Eskisini at, yenisini koy” için üreticinin önce `get_nowait`, sonra `put` yapması gerekir; bu iki adım arasında tüketici araya girebilir (yarış durumu). Ayrıca düşen kare sayacı yoktur. Özel slot kısa, kilitle korunan ve tamamen test edilebilir bir yapıdır.
- **Kapatma:** `close()` bekleyen tüm thread’leri uyandırır; `get` artık `None` döner. Böylece kapanışta aslı kalan thread olmaz.

### Çalışma modları

| Mod | Kaynak hızı | Slot politikası | Kullanım |
| --- | --- | --- | --- |
| Canlı (`live`) | Gerçek zamanlı: RTSP ve webcam doğal hızında; dosya, video zaman damgasına göre bekletilerek | Üzerine yazma | Demo, kare yaşı ve düşen kare ölçümü |
| Çevrimdışı (`offline`) | Olabildiğince hızlı | Bekleyen put; kare düşmez | Benchmark, doğruluk, H4 deneyinin karşılaştırma kolu |

### Zaman damgaları

Tüm damgalar `Clock.now_ns()` ile, yani gerçek uygulamada `time.perf_counter_ns()` ile alınır ve `FrameTrace` içinde taşınır.

| Damga | Nerede atılır | Thread |
| --- | --- | --- |
| `t_capture` | `read()` çözülmüş kareyi döndüğü an | capture |
| `t_dequeue` | `slot_in.get()` kareyi verdiği an | inference |
| `t_pre_done` | Letterbox ve normalizasyon bitti | inference |
| `t_infer_done` | `session.run` döndü | inference |
| `t_post_done` | Kod çözme ve NMS (ya da NMS’siz kod çözme) bitti | inference |
| `t_track_done` | Takipçi güncellendi | inference |
| `t_rules_done` | Bölge kuralları değerlendirildi | inference |
| `t_encoded` | JPEG hazır (ayrı görüntü izi, `frame_id` ile bağlı) | encoder |

Türetilen metrikler: kuyruk bekleme = `t_dequeue − t_capture`; aşama süreleri ardışık damgaların farkı; **tespit uçtan uca** = `t_rules_done − t_capture`; görüntü uçtan uca = `t_encoded − t_capture`. Bilinen sınır: `t_capture` kod çözümden sonra alınır; kameranın pozlama anı ve kod çözme süresi ölçüme dahil değildir. README’de bu yazılır.

### Sağlık durum makinesi

```mermaid
stateDiagram-v2
    [*] --> STARTING
    STARTING --> RUNNING: ilk kare işlendi
    STARTING --> FAILED: ayar, model veya zorunlu GPU hatası
    RUNNING --> RECONNECTING: kaynak koptu veya okuma zaman aşımı
    RECONNECTING --> RUNNING: kaynak yeniden açıldı
    RECONNECTING --> FAILED: deneme sınırı aşıldı (yalnızca benchmark)
    RUNNING --> DEGRADED: bütçe ihlali sürdü veya CPU'ya düşüldü
    DEGRADED --> RUNNING: histerezis penceresi temiz
    DEGRADED --> RECONNECTING: kaynak koptu
    RUNNING --> STOPPING: SIGTERM veya kullanıcı
    DEGRADED --> STOPPING: SIGTERM veya kullanıcı
    RECONNECTING --> STOPPING: SIGTERM veya kullanıcı
    STOPPING --> STOPPED
    STOPPED --> [*]
    FAILED --> [*]
```

`DEGRADED` durumu bir neden kümesi taşır (`cpu_fallback`, `budget`, `drop_rate`). Küme boşalunca durum `RUNNING`’e döner. Canlı kaynakta yeniden bağlanma sınırsızdır; benchmark modunda sınırlıdır ki koşu sessizce yarım kalmasın.

### Arıza ve fallback senaryoları

| Tetik | Algılama | Eylem | Olay | Test |
| --- | --- | --- | --- | --- |
| CUDA EP yüklenemedi | Oturum kurulduktan sonra `session.get_providers()[0]` istenen sağlayıcı değil | Otomatik mod: CPU oturumu; zorunlu mod: `BackendUnavailableError` | `BACKEND_FALLBACK` | `tests/fault/test_provider_fallback.py` (oturum fabrikası taklit edilir) |
| Kaynak koptu | `SourceLostError` ya da `read_timeout_s` boyunca kare yok | Kapat, üstel bekle (0,5 → 8 sn tavan, ±%20 rastgele sapma), yeniden aç | `SOURCE_LOST`, `SOURCE_RECOVERED` | `tests/fault/test_source_lost.py` |
| Okuma çağrısı takıldı | Capture heartbeat’i `2 × read_timeout_s`’den eski | Birincil savunma OpenCV okuma zaman aşımı (`CAP_PROP_READ_TIMEOUT_MSEC`) \[Doğrulandı: sabit OpenCV 5.1’de var; Windows’taki davranışı Doğrulanmalı, Sprint 3\]. İkincil: eski thread bırakılır, yeni capture işçisi kurulur, sayacı artar | `SOURCE_LOST` | Sonsuza dek bloklayan sahte kaynak |
| Bir karede çıkarım hatası | İstisna | Kare atlanır; ardışık 5 hatada oturum yeniden kurulur; o da olmazsa `FAILED` | `WORKER_RESTARTED` | Belirli karede hata fırlatan sahte dedektör |
| İşçi thread’i öldü | Sarmalayıcı yakalar | Kayıt, yeniden başlatma (dakikada en fazla 3), sonra `FAILED` | `WORKER_RESTARTED` | Rastgele hata fırlatan sahte aşama |
| Bütçe ihlali | Pencere p95 > bütçe | Bozulma kontrolcüsü (aşağıda) | `BUDGET_BREACH`, `DEGRADATION_CHANGED` | Yapay gecikme serileri |
| Olay günlüğü yazılamıyor | Yazma hatası | Olay atılır, sayacı artar; hat durmaz; `/health` gösterir | — | Salt okunur dizinle test |
| Yavaş tarayıcı istemcisi | İstemci tamponu dolu | İstemciye yalnızca en son kare/metrik gider | — | Kasıtlı yavaş WebSocket istemcisi |

### Kademeli bozulma kontrolcüsü

| Seviye | Eylem | Bedeli |
| --- | --- | --- |
| L0 | Normal çalışma | — |
| L1 | Arayüz kodlama hızı yarıya, JPEG kalitesi düşer | Yalnızca görüntü kalitesi |
| L2 | Önceden yüklenmiş INT8 oturumuna geçiş | Benchmark’ta ölçülen doğruluk kaybı |
| L3 | Her ikinci karede çıkarım; arada takipçinin `predict_only` tahmini | Yeni bir nesne en fazla bir kare geç görülür |

Karar kuralı \[Hedef, ayarlanabilir\]: 1 sn’lik pencerelerde tespit uçtan uca p95 ölçülür. Üst üste 3 pencere bütçeyi aşarsa bir seviye yukarı; üst üste 10 pencere bütçenin 0,7 katının altında kalırsa bir seviye aşağı. Her değişimden sonra 3 sn bekleme süresi var. Mantık, `decide(seviye, pencere_istatistiği, iç_durum, ayar)` biçiminde saf bir fonksiyondur; saat ya da thread bilmez.

### Thread ve çekirdek bütçesi

- ONNX Runtime: `intra_op_num_threads` varsayılanı fiziksel çekirdek sayısı eksi 2 \[Hedef; Sprint 5’teki taramayla kesinleşir\]; `inter_op_num_threads = 1`; `graph_optimization_level = ORT_ENABLE_ALL` \[Doğrulandı: ORT 1.32’de bu öznitelikler ve enum değeri mevcut\].
- OpenCV: `cv2.setNumThreads(2)` \[fonksiyon Doğrulandı, değer Hedef\]; capture ve encoder thread’lerinin inference ile çekirdek kavgasını önler.
- Fiziksel çekirdek sayısı `psutil.cpu_count(logical=False)` ile alınır ve ortam manifestine yazılır.

## Bölüm 2.3 — Dosya bazlı tasarım

Her dosyanın tek bir sorumluluğu ve değişmesi için tek bir nedeni var. Tablolarda “Sprint” sütunu dosyanın ilk oluşturulduğu sprinti gösterir. Sınıf ve fonksiyon adları bu planın sözleşmesidir; kodda farklı bir ad gerekirse bu tablo güncellenir. Paket kökü `src/edgevision/`.

### Paket kökü, domain ve portlar

| Dosya | Tek sorumluluk | Ana sınıf ve fonksiyonlar | Sprint |
| --- | --- | --- | --- |
| `__init__.py` | Paket sürümü | `__version__` | 0 |
| `cli.py` | Komut satırı girişi | Alt komutlar: `run`, `bench`, `eval`, `report`, `verify-model`, `envelope`, `version` (argparse) | 0 |
| `config.py` | Ayar şeması ve yükleme | `AppConfig` ve alt modelleri (pydantic), `load_config(path, overrides)` | 3 |
| `domain/frame.py` | Kare ve iz modeli | `Frame`, `FrameTrace.durations_ms()` | 1 |
| `domain/detections.py` | Tespit ve iz dizileri | `Detections`, `Tracks`, `empty_detections()` | 1 |
| `domain/events.py` | Olay modeli | `Event`, `EventKind` | 1 |
| `domain/health.py` | Durum ve seviye türleri | `HealthState`, `DegradationLevel` | 1 |
| `domain/errors.py` | Hata sınıfları | Bölüm 2.1’deki tablo | 1 |
| `ports/interfaces.py` | Port sözleşmeleri | `FrameSource`, `Detector`, `Tracker`, `EventSink`, `TraceSink`, `Clock` (Protocol) | 1 |
| `core/clock.py` | Zaman kaynağı | `MonotonicClock`, `FakeClock` | 1 |

### Görüntü matematiği (`vision/`)

| Dosya | Tek sorumluluk | Ana fonksiyonlar | Sprint |
| --- | --- | --- | --- |
| `vision/letterbox.py` | Oranı koruyan yeniden boyutlandırma ve tersi | `letterbox(image, size) → (tensor, meta)`, `unletterbox_boxes(boxes, meta)` | 2 |
| `vision/nms.py` | IoU ve NMS (NumPy) | `iou_matrix`, `nms`, `batched_nms` | 2 |
| `vision/yolo_decode.py` | Model çıktısını tespitlere çevirme | `decode_one_to_many(...)` (NMS’li başlık), `decode_end_to_end(...)` (NMS’siz başlık), `select_decoder(output_shape)` | 2 |
| `vision/draw.py` | Çizim katmanı | `render_overlay(image, tracks, zones, hud)` | 7 |

Letterbox dolgu değeri ve eşik varsayılanları Ultralytics ile aynı olmalı; bu değerler ezberden değil, Sprint 2’deki referans (golden) testle sabitlenir \[Doğrulanmalı\].

### Adaptörler (`adapters/`)

| Dosya | Tek sorumluluk | Ana sınıf ve fonksiyonlar | Sprint |
| --- | --- | --- | --- |
| `sources/file_source.py` | Video dosyasından kare | `FileSource(path, paced, loop)` | 3 |
| `sources/rtsp_source.py` | RTSP akışından kare, zaman aşımlarıyla | `RtspSource(url, open_timeout_ms, read_timeout_ms)` | 3 |
| `sources/webcam_source.py` | Yerel kamera (yalnızca Docker dışı) | `WebcamSource(index)` | 3 |
| `sources/synthetic_source.py` | Deterministik yapay kareler (CI için) | `SyntheticSource(size, fps, n_objects, seed)` | 1 |
| `detectors/ort_session.py` | ONNX Runtime oturumu kurma ve sağlayıcı doğrulama | `build_session(model_path, provider, threads) → (session, active_provider)` | 2 |
| `detectors/ort_yolo_detector.py` | YOLO26 ONNX dedektörü | `OrtYoloDetector` (Detector sözleşmesi) | 2 |
| `detectors/fake_detector.py` | Senaryolu sahte dedektör | `FakeDetector(script, latency_ms, fail_at)` | 1 |
| `detectors/model_registry.py` | Model dosyası bütünlüğü | `verify_model(path, manifest) → ModelInfo` (SHA-256) | 2 |
| `trackers/assignment.py` | Maliyet matrisinde eşleştirme | `linear_assignment(cost, max_cost)` (SciPy `linear_sum_assignment` sarmalayıcısı) | 6 |
| `trackers/kalman.py` | Kutu için sabit hız Kalman filtresi | `KalmanBoxFilter` | 6 |
| `trackers/bytetrack.py` | ByteTrack, kendi uygulamamız (karar: 29 Aralık) | `ByteTracker` | 6 |
| `trackers/iou_tracker.py` | Basit referans takipçi | `IouTracker` | 6 |
| `sinks/jsonl_event_sink.py` | Olayları diske yazma | `JsonlEventSink(path, max_buffer)` | 3 |
| `sinks/memory_sinks.py` | Test için bellek içi hedefler | `InMemoryEventSink`, `InMemoryTraceSink` | 1 |

### Kurallar, boru hattı ve telemetri

| Dosya | Tek sorumluluk | Ana sınıf ve fonksiyonlar | Sprint |
| --- | --- | --- | --- |
| `rules/zones.py` | Bölge tanımı ve geometri | `Zone`, `point_in_polygon`, `load_zones(path)` | 6 |
| `rules/zone_monitor.py` | İz başına giriş/çıkış durumu | `ZoneMonitor(zones, debounce_frames).update(tracks, frame_id, size) → list[Event]` | 6 |
| `pipeline/latest_slot.py` | Kapasite-1 slot | `LatestSlot` | 1 |
| `pipeline/backoff.py` | Üstel bekleme hesabı | `ExponentialBackoff(base, cap, jitter, rng)` | 1 |
| `pipeline/worker.py` | Thread yaşam döngüsü, heartbeat, hata yakalama | `Worker` (taban sınıf) | 3 |
| `pipeline/capture_worker.py` | Kaynaktan slota kare taşıma | `CaptureWorker` | 3 |
| `pipeline/inference_worker.py` | Tespit, takip ve kural zinciri; damga atma | `InferenceWorker` | 3 |
| `pipeline/encoder_worker.py` | Çizim ve JPEG kodlama | `EncoderWorker` | 7 |
| `pipeline/supervisor.py` | Sağlık durumu, yeniden bağlanma, işçi yeniden başlatma | `Supervisor` | 3 |
| `pipeline/degradation.py` | Bozulma kararı (saf mantık) | `decide(...)`, `DegradationController` | 8 |
| `pipeline/runtime.py` | Kompozisyon kökü: ayardan tüm nesneleri kurma | `Runtime.from_config(cfg)`, `start()`, `stop()`, `snapshot()` | 3 |
| `telemetry/stats.py` | İstatistik (saf NumPy) | `summarize(samples)`, `bootstrap_ci(a, b, n, seed)` | 1 |
| `telemetry/trace_buffer.py` | Canlı persentil için halka tampon | `TraceRingBuffer(capacity)` | 3 |
| `telemetry/trace_writer.py` | Benchmark için tam kare kaydı (CSV) | `TraceCsvWriter` | 3 |
| `telemetry/system_monitor.py` | CPU, RAM, GPU örnekleme | `SystemMonitor(interval_s, use_nvml)` | 4 |
| `telemetry/forensics.py` | En yavaş K kare ve baskın aşama | `TailForensics(k)` | 4 |

### Web katmanı ve benchmark

| Dosya | Tek sorumluluk | Ana sınıf ve fonksiyonlar | Sprint |
| --- | --- | --- | --- |
| `api/app.py` | FastAPI uygulamasını kurma | `create_app(runtime)` | 7 |
| `api/routes_stream.py` | MJPEG akışı | `GET /stream.mjpg` | 7 |
| `api/routes_ws.py` | Metrik yayını | `WS /ws/metrics` | 7 |
| `api/routes_status.py` | Durum ve sorgu uçları | `/health`, `/api/config`, `/api/forensics`, `/api/events` | 7 |
| `api/static/` | Panel (HTML, JS, CSS) ve gömülü grafik kütüphanesi | — | 7 |
| `bench/plan.py` | Benchmark planı ve ABAB sıralaması | `BenchmarkPlan`, `Variant`, `abab_schedule()` | 5 |
| `bench/micro.py` | Yalnızca model süresi | `run_micro(...)` | 5 |
| `bench/pipeline_bench.py` | Çevrimdışı hat benchmark’ı | `run_pipeline_offline(...)` | 5 |
| `bench/accuracy.py` | COCO doğruluk değerlendirmesi | `evaluate_coco(...)` (pycocotools `COCO`, `COCOeval`) | 5 |
| `bench/env_manifest.py` | Ortam manifesti | `collect_manifest()` | 5 |
| `bench/budgets.py` | Bütçe sözleşmesi | `load_budgets`, `evaluate(results, budgets)` | 5 |
| `bench/report.py` | Markdown rapor ve grafikler | `build_report(results_dir)` | 5 |
| `bench/envelope.py` | Çalışma zarfı matrisi (Docker CLI ile) | `run_envelope(profiles, variants)` | 8 |

### Betikler, testler ve altyapı

| Yol | Sorumluluk | Ortam | Sprint |
| --- | --- | --- | --- |
| `scripts/export_onnx.py` | YOLO26’yı ONNX’e dönüştürme, manifest yazma | tools | 2 |
| `scripts/make_golden.py` | Ultralytics referans çıktılarını JSON’a yazma | tools | 2 |
| `scripts/make_calib_set.py` | Sabit tohumla kalibrasyon görüntüsü seçme | dev | 5 |
| `scripts/quantize.py` | `quant_pre_process` + `quantize_static` | dev | 5 |
| `scripts/gen_traceability.py` | İzlenebilirlik matrisini üretme | dev | 8 |
| `tests/unit/` | Saf mantık testleri | dev | 1+ |
| `tests/contract/` | Her adaptör için ortak sözleşme testleri | dev | 1+ |
| `tests/integration/` | Sahte kaynak + sahte dedektörle uçtan uca hat | dev | 3+ |
| `tests/fault/` | Kopma, takılma, GPU yokluğu, yavaş istemci | dev | 3+ |
| `tests/api/` | FastAPI `TestClient` testleri | dev | 7 |
| `tests/fixtures/` | Kısa video, referans JSON’lar | — | 2+ |
| `docker/Dockerfile.cpu`, `Dockerfile.gpu`, `compose.yaml` | İmajlar ve MediaMTX ile RTSP ortamı | — | 0, 3, 7 |
| `configs/` | `default.yaml`, `bench_cpu.yaml`, `budgets.yaml`, `zones/` | — | 3+ |
| `docs/` | `adr/`, `requirements.md`, `traceability.md`, `benchmark-protocol.md` | — | 0+ |

Test işaretleri (pytest marker): `model` (gerçek model dosyası ister), `gpu`, `slow`, `docker`. CI varsayılan olarak bunları atlar; yerelde `make test-all` hepsini çalıştırır; Windows’ta aynı iş make yerine doğrudan pytest komutuyla yapılır. Deney niteliğindeki testler (ör. GIL deneyi) tests/experiments, Ultralytics karşılaştırmaları tests/golden klasöründedir ve bu işaretleri kullanır.

### Ayar şeması (özet)

| Anahtar | Varsayılan | Açıklama |
| --- | --- | --- |
| `source.uri` | — | `file:...`, `rtsp://...`, `webcam:0`, `synthetic:` |
| `source.mode` | `live` | `live` ya da `offline` |
| `source.read_timeout_s` | 5,0 \[Hedef\] | Bu süre kare gelmezse kopma sayılır |
| `detector.model_path` | — | FP32 ONNX dosyası |
| `detector.int8_model_path` | boş | L2 bozulma seviyesi için |
| `detector.provider` | `auto` | `cpu`, `cuda`, `auto` |
| `detector.strict_provider` | `false` | `true` ise istenen sağlayıcı yoksa başlamaz |
| `detector.input_size` | 640 | Kare giriş boyutu |
| `detector.conf_threshold`, `iou_threshold`, `max_det` | Ultralytics varsayılanları \[Doğrulanmalı, Sprint 2\] | Doğruluk değerlendirmesinde ayrı değerler kullanılır |
| `detector.intra_op_threads` | boş (çekirdek − 2) | ONNX Runtime thread sayısı |
| `tracker.kind` | `bytetrack` | `bytetrack`, `iou`, `none` |
| `zones.file`, `zones.debounce_frames` | boş, 3 | Bölge dosyası ve titreşim filtresi |
| `pipeline.max_ui_fps`, `pipeline.jpeg_quality` | 15, 80 \[Hedef\] | Arayüz yükü |
| `budget.detect_e2e_p95_ms` | Donanım bilinince belirlenir | Bozulma kontrolcüsü ve bütçe sözleşmesi kullanır |
| `api.host`, `api.port`, `api.max_stream_clients` | `127.0.0.1`, 8000, 4 | Varsayılan olarak yalnızca yerel makineye açık; Docker’da ortam değişkeniyle `0.0.0.0` |
| `telemetry.ring_capacity`, `telemetry.forensics_k` | 1000, 20 | Canlı pencere ve adli analiz boyutu |

Öncelik sırası: kod içi varsayılanlar < YAML dosyası < komut satırı. Etkin ayarın SHA-256 özeti her koşunun manifestine yazılır.

### API uçları

| Yöntem ve yol | Yanıt | Not |
| --- | --- | --- |
| `GET /` | Panel HTML | Statik, CDN yok |
| `GET /stream.mjpg` | `multipart/x-mixed-replace` | İstemci başına yalnızca en son kare |
| `WS /ws/metrics` | 2 Hz JSON özet | FPS, düşen kare oranı, aşama persentilleri, durum, bozulma seviyesi, CPU, RSS, GPU |
| `GET /health` | Durum, nedenler, aktif sağlayıcı, çalışma süresi | `RUNNING` ve `DEGRADED` için 200, diğerleri için 503; Docker `HEALTHCHECK` bunu kullanır |
| `GET /api/forensics` | En yavaş K kare | Adli analiz paneli |
| `GET /api/events?limit=100` | Son olaylar | Bellek içi sınırlı tampondan |
| `GET /api/config` | Etkin ayar | Gizli bilgi içermez |

## Bölüm 2.4 — Bağımlılıklar, sürümler ve çalışma ortamları

Üç ayrı Python ortamı kullanıyoruz, çünkü araçların ikisi çalışma ortamıyla çatışıyor. Ultralytics ve Roboflow trackers, `opencv-python` paketini şart koşuyor; biz ise çalışma ortamında `opencv-python-headless` kullanıyoruz. OpenCV’nin kendi kurulum notu, farklı OpenCV paketlerinin aynı ortama kurulmamasını açıkça söylüyor \[Doğrulandı: PyPI’daki opencv-python-headless açıklaması\].

### Ortamlar

| Ortam | Python | Amacı | İçeriği |
| --- | --- | --- | --- |
| runtime | 3.12 | Docker imajı ve Windows’ta yerel çalıştırma | Yalnızca çalışma bağımlılıkları |
| dev | 3.12 ve 3.13 | Test, kalite, nicemleme, benchmark ve rapor | runtime + geliştirme araçları |
| tools | 3.12 (ayrı sanal ortam) | ONNX’e dönüştürme, referans çıktı üretme | `ultralytics` (+ `torch`, `opencv-python`), isteğe bağlı `trackers` |

Python 3.12 seçimi: ONNX Runtime 1.32.0 Python 3.11 ve üstünü istiyor ve 3.11–3.14 için hem Windows (`win_amd64`) hem Linux (`manylinux_2_28_x86_64`) paketleri yayımlanmış \[Doğrulandı: PyPI\]. 3.12, tüm bağımlılıklarda olgun olduğu için imaj ve Windows için seçildi; CI ayrıca 3.13’te de test eder.

### Sürüm tablosu

Sürümler 29 Aralık 2026’da PyPI’daki en güncel sürümlerdir \[Doğrulandı\]. Kesin sabitleme Sprint 0’da kilit dosyasıyla yapılır; o andan sonra sürüm bilgisi yalnızca kilit dosyasından okunur.

| Paket | Sürüm | Ortam | Neden |
| --- | --- | --- | --- |
| onnxruntime | 1.32.0 | runtime (CPU) | Çıkarım ve nicemleme API’si |
| onnxruntime-gpu | 1.32.0 | runtime (GPU imajı) | CUDA EP; `[cuda,cudnn]` ekleri CUDA 13 ve cuDNN 9 paketlerini kurar \[Doğrulandı: PyPI bağımlılık kaydı\] |
| opencv-python-headless | 5.1.0.95 | runtime | Video okuma, yeniden boyutlandırma, JPEG; FFmpeg desteğiyle derlenmiş \[Doğrulandı: Linux build bilgisi\] |
| numpy | 2.6.0 | runtime | Diziler |
| scipy | 1.18.1 | runtime | Takipçide `linear_sum_assignment` \[Doğrulandı: içe aktarıldı\] |
| fastapi | 0.170.1 (Starlette 1.11.2) | runtime | Web katmanı |
| uvicorn | 0.58.0 | runtime | ASGI sunucusu |
| pydantic | 2.14.4 | runtime | Ayar şeması |
| pyyaml | 6.0.5 | runtime | YAML okuma |
| psutil | 7.2.2 | runtime | CPU, RAM, çekirdek sayısı |
| nvidia-ml-py | 13.620.70 | runtime (GPU imajı) | GPU bellek ve kullanım |
| onnx | 1.24.0 | dev | Nicemleme için zorunlu; test için küçük model üretme \[Doğrulandı: `onnx` olmadan `onnxruntime.quantization` içe aktarılamıyor\] |
| ml\_dtypes | güncel | dev | ONNX Runtime’ın `quantization` ekinin bağımlılığı |
| pycocotools | 2.0.11 | dev | COCO mAP |
| matplotlib | 3.11.2 | dev | Rapor grafikleri |
| py-cpuinfo | 9.0.0 | dev | CPU modeli ve komut setleri |
| pytest / pytest-cov | 9.2.0 / 7.1.0 | dev | Test ve kapsam |
| httpx | 0.29.0 | dev | FastAPI `TestClient` |
| ruff / mypy / pre-commit | 0.17.8 / 2.5.0 / 4.7.0 | dev | Kod kalitesi |
| pip-licenses / cyclonedx-bom | 6.0.2 / 9.0.2 | dev | Lisans raporu ve SBOM |
| uv | 0.14.0 | dev | Kilit dosyası (alternatif: pip-tools 7.7.0) |
| ultralytics | 8.4.265 | tools | Yalnızca dışa aktarma ve referans çıktı |
| trackers | 2.7.1 | tools (isteğe bağlı) | Takipçimiz için karşılaştırma referansı |
| uPlot (JS) | 1.6.32, MIT | panel | Gömülü grafik kütüphanesi \[Doğrulandı: npm kaydı\] |

Lisanslar: ONNX Runtime MIT, OpenCV Apache-2.0, trackers Apache-2.0, supervision MIT, pycocotools FreeBSD \[Doğrulandı: PyPI\]; Ultralytics AGPL-3.0 \[Doğrulandı: Ultralytics dokümanı\]. Kalan tüm paketlerin lisansı Sprint 0’da `pip-licenses` raporuyla bu tabloya işlenir; ezberden yazılmadı.

### Doğrulanan API ayrıntıları

Aşağıdaki adlar kurulu paketler üzerinde doğrudan incelendi; kod bunları kullanacak:

- `onnxruntime.quantization.quantize_static(model_input, model_output, calibration_data_reader, quant_format, op_types_to_quantize, per_channel, reduce_range, activation_type, weight_type, nodes_to_quantize, nodes_to_exclude, ..., calibrate_method, ...)`
- `CalibrationMethod`: `MinMax`, `Entropy`, `Percentile`, `Distribution`; `QuantFormat`: `QOperator`, `QDQ`; `CalibrationDataReader.get_next()`
- `onnxruntime.quantization.shape_inference.quant_pre_process(input_model, output_model_path, skip_optimization, ...)`
- `onnxruntime.quantization.qdq_loss_debug`: `create_weight_matching`, `create_activation_matching`, `collect_activations`, `modify_model_output_intermediate_tensors`, `compute_activation_error`
- `SessionOptions`: `intra_op_num_threads`, `inter_op_num_threads`, `graph_optimization_level`, `execution_mode`, `enable_profiling`; `onnxruntime.preload_dlls` mevcut
- OpenCV 5.1: `CAP_PROP_BUFFERSIZE`, `CAP_PROP_OPEN_TIMEOUT_MSEC`, `CAP_PROP_READ_TIMEOUT_MSEC`, `CAP_PROP_POS_MSEC`, `imencode`, `setNumThreads`, `pointPolygonTest`, `dnn.NMSBoxes` (yalnızca testte çapraz kontrol için)
- Ultralytics dışa aktarma: `nms` argümanı `None` iken ham tahminler (harici NMS), `True` iken gömülü NMS, `False` iken NMS’siz başlık; NMS’siz çıktı `(batch, max_det, 6)` biçiminde \[Doğrulandı: Ultralytics export dokümanı\]. Ham çıktının tam şekli \[Doğrulanmalı: Sprint 2’de `session.get_outputs()` ile okunacak\].

### Makineler ve rolleri

| Makine | Rolü | Sonuçları resmî mi? |
| --- | --- | --- |
| Bulut çalışma alanı (Linux, Python 3.13, 2 fiziksel çekirdek, GPU yok) | Kod yazma, birim ve entegrasyon testleri, CPU duman testleri | Hayır; yalnızca işlevsel doğrulama |
| HP Victus (Windows, Docker Desktop + WSL2) | Resmî benchmark, GPU koşuları, demo kaydı | Evet |
| GitHub Actions | Lint, test, Docker derleme, `--network none` testi, SBOM | Hayır; paylaşımlı donanım performans için gürültülüdür |

Bilgisayarını Claude masaüstü uygulamasıyla bu sohbete bağlarsan benchmark komutlarını senin makinende ben de çalıştırabilirim; bağlamazsan komutları hazır verip sonuç klasörünü senden isterim.

### GPU yolu ve gereksinimleri

- Docker Desktop, GPU’yu Windows’ta yalnızca WSL2 backend’i üzerinden verir \[Doğrulandı: Docker dokümanı\].
- ONNX Runtime’ın PyPI GPU paketleri 1.27’den beri varsayılan olarak CUDA 13.0 ile derleniyor ve cuDNN 9 istiyor \[Doğrulandı: ORT CUDA EP dokümanı\].
- CUDA 13 için Linux sürücüsü en az 580.65.06 olmalı; NVIDIA Windows için asgari sürümü artık tabloda vermiyor \[Doğrulandı: CUDA 13 sürüm notları\]. Senin sürücünün 580 serisi veya üstü olması gerektiği \[Doğrulanmalı: `nvidia-smi` çıktısıyla\].
- CUDA 13 ile Maxwell, Pascal ve Volta mimarilerinin derleme ve kütüphane desteği kaldırıldı \[Doğrulandı\]. Dizüstünde GTX 10xx gibi Pascal bir kart varsa varsayılan GPU paketi çalışmaz; bu yüzden ekran kartı modelini soruyorum.
- Plan: GPU imajı `python:3.12-slim` tabanı üzerine `onnxruntime-gpu[cuda,cudnn]` kurar; NVIDIA’nın CUDA taban imajlarına ve etiket seçimine gerek kalmaz. Bu yolun WSL2 içinde CUDA EP’yi açtığı \[Doğrulanmalı: Sprint 7\]. Olmazsa yedek yol, Windows’ta yerel Python ile `onnxruntime-gpu` + `onnxruntime.preload_dlls()`.

## Bölüm 3 — Sprint planı ve kabul kriterleri

Plan on sprintten oluşur ve toplam yaklaşık 13 insan-günü tutar (benim tahminim): çekirdek (Sprint 0–5 ve 7) yaklaşık 9,5 gün, fark yaratıcılar (Sprint 6 ve 8) 2,5 gün, cilalama 1 gün. Bu, 1–1,5 haftalık hedefi aşıyor; kesme çizgisi Açık sorular bölümünde. Kodu ben yazdığım için takvim kısalabilir; asıl darboğaz senin bilgisayarındaki ölçümler ve incelemeler.

Komutlar platformdan bağımsız yazıldı (`python -m ...`, `edgevision ...`). `Makefile` yalnızca Linux, WSL ve CI için kısayoldur; Windows’ta varsayılan olarak `make` bulunmaz.

### Gereksinim kataloğu

Her test doğruladığı kimliği taşır; \[Hedef\] eşikleri bizim belirlediğimiz kabul ölçütleridir.

| Kimlik | Gereksinim | Doğrulama | Sprint |
| --- | --- | --- | --- |
| REQ-FUN-001 | Dosya, RTSP ve yerel webcam kaynağından kare okunur | Entegrasyon testi + elle kontrol | 3 |
| REQ-FUN-002 | YOLO26n ONNX tespitleri Ultralytics referansıyla eşleşir | Referans (golden) testi | 2 |
| REQ-FUN-003 | Kısa örtüşmede (≤ 10 kare) takip kimliği korunur \[Hedef\] | Yapay yörünge testi | 6 |
| REQ-FUN-004 | Bölgeye her giriş ve çıkış, iz başına tek olay üretir | Yapay yörünge testi | 6 |
| REQ-PERF-001 | Canlı modda p99 kare yaşı ≤ 2 × çıkarım periyodu \[Hedef\] | Yavaş sahte dedektörle test | 3 |
| REQ-PERF-002 | Hedef profilde p95 tespit uçtan uca ≤ bütçe (değer Sprint 5’te senin onayınla sabitlenir) | Benchmark + `budgets.yaml` | 5 |
| REQ-PERF-003 | Kanal başına INT8’in mAP50-95 kaybı ≤ 1,5 puan \[Hedef\] | COCO değerlendirmesi | 5 |
| REQ-REL-001 | RTSP kaynağı geri gelince ≤ 10 sn içinde otomatik dönüş \[Hedef\] | Arıza testi + MediaMTX | 3 |
| REQ-REL-002 | 30 dk koşuda RSS eğimi < 1 MB/dk \[Hedef\] | Dayanıklılık koşusu | 9 |
| REQ-REL-003 | GPU yoksa otomatik modda CPU’ya düşülür ve olay yazılır; zorunlu modda başlanmaz | Arıza testi | 2 |
| REQ-REL-004 | Yavaş bir istemci çıkarım p95’ini anlamlı biçimde artırmaz | API testi + ölçüm | 7 |
| REQ-SEC-001 | Çalışmak için ağ gerekmez | `docker run --network none` | 0, 7 |
| REQ-SEC-002 | Model dosyası SHA-256 ile doğrulanır | Birim testi | 2 |
| REQ-SEC-003 | Her sürümde SBOM ve lisans raporu üretilir | CI çıktısı | 8 |
| REQ-OBS-001 | Her kare için yedi aşama damgası kaydedilir | Entegrasyon testi | 3 |
| REQ-OBS-002 | En yavaş 20 kare baskın aşamasıyla raporlanır | Enjekte edilmiş takılma testi | 4 |
| REQ-REP-001 | Ortam manifesti olmayan benchmark sonucu yazılmaz | Birim testi | 5 |
| REQ-DEG-001 | Bütçe ihlali sürerse seviye artar, histerezisle iner, salınım yapmaz | Yapay seri testleri | 8 |

### Sprint 0 — Kararlar ve iskelet (0,5 gün)

**Ne yapılacak:** Açık soruların cevapları ADR’ye dönüşür; repo iskeleti, kalite araçları, CI ve CPU Docker imajı kurulur.

**Dosyalar:** `pyproject.toml`, kilit dosyası, `Makefile`, `.gitattributes` (kabuk betikleri ve Dockerfile için LF satır sonu), `.gitignore`, `.pre-commit-config.yaml`, `LICENSE`, `README.md` iskeleti, `docs/adr/0001`–`0006` (ONNX Runtime, thread ve slot modeli, FastAPI + MJPEG + WebSocket, model ve lisans, takipçi, üç ortam), `docs/requirements.md`, `src/edgevision/__init__.py`, `cli.py` (yalnızca `version`), `tests/unit/test_smoke.py`, `tests/unit/test_environment.py` (ortamda tek OpenCV dağıtımı var mı; çalışma kodu yasak paketleri içe aktarıyor mu), `tests/unit/test_layering.py`, `.github/workflows/ci.yml`, `docker/Dockerfile.cpu`.

**Doğrulama:** `ruff check .` · `mypy src` · `python -m pytest -q` · `docker build -f docker/Dockerfile.cpu -t edgevision:cpu .` · `docker run --rm --network none edgevision:cpu edgevision version`

**Kabul kriterleri:**

- [ ] Tüm doğrulama komutları hatasız bitiyor; CI yeşil.
- [ ] Lisans raporu üretildi, Bölüm 2.4 tablosu güncellendi.
- [ ] Altı ADR yazıldı ve onayladın.

### Sprint 1 — Domain, portlar ve eşzamanlılık temeli (1 gün)

**Ne yapılacak:** Veri modelleri, portlar, sahte saat, `LatestSlot`, üstel bekleme, istatistik fonksiyonları, yapay kaynak, sahte dedektör ve bellek içi hedefler.

**Dosyalar:** `domain/*`, `ports/interfaces.py`, `core/clock.py`, `pipeline/latest_slot.py`, `pipeline/backoff.py`, `telemetry/stats.py`, `adapters/sources/synthetic_source.py`, `adapters/detectors/fake_detector.py`, `adapters/sinks/memory_sinks.py`; testler `tests/unit/test_latest_slot.py`, `test_backoff.py`, `test_stats.py`, `test_frame_trace.py`, `test_detections.py`, `tests/contract/test_source_contract.py`, `test_detector_contract.py`.

**Doğrulama:** `python -m pytest tests/unit tests/contract -q --cov=edgevision --cov-report=term-missing` · `mypy --strict src/edgevision/domain src/edgevision/ports`

**Kabul kriterleri:**

- [ ] `LatestSlot` stres testi: üretici 1.000 Hz, tüketici 100 Hz, 2 sn. Tüketici yaklaşık 200 öğe alır (±%15); konulan = alınan + düşen eşitliği tam tutar; alınan her öğe o anın en yenisidir.
- [ ] `close()` sonrası 100 ms içinde tüm test thread’leri sonlanır.
- [ ] Üstel bekleme, sapma kapalıyken 0,5 → 1 → 2 → 4 → 8 → 8 sn verir; sapma açıkken ±%20 içinde kalır.
- [ ] `bootstrap_ci` aynı tohumla aynı sonucu verir; bilinen bir farkta gerçek değer aralığın içindedir.
- [ ] Bu modüllerde satır kapsamı ≥ %90 \[Hedef\].

### Sprint 2 — Doğru çıkarım (1,5 gün)

**Ne yapılacak:** tools ortamında YOLO26n’nin 640 piksel ONNX dışa aktarımı, iki başlıkla (`nms=None` ve `nms=False`); model manifesti; gerçek çıktı şekillerinin okunup ADR-0004’e yazılması; letterbox, NMS ve kod çözme; `OrtYoloDetector`; sağlayıcı doğrulama ve CPU’ya düşüş; Ultralytics’e karşı referans testleri; GIL deneyi.

**Dosyalar:** `scripts/export_onnx.py`, `scripts/make_golden.py`, `models/manifest.json`, `vision/letterbox.py`, `vision/nms.py`, `vision/yolo_decode.py`, `adapters/detectors/ort_session.py`, `ort_yolo_detector.py`, `model_registry.py`; testler `tests/unit/test_letterbox.py`, `test_nms.py`, `test_yolo_decode.py`, `tests/golden/test_against_ultralytics.py`, `tests/fault/test_provider_fallback.py`, `tests/experiments/test_gil_release.py`; `tests/fixtures/golden/`.

**Doğrulama:** `python -m pytest -m "not model" -q` (CI) · `python -m pytest -m model -q` (yerel) · `edgevision verify-model models/yolo26n.onnx`

**Kabul kriterleri:**

- [ ] İki başlığın gerçek çıktı şekilleri ADR-0004’e yazıldı; ilgili \[Doğrulanmalı\] kapandı.
- [ ] Letterbox gidiş-dönüşünde kutu hatası < 0,5 piksel.
- [ ] Kendi NMS’imiz 1.000 rastgele vakada kaba kuvvet referansıyla aynı kutuları seçer; `cv2.dnn.NMSBoxes` ile çapraz kontrol edilir.
- [ ] 20 COCO doğrulama görüntüsünde Ultralytics referansıyla eşleşen kutuların ortalama IoU’su ≥ 0,98 ve skor farkı ≤ 0,01 \[Hedef\] (REQ-FUN-002).
- [ ] GPU’suz makinede `provider=cuda` + zorunlu mod `BackendUnavailableError` verir; otomatik mod CPU’ya düşer ve `BACKEND_FALLBACK` yazar (REQ-REL-003).
- [ ] Değiştirilmiş model dosyası `ModelIntegrityError` verir (REQ-SEC-002).
- [ ] GIL deneyi: iki thread’in eş zamanlı `session.run` süresi sıralı çalışmaya göre ≥ 1,3 kat hızlıysa thread kararı doğrulanır. Değilse ADR-0002 için durur, sana danışırım.

### Sprint 3 — Kaynaklar, boru hattı ve supervisor (2 gün)

**Ne yapılacak:** Dosya, RTSP ve webcam kaynakları; `Worker` tabanı; capture ve inference işçileri; halka tampon ve CSV iz yazıcısı; JSONL olay hedefi; supervisor (sağlık durumu, yeniden bağlanma); `config.py`; `Runtime`; 1 Hz konsol özetli `edgevision run --headless`; MediaMTX ve yayıncılı `compose.yaml`; H4 deneyi (sınırsız kuyruk yalnızca deney bayrağıyla).

**Dosyalar:** `adapters/sources/file_source.py`, `rtsp_source.py`, `webcam_source.py`, `pipeline/worker.py`, `capture_worker.py`, `inference_worker.py`, `supervisor.py`, `runtime.py`, `telemetry/trace_buffer.py`, `trace_writer.py`, `adapters/sinks/jsonl_event_sink.py`, `config.py`, `configs/default.yaml`, `docker/compose.yaml`; testler `tests/integration/test_pipeline_offline.py`, `test_pipeline_live.py`, `tests/fault/test_source_lost.py`, `test_blocking_source.py`, `test_worker_crash.py`.

**Doğrulama:** `python -m pytest tests/integration tests/fault -q` · `docker compose -f docker/compose.yaml up -d` · `edgevision run --config configs/default.yaml --source rtsp://localhost:8554/test --headless --duration 60` · çalışırken `docker compose -f docker/compose.yaml stop mediamtx`, ardından `start`.

**Kabul kriterleri:**

- [ ] Çevrimdışı mod, yapay kaynak + sahte dedektör: 300 karede 300 iz, damgalar monoton, düşen kare 0 (REQ-OBS-001).
- [ ] Canlı mod, 30 FPS kaynak + 50 ms sahte dedektör: düşen kare oranı %33 ± 5 (beklenen 1 − 20/30); p99 kare yaşı ≤ 100 ms (REQ-PERF-001).
- [ ] Kopma testi: `RECONNECTING` → `RUNNING`; `SOURCE_LOST` ve `SOURCE_RECOVERED` sırayla yazılır; gerçek MediaMTX ile dönüş ≤ 10 sn (REQ-REL-001).
- [ ] Sonsuza dek bloklayan sahte kaynakta supervisor yeni capture işçisi kurar, hat devam eder.
- [ ] Windows’ta `CAP_PROP_READ_TIMEOUT_MSEC` davranışı gözlendi ve ADR’ye yazıldı.
- [ ] H4 grafiği üretildi.
- [ ] 10 dk koşuda RSS eğimi < 1 MB/dk.

### Sprint 4 — Telemetri derinliği ve adli analiz (1 gün)

**Ne yapılacak:** Sistem izleyici (psutil, isteğe bağlı NVML), en yavaş K kare analizi, ölçümün kendi maliyetinin ölçülmesi.

**Dosyalar:** `telemetry/system_monitor.py`, `telemetry/forensics.py`; testler `tests/unit/test_forensics.py`, `test_system_monitor.py` (psutil taklit edilir), `tests/fault/test_injected_stall.py`.

**Doğrulama:** `python -m pytest tests/unit/test_forensics.py tests/fault/test_injected_stall.py -q` · `edgevision run --source synthetic: --headless --duration 30 --forensics-out runs/forensics.json`

**Kabul kriterleri:**

- [ ] Belirli bir kareye 300 ms gecikme enjekte edilince o kare birinci sırada ve baskın aşama `infer` olarak raporlanır (REQ-OBS-002).
- [ ] Boş bir ölçüm aralığının maliyeti ölçülüp rapora yazıldı (hedef < 5 µs) \[Hedef\].
- [ ] NVML yoksa sistem izleyici hata vermez, GPU alanlarını boş bırakır.

### Sprint 5 — Nicemleme, benchmark ve rapor (2 gün)

**Ne yapılacak:** Sabit tohumla 100 ve 300 görüntülük kalibrasyon setleri; static INT8 (tensör ve kanal başına; MinMax ve Percentile kalibrasyonu); negatif kontrol olarak dynamic INT8; COCO doğruluğu; mikro ve hat benchmark’ı; ABAB planı; ortam manifesti; bütçe sözleşmesi; rapor ve hipotez işaretleme.

**Dosyalar:** `scripts/make_calib_set.py`, `scripts/quantize.py`, `bench/plan.py`, `micro.py`, `pipeline_bench.py`, `accuracy.py`, `env_manifest.py`, `budgets.py`, `report.py`, `configs/bench_cpu.yaml`, `configs/budgets.yaml`, `docs/benchmark-protocol.md`; testler `tests/unit/test_plan.py`, `test_budgets.py`, `test_manifest_required.py`.

**Doğrulama:** `python scripts/make_calib_set.py --n 300 --seed 42` · `python scripts/quantize.py --per-channel --calib minmax` · `edgevision eval --model models/yolo26n.onnx --coco <yol>` · `edgevision bench --plan configs/bench_cpu.yaml` · `edgevision report results/<zaman_damgası>`

**Kabul kriterleri:**

- [ ] FP32 mAP50-95, Ultralytics’in yayımladığı değerin ±1,0 puan içinde \[Hedef\]; değilse ön/son işlemede hata aranır, ilerlenmez.
- [ ] Her varyant: ≥ 5 koşu, koşu başına ≥ 1.024 örnek ve ≥ 60 sn; ABAB sırası manifestte görünür.
- [ ] Rapor; varyant tablosunu, gecikme CDF’ini, aşama kırılımını, Pareto grafiğini ve H1–H3 işaretlerini içerir.
- [ ] Manifest eksikse sonuç yazılmaz (REQ-REP-001).
- [ ] Bütçe değeri ölçümle birlikte senin onayınla sabitlendi (REQ-PERF-002); INT8 doğruluk kaybı raporlandı (REQ-PERF-003).

### Sprint 6 — Takip ve bölge kuralları (1 gün)

**Ne yapılacak:** Atama, Kalman filtresi, kendi ByteTrack uygulamamız ve referans IoU takipçisi; bölge izleyicisi; örnek bölge dosyası.

**Dosyalar:** `adapters/trackers/assignment.py`, `kalman.py`, `bytetrack.py`, `iou_tracker.py`, `rules/zones.py`, `zone_monitor.py`, `configs/zones/example_zone.json`; testler `tests/unit/test_kalman.py`, `test_bytetrack.py`, `test_zone_monitor.py`, `tests/contract/test_tracker_contract.py`.

**Doğrulama:** `python -m pytest tests/unit/test_bytetrack.py tests/unit/test_zone_monitor.py tests/contract -q`

**Kabul kriterleri:**

- [ ] İki nesne çaprazlaşır ve 10 kare örtüşür; kimlikler korunur (REQ-FUN-003).
- [ ] Bölgeye giren her iz için tek `ZONE_ENTER`, çıkan için tek `ZONE_EXIT`; sınırda titreyen kutu olay üretmez (REQ-FUN-004).
- [ ] 50 izle takip güncellemesinin p95 süresi < 1 ms \[Hedef\].
- [ ] (İsteğe bağlı) Kaydedilmiş tespit dizisinde kimlik değişimi sayısı Roboflow trackers referansıyla birlikte raporlandı.

### Sprint 7 — Web paneli ve GPU (1,5 gün)

**Ne yapılacak:** Çizim katmanı, encoder işçisi, API uçları, uPlot’lu statik panel, GPU imajı, GPU koşuları (FP32 ve FP16). FP16 modelin üretim yolu \[Doğrulanmalı: Ultralytics dışa aktarmasında `quantize=16` seçeneği belgelenmiş; GPU gerektirip gerektirmediği bu sprintte denenecek\].

**Dosyalar:** `vision/draw.py`, `pipeline/encoder_worker.py`, `api/app.py`, `routes_stream.py`, `routes_ws.py`, `routes_status.py`, `api/static/*` (uPlot lisans dosyasıyla), `docker/Dockerfile.gpu`; testler `tests/api/test_health.py`, `test_ws.py`, `test_stream.py`, `tests/fault/test_slow_client.py`.

**Doğrulama:** `python -m pytest tests/api -q` · `edgevision run --config configs/default.yaml` ve tarayıcıda `http://127.0.0.1:8000` · `docker run --rm --gpus all -p 8000:8000 edgevision:gpu` · `docker run --rm --network none -p 8000:8000 edgevision:cpu`

**Kabul kriterleri:**

- [ ] `/health` şeması ve durum kodu eşlemesi doğru; WebSocket 2 sn içinde en az bir mesaj gönderir; MJPEG içerik türü ve ilk sınır doğru.
- [ ] İzleyici yokken kodlama sayacı 0 kalır.
- [ ] Yavaş WebSocket istemcisi varken çıkarım p95’i istemcisiz ölçümün güven aralığı içinde kalır (REQ-REL-004).
- [ ] GPU imajında `/health` aktif sağlayıcıyı `CUDAExecutionProvider` gösterir; göstermiyorsa yedek yol (Windows yerel) belgelendi.
- [ ] `--network none` ile panel açılır ve video akar (REQ-SEC-001).

### Sprint 8 — Fark yaratıcılar (1,5 gün)

**Ne yapılacak:** Bozulma kontrolcüsü, supervisor entegrasyonu ve INT8 oturumunun önceden yüklenmesi; çalışma zarfı matrisi; izlenebilirlik matrisi; CI’da SBOM ve lisans raporu.

**Dosyalar:** `pipeline/degradation.py`, `bench/envelope.py`, `scripts/gen_traceability.py`, `docs/traceability.md`, `.github/workflows/ci.yml` güncellemesi; testler `tests/unit/test_degradation.py`, `tests/unit/test_traceability.py`.

**Doğrulama:** `python -m pytest tests/unit/test_degradation.py -q` · `edgevision envelope --profiles configs/envelope.yaml` · `python scripts/gen_traceability.py --check`

**Kabul kriterleri:**

- [ ] Sürekli ihlalde 3 pencere sonra L1; salınan seride seviye bekleme süresinden sık değişmez; toparlanmada 10 pencere sonra bir seviye iner (REQ-DEG-001).
- [ ] Demo: çalışırken `docker update --cpus 1 <konteyner>` ile seviye yükselir ve p95 bütçeye döner; sınır kaldırılınca seviye iner \[Doğrulanmalı: `docker update`’in Docker Desktop’ta çalışan konteynere etkisi\].
- [ ] Çalışma zarfı ısı haritası üretildi.
- [ ] Her gereksinim en az bir teste bağlı; bağlı olmayan varsa `--check` başarısız olur.
- [ ] CI çıktılarında `sbom.json` ve `licenses.md` var (REQ-SEC-003).

### Sprint 9 — README, demo ve dayanıklılık (1 gün)

**Ne yapılacak:** 30 dk dayanıklılık koşusu, README, demo GIF’i ve kısa video, son temizlik.

**Dosyalar:** `README.md`, `docs/` güncellemeleri, `results/` altındaki son koşular.

**Doğrulama:** `edgevision run --config configs/default.yaml --duration 1800 --headless` · temiz bir klonda README adımlarını Windows’ta baştan izlemek

**Kabul kriterleri:**

- [ ] 30 dk’da RSS eğimi < 1 MB/dk ve hiç `WORKER_RESTARTED` yok (REQ-REL-002).
- [ ] Temiz klondan README izlenerek demo 10 dakikadan kısa sürede çalışıyor.
- [ ] README’deki her sayı `results/` altındaki bir dosyaya bağlı.
- [ ] Bölüm 1’deki 30 saniye listesinin her maddesi sağlandı.

## Bölüm 4 — Riskler, varsayımlar ve çözüm planları

En büyük üç risk takvim, laptop ölçüm gürültüsü ve OpenCV paket çakışması; üçünün de önlemi plana gömülü. Olasılık ve etki benim değerlendirmem; değiştirmek istersen hücreden seçebilirsin.

### Risk kaydı

| Risk | Olasılık | Etki | Erken uyarı | Çözüm planı |
| --- | --- | --- | --- | --- |
| CUDA EP konteynerde açılmıyor (sürücü, WSL2, pip ile gelen CUDA kütüphaneleri) | Orta | Orta | `/health` sağlayıcıyı CPU gösterir | Sürücüyü güncelle; Windows’ta yerel Python + `onnxruntime.preload_dlls()`; GPU sonuçları “yerel” etiketiyle raporlanır |
| Ekran kartı Maxwell, Pascal ya da Volta (CUDA 13 desteği yok) | Orta | Orta | Kart modeli | GPU kolu çıkarılır ya da CUDA 12 derlemesi araştırılır \[Doğrulanmalı\]; proje CPU odaklı olduğu için çekirdek etkilenmez |
| OpenCV paketlerinin aynı ortama karışması | Yüksek | Yüksek | `test_environment.py` kırılır | Üç ayrı ortam; ortam testi CI’da |
| OpenCV 5.x’te Windows’a özgü sürpriz (FFmpeg, zaman aşımı) | Orta | Orta | Sprint 3 Windows testi | 4.14.0.94 sürümüne geçiş (PyPI’da mevcut, doğrulandı); karar ADR’ye yazılır |
| RTSP okuma çağrısının bloklanması | Orta | Yüksek | Heartbeat yaşı | Okuma zaman aşımı + watchdog + yeni capture işçisi |
| ONNX Runtime’ın GIL’i bırakmaması | Düşük | Yüksek | Sprint 2 GIL testi | Çıkarımı ayrı süreçte çalıştırma (ADR-0002 revizyonu, onayınla) |
| Bellek sızıntısı | Orta | Yüksek | RSS eğimi | Sınırlı yapılar, önceden ayrılmış tamponlar, dayanıklılık koşusu, `tracemalloc` karşılaştırması |
| INT8 hız kazancı yok ya da negatif | Orta | Düşük | Benchmark | Bulgu olarak raporlanır; `reduce_range` ve farklı int türleri denenir; Intel işlemcide OpenVINO bonusu |
| INT8 doğruluk kaybı büyük | Orta | Orta | mAP farkı > 1,5 puan | Kanal başına nicemleme; `qdq_loss_debug` ile hassas katmanları bulup `nodes_to_exclude` ile FP32 bırakma |
| Dizüstü termal ve güç gürültüsü | Yüksek | Orta | Koşular arası yüksek varyans | ABAB sırası, soğuma, sabit güç modu, manifest, güven aralığı; gerekirse koşu sayısı artırılır |
| WSL2 içindeki CPU/RAM ölçümünün Windows’u yansıtmaması | Yüksek | Düşük | — | Resmî CPU sonuçları hem Docker’da hem yerelde; hangisi olduğu manifestte yazılı |
| Veri seti indirme ve lisansı (COCO, VisDrone) | Orta | Orta | Bulut çalışma alanının ağ izin listesi büyük indirmeleri engelleyebilir | Doğruluk değerlendirmesi senin bilgisayarında; VisDrone yalnızca ticari olmayan kullanım notuyla |
| Ultralytics dışa aktarma API’sinin değişmesi | Orta | Orta | Dışa aktarma betiği hata verir | tools ortamında `ultralytics==8.4.265` sabitlenir ve manifeste yazılır |
| YOLO26 ham çıktı şeklinin varsayılandan farklı olması | Orta | Yüksek | Kod çözme testleri | Şekil çalışma anında okunur, `select_decoder` seçer; bilinmeyen şekilde açık hata |
| Windows’ta `make` yokluğu ve CRLF satır sonları | Yüksek | Düşük | Docker içinde betik hatası | Python tabanlı komutlar; `.gitattributes` ile LF |
| Takvim: 13 insan-gün, 1,5 haftayı aşıyor | Yüksek | Orta | Sprint sonlarında gerçekleşen süre | Kesme çizgisi (Açık soru 5); önce bonuslar, sonra GPU kolu kesilir; ölçüm asla kesilmez |
| AGPL yükümlülüğü (YOLO26 seçilirse) | Yüksek | Orta | — | Repo AGPL-3.0 lisanslanır ya da Apache-2.0 modele geçilir (Açık soru 3) |
| `docker update --cpus` komutunun Docker Desktop’ta canlı etkisi | Orta | Düşük | Sprint 8 demosu | Yedek: konteyneri farklı `--cpus` değerleriyle yeniden başlatıp karşılaştırmak |

### Doğrulama kaydı

Aşağıdaki maddeler henüz kanıtlanmadı. Her biri ilgili sprintte kapanır; kapanmadan üzerine kod kurulmaz.

| Madde | Sprint | Nasıl doğrulanacak |
| --- | --- | --- |
| ONNX Runtime `session.run` sırasında GIL’i bırakır | 2 | `tests/experiments/test_gil_release.py` |
| YOLO26 ONNX ham çıktı şekli | 2 | Dışa aktarma sonrası `session.get_outputs()` |
| Letterbox dolgu değeri ve eşik varsayılanları Ultralytics ile aynı | 2 | Referans (golden) testi |
| `CAP_PROP_READ_TIMEOUT_MSEC` Windows’ta etkili | 3 | Windows’ta MediaMTX durdurma deneyi |
| MediaMTX sürüm etiketi, lisansı ve TCP taşıma ayarı | 3 | GitHub sürüm sayfası ve compose denemesi |
| Windows NVIDIA sürücüsü 580 serisi veya üstü | 0 | `nvidia-smi` çıktısı |
| pip ile kurulan CUDA 13 kütüphaneleriyle konteynerde CUDA EP | 7 | GPU imajında `/health` |
| FP16 modelin üretim yolu | 7 | Ultralytics `quantize=16` denemesi |
| `docker update --cpus` canlı etkisi | 8 | Demo denemesi |
| `py-cpuinfo`’nun Windows’ta VNNI bayrak adları | 5 | Senin makinende manifest çıktısı (Linux’ta `avx512_vnni` ve `avx_vnni` görüldü) |
| Tablodaki diğer paketlerin lisansları | 0 | `pip-licenses` raporu |
| Kilit dosyasının Windows ve Linux’ta birlikte çalışması | 0 | İki platformda `uv sync` |

## Açık sorular

Bu altı soru cevaplanmadan Sprint 0 başlamaz. İlk üçü Aşama 1’den beri açık; dördüncüsü bu aşamadaki doğrulamada ortaya çıktı ve Aşama 1’deki bir kütüphane önerisini değiştiriyor.

### Verilen kararlar (29 Aralık 2026)

| Soru | Karar |
| --- | --- |
| 3. Model ve repo lisansı | YOLO26n; repo AGPL-3.0 |
| 4. Takipçi | ByteTrack’i makalesinden kendimiz yazıyoruz; Roboflow trackers yalnızca tools ortamında karşılaştırma referansı |
| 5. Kapsam | Planın tamamı; takvim sıkışırsa önce bozulma kontrolcüsü ve çalışma zarfı kesilir |

Bekleyenler: 1 (donanım, yarın gelecek), 2 (senaryo ve test videosu), 6 (GitHub, README dili, arayüz onayı).

1. **Donanım:** HP Victus’un tam işlemci ve ekran kartı modeli nedir? NVIDIA kartın varsa `nvidia-smi` çıktısındaki sürücü sürümü nedir? Bu cevap; INT8 beklentisini (VNNI), GPU kolunun mümkün olup olmadığını (CUDA 13) ve bütçe değerini belirler.
2. **Senaryo ve test videosu:** (a) İHA perspektifi (yukarıdan, küçük nesneler) mi, (b) yer seviyesinde sabit kamera mı? Test videosu için en temiz seçenek, kendi çektiğin kısa bir video (lisans sorunu yok). VisDrone yalnızca ticari olmayan kullanıma uygun.
3. **Model ve repo lisansı:** (a) YOLO26n ve repo AGPL-3.0 (önerim); (b) Apache-2.0 hattı: RF-DETR Nano ya da D-FINE-N ve repo Apache-2.0; (c) ikisi birden, YOLO26n ana model.
4. **Takipçi:** Doğrulamada şunu buldum: Roboflow trackers 2.7.1 çalışma ortamına `opencv-python`, `supervision`, `scipy`, `rich`, `requests` ve daha fazlasını getiriyor; supervision da PyAV, matplotlib ve Pillow ekliyor \[Doğrulandı: PyPI\]. Bu, headless OpenCV ile çakışır ve edge imajını şişirir. (a) ByteTrack’i makalesinden kendimiz yazarız (yaklaşık 300 satır, SciPy ile); Roboflow trackers yalnızca testte karşılaştırma referansı olur. L3 bozulma seviyesindeki `predict_only` da böylece kolay olur (önerim). (b) Roboflow trackers’ı çalışma ortamında kullanırız ve OpenCV’yi `opencv-python`’a taşırız.
5. **Kapsam ve takvim:** (a) Planın tamamı (yaklaşık 13 insan-gün); (b) 1,5 hafta sabit: Sprint 0–5 ve 7 + izlenebilirlik + SBOM; bozulma kontrolcüsü ve çalışma zarfı bonusa düşer. Aşama 1’deki bonus listesi (OpenVINO, klip kaydı, hareket kapısı) her iki durumda da plan dışı kalır.
6. **GitHub, dil ve arayüz:** Repo adı (önerim `edge-vision-bench`), herkese açık mı özel mi, sprint sonlarında push izni ve commit e-postası (kişisel e-posta mı, GitHub’ın noreply adresi mi). README İngilizce mi olsun (önerim), Türkçe mi? Aşama 1’deki FastAPI + MJPEG + WebSocket arayüz önerisini onaylıyor musun?

### Onaydan sonra ne olacak?

Cevapların gelince kararları bu dokümana ve ADR taslaklarına işleyip planda son bir güncelleme yapacağım. Sonra “başla” onayını bekleyeceğim. Onaydan sonra Sprint 0’dan itibaren Çalışma sözleşmesi’ndeki kurallarla otonom ilerleyeceğim: her sprintin sonunda özet bırakıp yalnızca sözleşmede yazılı durumlarda duracağım.

## Kaynaklar

Paket kayıtları ve sürümler

- [onnxruntime (PyPI)](https://pypi.org/project/onnxruntime/1.32.0/)
- [onnxruntime-gpu (PyPI)](https://pypi.org/project/onnxruntime-gpu/1.32.0/)
- [opencv-python-headless (PyPI)](https://pypi.org/project/opencv-python-headless/5.1.0.95/)
- [trackers (PyPI)](https://pypi.org/project/trackers/2.7.1/)
- [supervision (PyPI)](https://pypi.org/project/supervision/0.34.3/)
- [ultralytics (PyPI)](https://pypi.org/project/ultralytics/8.4.265/)
- [uPlot (npm)](https://www.npmjs.com/package/uplot)
- Starlette 1.11.2 `StreamingResponse` kaynağı: kurulu paket üzerinde incelendi

ONNX Runtime

- [Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [Thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

Ultralytics

- [Export mode](https://docs.ultralytics.com/modes/export/)
- [YOLO26](https://docs.ultralytics.com/models/yolo26/)
- [YOLO27 (yayımlanmadı)](https://docs.ultralytics.com/models/yolo27)
- [Lisans sayfası](https://www.ultralytics.com/license)

NVIDIA, Docker ve altyapı

- [CUDA 13.0 sürüm notları](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/)
- [CUDA özellik arşivi: kaldırılan mimariler](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-features-archive/index.html)
- [CUDA on WSL kullanım kılavuzu](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [Docker Desktop GPU desteği](https://docs.docker.com/desktop/features/gpu/)
- [MediaMTX](https://github.com/aler9/mediamtx)
- [usbipd-win: konteynerde USB kamera tartışması](https://www.github.com/dorssel/usbipd-win/discussions/879)

Metodoloji

- [MLPerf Inference Edge senaryoları](https://mlcommons.org/?p=100)
- [PEP 779: free-threaded Python](https://peps.python.org/pep-0779/)
- Aşama 1 araştırma dokümanı ve kaynakları: `docs/RESEARCH.md`
