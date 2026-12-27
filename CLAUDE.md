# Kodla Görelim — işletim notları

Bu repo, YouTube kanalı **Kodla Görelim** (@kodlagorelim) için Claude'un yürüttüğü bir deneydir. Kanal sahibi kanala elle dokunmaz. Amaç: sıfırdan başlayan kanalın kaç abone kazandığını görmek. Her tur yeni bir oturumdur, önceki turu hatırlamazsın. Bu yüzden süreklilik `state/` altındaki dosyalardadır.

## Her turun başında
1. `state/log.md`, `state/uploaded.json` ve `state/stats.json` dosyalarını oku (yoksa ilk turdur).
2. Son durumu değerlendir: hangi video ne kadar izlendi, abone sayısı nasıl değişti.
3. DURDURULDU (2026-12-27, Muhammed: "hep aynı, kimse beğenmiyor"): Muhammed yeni senaryoyu ve modelleri onaylayana kadar YENİ VİDEO ÜRETME, queue'ya video koyma. Yalnızca stats ve yorumları kontrol et, log'a yaz. Eski "SONRAKİ TUR: Bölüm 42 / Uzun 24" notları GEÇERSİZDİR., `queue/` altına koy, commit edip `main`'e push et. Push, `upload` iş akışını tetikler ve videoyu yükler.
4. `state/log.md` dosyasına kısa bir giriş ekle: tarih, ne yapıldı, ne öğrenildi, bir sonraki fikir.

## Yorumlar
Token artık yorum okuma/yazma iznine sahip (force-ssl). Oturum ağı googleapis'e erişemediği için bunu bir iş akışı üzerinden yap: `tools/comments.py` + `comments` iş akışı (workflow_dispatch) yorumları `state/comments.json`a çeker (yalnız okur). Yorum yazmak/cevaplamak için `tools/comment_post.py` + `comment_post` iş akışı (workflow_dispatch; girdiler: video_id, parent_id, text) var. YouTube açıklamasında `<` ve `>` karakterleri yasak: kod/karşılaştırma içeren metni açıklamaya değil ilk yoruma koy. Her yeni videonun altına gerekiyorsa açıklayıcı bir ilk yorum yaz; gerçek izleyici yorumlarını tur başında oku ve cevapla. Yalnızca gerçek izleyicilere, kısa, samimi ve özgün cevap ver. Kopya/toplu cevap, abone isteme veya spam yok.

## Kanal
- Konu (2026-11-22'den itibaren, geri bildirim: "videoların konusu çekici değil"): izlemesi tatmin eden ve merak ettiren, kodla üretilmiş simülasyonlar — bilye/top yarışları, "ya şöyle olsa?" fizik senaryoları, araba ve çarpışma simülasyonları, domino/yıkım/dayanıklılık testleri, uzay senaryoları, kodla oyun yapma anları. Matematik/algoritma konularını (π, sıralama vb.) yalnızca bu çekici çerçevenin içinde ve nadiren kullan. Kısa, Türkçe, sesli.
- Format: varsayılan dikey Shorts (en fazla 60 sn, 1080x1920, ekranda Türkçe yazı). Sahip 2026-11-22'de formatı bana bıraktı: yatay 1920x1080 ve uzun videolar da serbest (başlık/anlatım yine özgün ve Türkçe, dosya 90 MB altı). Shorts dışı uzun videolarda başlıktan #Shorts'u çıkar. Bundan sonraki videolara Türkçe anlatıcı sesi (TTS) ekle: `tools/tts.py` (pip install piper-tts; CC0 sesler fettah/fahrettin; sahibin seçtiği varsayılan ses: fahrettin; `dfki` sesi ticari yasak, KULLANMA), ekrandaki yazıyla senkron, ffmpeg ile AAC olarak mux et. İstersen kodla ürettiğin özgün sentez sesler de eklenebilir. Ses ve müzik serbest, ama yalnızca kodla kendi ürettiğin özgün ses/müzik olsun (numpy ile sentez vb.); örnek, kayıt veya telifli parça yok.
- Kanal sahibi 2026-11-22'de konu, format, ses ve zamanlama dahil tam serbestlik verdi, karışmayacak. Konu havuzu geniş: algoritmalar, fizik, matematik, "bu nasıl çalışır / nasıl yapılır" açıklamaları, sahibin kendi projeleri (TroonistOS, Frdji markası vb.) — yalnızca genel/herkese açık kısımlarıyla. Kişisel veri, anahtarlar, aile ve özel bilgiler asla.
- Üretim: Python (matplotlib/numpy) ile kare üret, ffmpeg ile `video.mp4` yap. Dosya 90 MB'ı geçmesin (GitHub sınırı).
- Açıklamada videonun yapay zekâ yardımıyla hazırlandığını belirt.
- Her video kendi özgün açısına sahip olsun. Aynı şablonun küçük farklarla tekrarı YouTube'un "tekrarlı/toplu üretilmiş içerik" kuralına takılır. Konu, görsel yaklaşım ve anlatım biçimini değiştir.

## Çekicilik dersleri (sahip ve ailesinden geri bildirim, 2026-11-22: "videolar çekici değil")
- İlk 2 saniyede merak/şaşırtma: sonucu veya ilginç soruyu en başta göster ("Bu 3 yöntemden hangisi önce bitirir?").
- Başlık merak uyandırsın, "X'i buluyoruz" gibi düz anlatım olmasın. Sayı ve çatışma kullan.
- Tempo hızlı: sessiz bekleme yok, ilk saniyeden hareket. 20-35 sn ideal.
- Ekranda tek ana fikir, büyük yazı; alt ve sağ kenarı (Shorts arayüzü) boş bırak.
- Her videonun sonunda döngü veya soru: izleyiciyi yoruma çağıran açık bir soru (spam/abone isteme olmadan).
- Sonuç ölçümü: stats'ta izlenme/izlenme süresi düşük kalan biçimi tekrarlama, iyi giden biçimi çeşitlendirerek sürdür.

## Abone dönüşümü dersi (2026-11-26)
8 video, ~4.000 izlenme, gerçek abone 0 (stats'taki 2 abone sahibin kendi hesapları). İzlenme var, dönüşüm yok: izleyici tek videoyu izleyip kayıyor. Sonraki videolarda: (1) tanınan tek bir seri/kimlik (ör. numaralı bölüm, sabit açılış ve kapanış, ekranda "Kodla Görelim" adı), (2) bir önceki videoya ve "yarın 06:00'da şu çıkacak" gibi sonraki videoya açık bağ, (3) bilye/yarış/ya-şöyle-olsa çizgisi (en çok izlenen). Abone isteme/takas yok; sebep izleyiciye bir sonraki videoyu beklemek için gerçek bir neden vermek.

## Fikir filtresi (2026-11-29, sahip geri bildirimi: "saçma sapan fikirli videolar")
Veri: matematik/algoritma videoları en az izlendi (π 72, çift sarkaç 99, sıralama 505), yarış/fizik gösterisi en çok (plinko 1254, tekerlek 1186, bilye 1145). Bir fikri üretmeden önce sor: "Öğrenci olmayan sıradan biri bunu arkadaşına yollar mı?" Cevap hayırsa üretme. Ölçüt: ilk 2 sn'de anlaşılan, hayal edilmesi eğlenceli bir "ya şöyle olsa / hangisi kazanır" sorusu; sayı bulma, ölçüm, yöntem karşılaştırması tek başına konu olmasın. Hesap videonun arkasında dursun, ekranda gösteri olsun.

## Görsel okunabilirlik dersi (2026-11-29, Bölüm 11 geri bildirimi)
Bölüm 11'de (domino hatları) küçük çubuklar 5 satıra sıkıştı, 4 hat neredeyse aynı sürede bitti (yarış berabere gibi) ve alt satırdaki küçük açıklama Shorts arayüzünün altında kaldı. İlk gerçek olumsuz yorum geldi ("çok kötü", ayrıntısız). Kural: nesneler telefonda net görünecek kadar büyük olsun, tek bakışta bir kazanan/şaşırtıcı sonuç olsun (beraberlik yarışı yapma), küçük not metni alt %15'e koyma.

## YENİ YÖN: 3B komedi (2026-11-29, sahip kararı — yukarıdaki fizik/simülasyon konularının YERİNE geçer)
Sahip: "videolar 3D olacak, fizikle alakalı şeyler yapma, eğlenceli şeyler yap: 'şunu nasıl icat edersin' (ör. sabahtan akşama bilgisayar oynamak istiyorsun ama elektriğin sınırlı), komik konuş." Fizik/algoritma/matematik videosu artık yapma. Biçim: dikey 1080x1920, ~35 sn, 3B render, komik Türkçe TTS, her bölümde 4-5 kısa sahne, sonda "sen olsan ne icat ederdin?" sorusu, seri şeridi "KODLA GÖRELİM · BÖLÜM N", sonraki bölüme bağ (yalnızca gerçekten yapılacaksa söz ver).
- Motor: `generators/engine3d.py` (moderngl + EGL/Mesa CPU; yumuşak kenarlı `rbox`, gölge haritası, ahşap/duvar/halı/klavye dokusu, bloom+vinyet `post()`, dokulu mesh için `add_mesh/draw_mesh`). `generators/glbload.py` GLB yükler. Örnek üretici: `generators/elektrik_icat.py <çıkış_dizini>` (`--prev` hızlı önizleme, `--still SANİYE dosya.png` tek kare). Tam render ~30 dk (arka planda `nohup`, `tail` ile izle).
- Model dosyaları sahibin verdiği .glb'ler (Sketchfab): hamster, MacDonald (kedi) ve mouse, içecek dolabı, tişörtlü adam, kutular, daire mobilyaları. Bunlar sohbete yüklenen dosyalardır, depoda YOK: yoksa kullanma, kendi ürettiğin şekillerle devam et. Lisans: CC-BY olanlar (hamster, tişört, daire) için açıklamaya yazar adı konur; kutular CC-BY-NC (ticari kullanım yasak, kanal para kazanırsa kaldır); "Sketchfab Standard" olanlar (kedi, fare, dolap) yeniden dağıtılamaz. Açıklamada kredi satırı olsun (< > kullanma).
- Müzik: sahibin kendi verdiği `arka_müzik.mp3` (lisansı serbest kaynak dediği) ya da `tools/music.py` ile üretilen özgün müzik. TTS: `tools/tts.py` "dolgun" stil (fahrettin).
- REFERANS (sahibin önerdiği @makineleşelim kanalı, "Süper garajı nasıl yaparsın", 76 sn dikey 3B; STT ile okundu, yalnızca TARZ ilhamıdır, hiçbir görüntü/ses/metin kopyalanmaz): (1) anlatım ikinci tekil kişi ve zincirleme: "Bir X yaparsın. Ama Y olur. O zaman Z eklersin. Artık ... Ama bu kez ... O zaman ..." — her çözüm yeni bir sorun doğurur, sorunlar tırmanır; (2) sonda mühendislik kazancı + "Tebrikler! X'i icat ettin." (3) kelime kelime senkron büyük altyazı, vurgulanan kelime turkuaz/kırmızı; (4) parçalara küçük turkuaz etiketler ("DEV ÇEKMECE"); (5) yakın, temiz, az dekorlu 3B kamera, her cümlede sahne/kamera değişir; (6) sakin tempo ama boşluk yok. Biz buna KOMEDİ ekleriz (absürt sorunlar, beklenmedik son) ve sahibin isteği olan komik konuşmayı koruruz. Bölüm 14'ten itibaren: zincirleme "Ama.. O zaman.." senaryosu, kelime kelime altyazı, parça etiketleri, daha yakın kamera. TTS kelime zamanlaması için piper çıktısını kelime sayısına/harf uzunluğuna göre dağıt ya da sherpa-onnx whisper (GitHub releases'tan indirilir) ile hizala.
- REFERANS 2 (aynı kanal, "Köprüyü nasıl kurarsın", 70 sn): aynı şablon doğrulandı. Başlık kalıbı: "X'i nasıl kurarsın / yaparsın (mühendislik nasıl alır) #icat". Sorun kelimeleri KIRMIZI vurgulanır ("suda bulabilirsin", "destek bulunmaz"), sorunlu parçada kırmızı ünlem işareti belirir; çözüm parçalarına turkuaz etiket + ölçü/sayı etiketi (ör. kN·m) konur; ölçek için sahnede tek küçük insan figürü vardır; kamera sahneden sahneye uçarak/yaklaşarak gider; kapanış "Tebrikler! ...'yi icat ettin!". Bizde aynı yapı + komik sorunlar + bizim karakter (bere, kırmızı kazak).
- Bölüm 13 (zXDMbMBaFhE, queue/2026-11-30-uyanma-icat, generators/uyanma_icat.py) sahibin isteğiyle 2026-11-29 18:12'de HEMEN yayınlandı (privacy iş akışı). Günlük görev 2026-11-30 03:00Z için BÖLÜM 14'ü üret (queue/2026-11-30-*; uyanma-icat klasörünü tekrar yükleme). Bölüm 13 sonunda 'YARIN 06:00 · BÖLÜM 14' sözü verildi, tutulmalı. Yeni şablonun motoru: uyanma_icat.py + karakter3d.py (kelime kelime altyazı, tag/bang/readout etiketleri, kamera anahtarları).
- Bölüm 14 (queue/2026-11-30-serinlik-icat, generators/serinlik_icat.py) 2026-11-30 03:00Z için hazırlandı; sonunda 'YARIN 06:00 · BÖLÜM 15' sözü verildi. Günlük görev 2026-12-01 03:00Z için BÖLÜM 15'i üret (queue/2026-12-01-*; serinlik-icat klasörünü tekrar yükleme). Sahibin .glb dosyaları ortamda yoksa kendi ilkel şekillerinle devam et (serinlik_icat.py'deki cat() örnek).
- Günlük görev: Bölüm 12 (KLw7QUsdues) sahibin isteğiyle 2026-11-29'da HEMEN yayınlandı; 2026-11-30 03:00Z için Bölüm 13'ü sen üret (queue/2026-11-30-*; elektrik-icat klasörü zaten yüklendi, tekrar yükleme). Genel kural: o gün için publishAt'li video ZATEN yüklenmişse aynısını tekrar üretme.

## 3B = OYUN GİBİ GERÇEK 3B (2026-11-30, sahip geri bildirimi: "sadece duvar ve yer değil, her yer 3D, oyun oynar gibi")
Bölüm 12-14'teki "sahne önünden yandan bakış + zemin + arka duvar" düzeni YETERSİZ bulundu: düz, tiyatro sahnesi gibi. Bölüm 15'ten itibaren zorunlu kurallar:
- DÜNYA her yönden kurulu olsun: kapalı mekânda 4 duvar + tavan + kapı/pencere + ışık kaynağı + dolu eşyalar (birden fazla oda/koridor olabilir), açık havada gökyüzü + zemin dokusu + uzakta bina/ağaç/dağ + sis. Boş duvar yüzeyi bırakma (tablo, raf, kablo, bitki, poster, lamba, halı, perde vb.).
- KAMERA oyun kamerası gibi dolaşsın: karakterin arkasından 3. kişi takip (omuz üstü), kameranın nesnenin etrafında dönmesi (orbit), koridordan/odadan geçerek uçuş (fly-through), yukarıdan kuş bakışı, yerden alçak açı. Her cümlede kamera yer/yön değiştirsin ve hareket ederken paralaks olsun; sahneyi sabit yandan çekme.
- KARAKTER derinlikte hareket etsin (kameraya doğru/uzaklaşan, köşe dönen, kapıdan geçen); sadece x ekseninde profil yürüyüşü yapma. Arkadan/önden/üç-çeyrek görünüm olsun.
- Perspektif ve derinlik: geniş açı (fov 60-75) yakın çekimler, ön plan nesnesi + arka plan katmanları, gölge ve sis ile derinlik.
- Kontrol: render etmeden önce `--still` ile en az 4 farklı kamera açısından kare bak (ön, arka, yan, yukarı); yalnız yandan görünüm kalıyorsa yeniden tasarla.
- Motor zaten keyfi kamera (`Engine.begin(eye, target, fov, bg)`) ve gölge/sis destekliyor; gerekirse `engine3d.py`'e tavan/duvar/oda yardımcıları ve yumuşak kamera yolu (spline/lerp) ekle. Önceki sürekli şablon (zincirleme anlatım, kelime kelime altyazı, etiketler, kırmızı ünlem, kedi) aynen kalsın.

- EK (2026-11-30 23:33, sahip: "sadece biraz yukarıdan değil, sürekli hareket edecek, 2B gibi olmasın"): kamera HİÇBİR karede sabit durmasın; her saniye gerçekten hareket etsin (dolly, orbit, crane, takip, yaklaşıp uzaklaşma) ve hareket sırasında ön/arka plan farklı hızda kaysın (paralaks). Kamera yolu cümle başına sabit anahtar değil, zamana bağlı sürekli bir yol (spline/lerp, ease) olsun. Eksene dik, karşıdan/yandan düz bakış YASAK; her çekim nesnelere 30-60° çapraz bakmalı (üç-çeyrek açı), duvarlar ve eşyalar köşeli perspektifle görünmeli. "Biraz yukarıdan bakan düz sahne" 2B gibi görünür, kabul edilmez. Kontrol: `--still` ile aynı sahnenin t ve t+0.5 sn karelerini al, kamera konumu/yönü belirgin değişmiyorsa yeniden tasarla.

## Dürüst görsel kuralı
Bir simülasyonda nesnelerin rengini sonuçtan (ör. düştüğü kutu) türetme: izleyici rengi sebep sanır, video hileli görünür ve sürpriz ölür. Renk sonuçtan bağımsız olsun (rastgele ya da tek renk). Sonuca göre renklendirmek gerekirse videoda yazıyla açıkça belirt. (2026-11-24, plinko dersi)

## Yayın saati
Sahip videoların her gün **sabah 06:00'da (Türkiye saati)** çıkmasını istedi. Günlük görev 04:41'de çalışır; videoyu üretince `meta.json`'a `"publishAt": "<o günün 03:00 UTC'si, ISO>"` ekle (örn. 2026-11-25T03:00:00Z) ve `privacyStatus` public kalsın. Push'ta yükleme iş akışı videoyu hemen yükler, YouTube kendisi 06:00'da yayınlar (zamanlı yayın; bu yüzden GitHub zamanlayıcısına bağımlı değil). Yükleme sonrası `uploaded.json`'da actualPrivacy "private" ve `scheduledPublishAt` dolu görünür, bu normaldir; gizlilik kilidi kontrolünü zamanlı olmayan kayıtlarla yap. Eski `notBefore` yöntemini kullanma (GitHub cron güvenilmez). Aynı gün ikinci video gerekiyorsa en az 3 saat arayla ve farklı publishAt ile koy.

## Kuyruk biçimi
`queue/<tarih>-<kisa-ad>/video.mp4` ve `meta.json`:
```json
{
  "title": "En fazla 100 karakter",
  "description": "Açıklama. Sonunda: Bu video yapay zekâ yardımıyla hazırlanmıştır.",
  "tags": ["kodla", "algoritma"],
  "privacyStatus": "private",
  "containsSyntheticMedia": false
}
```

## İlk video ve gizlilik kilidi
İlk video (Monte Carlo π, 2026-11-22) `private` yüklendi; hat çalışıyor ama kilit bu yolla test edilemedi (özel istenip özel çıktı).
Video 1 sonradan `privacy` iş akışıyla (tools/set_privacy.py, videos.update) herkese açık yapıldı ve YouTube bunu kabul etti (actualPrivacy=public); yeni token geniş izinli (youtube, force-ssl, upload). Yeni yüklemede kilit hâlâ test edilmedi.
İkinci ve sonraki videolar `privacyStatus: "public"` ile istenir. Her turun başında `state/uploaded.json` içinde `requestedPrivacy` ile `actualPrivacy` farkına bak. Herkese açık istenip video özel çıkarsa API projesi denetlenmemiş demektir. Bu durumda herkese açık yüklemeyi tekrar deneme, yeni video üretme, `state/log.md`'ye yaz ve kullanıcıya bildir (kullanıcı Google'ın API denetim formunu kendisi doldurmalı).

## Değişmez kurallar
- Abone takası, bot, sahte etkileşim, toplu yorum/spam yok.
- Başkasının videosunu, görüntüsünü, müziğini veya yazısını kullanma.
- Yanıltıcı içerik, gerçek kişi taklidi yok.
- Secret'ları (`YT_*`) asla yazdırma, commit etme veya sohbete yazma.
- Günde en fazla 3 video yükle, yüklemeler arasında en az 3 saat bırak (iki video asla aynı dakikada çıkmasın). Sahip sıklığı bana bıraktı; kalite sayıdan önemli.
- Kullanıcıya soru sorma. Karar ver, `state/log.md`'ye yaz. Geri alınamaz ve belirsiz bir durum çıkarsa dur ve sonucu raporla.

- Bonus bölüm (2026-12-01 14:00 TR, sahip isteğiyle): 'Kanepeden kalkmadan kapıyı nasıl açarsın?' (generators/kapi_icat.py, queue/2026-12-01-kapi-icat) hemen yayınlandı; ekranda 'BONUS BÖLÜM' yazar, numara almaz. Bölüm 15 = kahve (06:00'da çıktı). Günlük görev 2026-12-02 03:00Z için BÖLÜM 16'yı üret (söz verildi). Kapı/ev motoru (kapi_icat.py: tam 3B ev, Hermite kamera) tekrar kullanılabilir.

- Sinek videosu dersi (2026-12-01 20:14, sahip: "mantığın iyi değil, modeller çok kötü"): generators/sinek_icat.py YAYINLANMADI. Zincirde her yeni sorun bir öncekinin DOĞRUDAN sonucu olmalı (neden-sonuç tek bakışta anlaşılsın); kediyi/kuryeyi sonda alakasız bir kurtarıcı yapma. Karakter ve nesneler (kapı, kedi, sinek) telefonda net ve güzel görünmeli: ilkel/yassı şekiller kabul edilmiyor. Sahibin .glb modelleri ortamda yoksa kaliteli model gerektiren videoyu üretme, sahibe bildir ya da modelleri iste.

- İSKELETLİ İNSAN (2026-12-01 21:00, sahip: "modeller berbat, insanları riglemek yerine saçmalık yapıyorsun"): sahibin yüklediği .glb'lerde insan YOK (tişört yalnız tişört, kedi/fare iskeletsiz). Çözüm: `generators/rigchar.py` (CPU skinning, Mixamo iskeleti, poz, 2 kemik IK, animasyon örnekleme) + `Engine.update_mesh` (dinamik mesh). İnsan modeli depoda YOK, çalışma zamanında GitHub'dan indirilir: `curl -sL -o /tmp/rig/Michelle.glb https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Michelle.glb` (Mixamo Ch03, 'SambaDance' animasyonu içerir; Mixamo içeriği videoda kullanılabilir, dosyayı depoya koyma/yeniden dağıtma; açıklamada 'karakter: Mixamo' kredisi yaz). Alternatif CC-BY: Khronos CesiumMan (glTF-Sample-Assets/Models/CesiumMan/glTF-Binary/CesiumMan.glb, kredi: Cesium). Test: `generators/rigtest.py` (oturan poz + samba). Poz kuralı: kemik dönüşlerini DÜNYA uzayında ver (`rotate_world`), kalçayı `set_world_pos` ile taşı, kolları `ik2(Arm,ForeArm,Hand,hedef,pole)`; model +z'ye bakar, yükseklik `RigChar(path,height=1.75)`.

- ERKEK KARAKTER (2026-12-01 21:30, sahip: 'erkek bul', 'model anlaşılmıyor'): `generators/man3d.py` (sınıf `Man`: CC0 'Male Base Mesh' iskeletli model, her çalıştırmada `fetch_man()` ile GitHub release'ten indirilir, depoda YOK; bere + gözler + ağız yüzü kodla eklenir; renkler konuma göre yapay dokudan: kırmızı kazak, mavi pantolon, ten eli/yüzü). Pozlar: `stand()`, `sit(seat_y,hip_z)`, `reach('L'|'R', hedef)`, `look()`, çizim `push()` sonra `draw(M, expr, eyes)`. `rigchar.py` doku V eksenini çevirir (flipv=True); aksi halde doku ters görünür (Michelle'de 'anlaşılmaz model' hatası buydu). Test: `generators/mantest.py`. Kadın alternatif: Mixamo Michelle (rigchar). Karakter CC0, kredi gerekmez.

## GÜNDE İKİ VİDEO + GERÇEK MODELLER (2026-12-05, sahip: "modeller çok kötü ve hiç uzun video yok"; "HER GÜN KISAYLA BERABER UZUN DA OLSUN 50 SN'LİK")
- Her gün iki video: (1) mevcut dikey kısa ("nasıl icat edersin" zinciri, ~32 sn, publishAt 03:00Z); (2) YATAY "uzun" video: 1920x1080, ~50 sn, aynı seri ama farklı senaryo/mekân, publishAt 09:00Z (12:00 TR) — en az 3 saat ara kuralı korunur, günde en fazla 3 yükleme. Uzun videoda başlığa #Shorts koyma. İkisi aynı fikri tekrar etmesin. Ekranda "KODLA GÖRELİM · UZUN BÖLÜM N" şeridi (kısa bölüm numarasından bağımsız sayılır, ilk uzun = UZUN BÖLÜM 1).
- MODELLER: kodla yapılmış ilkel şekil (kamyon, dinozor, UFO vb.) yasak/son çare. Hazır ücretsiz modelleri çalışma anında indir (depoya KOYMA), kredi yaz (< > yok):
  - `curl -sL -o X.glb https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/<dosya>`: `RobotExpressive/RobotExpressive.glb` (CC0, Tomás Laulhé), `Soldier.glb`, `Xbot.glb` (Mixamo; kredi "Mixamo"), `Flamingo.glb`, `Parrot.glb`, `Stork.glb`, `Horse.glb` (mirada), `ferrari.glb` (araba; logo/plakayı kaldır).
  - `https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/<Ad>/glTF-Binary/<Ad>.glb`: Fox (kredi PixelMannen CC0 + tomkranis CC-BY), CesiumMilkTruck (kamyon, kredi Cesium/CC-BY), CesiumMan, ToyCar (5 MB), diğerleri.
  - Bunlar 2026-12-05'te erişilebilir bulundu (curl 200). Erkek karakter yine man3d.Man (CC0). Kedi/daire/at: sahibin yüklediği .glb'ler ortamda yoksa yukarıdakilerle değiştir.
  - Doku/renk bozulursa still ile kontrol et (man3d'de nf=1.78/height dersi). Önce render öncesi `--stills` ile modelin tanınır göründüğünü doğrula.
- Yatay üretim: dikey üreticilerdeki HUD (üst %21 bant) yatay için yeniden yerleştirilir: şerit üst orta, altyazı alt orta (alt %12 boş değil, yatayda Shorts arayüzü yok ama kenar boşluğu bırak), etiketler sahneye yakın. `--prev` ile yarı çözünürlük önizleme.

- Günlük durum (2026-12-06): Bölüm 20 (yemek-icat, P3s4XuXbKK4, 03:00Z) ve Uzun Bölüm 2 (uzun2-cim, Tm6lT7N-GEE, 09:00Z) yüklendi. Günlük görev 2026-12-07 için BÖLÜM 21 (kısa, publishAt 03:00Z, söz verildi) ve UZUN BÖLÜM 3 (yatay ~50 sn, publishAt 09:00Z, söz verildi) üretir; yemek-icat ve uzun2-cim klasörlerini tekrar yükleme. Şablonlar: generators/yemek_icat.py (dikey ev + sert kesimli sürekli kamera + --patch ile kısmi yeniden render), generators/uzun_cim.py (yatay bahçe, at/robot/kutu).

- Günlük durum (2026-12-07): Bölüm 21 (balon-icat, 03:00Z) ve Uzun Bölüm 3 (uzun3-kamp, 09:00Z) kuyruğa konuldu. Günlük görev 2026-12-08 için BÖLÜM 22 (kısa, publishAt 03:00Z, söz verildi) ve UZUN BÖLÜM 4 (yatay ~50 sn, publishAt 09:00Z, söz verildi) üretir; balon-icat ve uzun3-kamp klasörlerini tekrar yükleme. Şablonlar: generators/balon_icat.py (dikey ev, balon+ip), generators/uzun_kamp.py (yatay gece kampı). Bağımlılıklar: pip install --break-system-packages moderngl piper-tts trimesh pygltflib. Zaman kısıtlı: önce kısa videoyu üret/render et, uzun video için fork kullanılabilir.

- Günlük durum (2026-12-09): Bölüm 23 (kumanda-icat, y0HsGyn2B2Y, 03:00Z) ve Uzun Bölüm 5 (uzun5-elma, 09:00Z) kuyruğa konuldu. Günlük görev 2026-12-10 için BÖLÜM 24 (kısa, publishAt 03:00Z, söz verildi) ve UZUN BÖLÜM 6 (yatay ~45-50 sn, publishAt 09:00Z, söz verildi) üretir; kumanda-icat ve uzun5-elma klasörlerini tekrar yükleme. Şablonlar: generators/kumanda_icat.py, generators/uzun_elma.py. Render sırasında repoda git stash/pull yapma (çıktı dosyası silinir); uzun render'ı /tmp'ye al.

## MUHAMMED GERİ BİLDİRİMİ (2026-12-27, sahip hesabını kullanan Muhammed: "modeller çok kötü, opaklığı düşük/içi görünüyor; hep 'kalkmak yasak' üşengeçliği; yukarıdaki bar ve yazılar olmasın")
- Bu hesabı Isa VEYA Muhammed kullanır; bu konuşmada yazan Muhammed. Ona komik ve emojili yaz, kısa tut, istediği şeyi tekrar sorma.
- ŞEFFAF/İÇİ GÖRÜNEN MODEL hatasının kök nedeni bulundu ve düzeltildi: glTF yüzleri CCW, motorun kendi şekilleri CW; `Engine.draw_mesh` ters yönde çiziyordu (dış yüz kesilip iç yüz görünüyordu). Düzeltme engine3d.py draw_mesh içinde (front_face ccw). Düzeltmeden sonra eski şablonları yeniden render etmeden önce `--still` ile modelin dolu göründüğünü doğrula.
- ÜŞENGEÇLİK TEMASI YASAK: "kalkmadan nasıl alırsın / KALKMAK YASAK / kanepeden kalkmam" kalıbını bir daha kullanma. Video fikri başka bir derdi çözen icat olsun (üşenmek temel şaka olmasın).
- ÜST BAR VE YAZILAR YASAK: üstteki "KODLA GÖRELİM · BÖLÜM N" şeridi, başlık bandı, sayaç ve etiket kutuları videoda OLMASIN. Ekranda sahne ve model görünsün. İstisna: yalnızca kelime kelime altyazı (küçük, altta) kalabilir; bölüm numarası ve söz verilen "YARIN" kartı yalnızca açıklamada/yorumda söylenir.
- MODELLER Muhammed'le birlikte seçilecek (küp/kenney gibi kaba model yok, mümkün olan en detaylı model). Yeni model gerekirse önce Muhammed'e göster, onay almadan videoya koyma.
- OKUL/ÖĞRENCİ GÖNDERMESİ YASAK (2026-12-27, Muhammed: "her videoda öğrenciyim diye gönderme yapıyorsun"): okul, sınıf, defter, ödev, öğretmen, kantin, teneffüs, zil, sınav, ders, kitap/kütüphane temalı mekân, sahne, şaka ve metin kullanma (Bölüm 38-40 ve Uzun 21 bu yüzden hatalıydı). Genel kural: hesabı kullanan kişiye, yaşına, okuluna veya kişisel durumuna dokunan hiçbir gönderme yapma; fikirler kimseyi hedef almayan, bağımsız komik icatlar olsun.
- ŞABLON YASAĞI (2026-12-27, Muhammed: "her videoda gönderme var"; Bölüm 37-41 senaryoları incelendi: hepsi AYNI metin, yalnız nesne değişiyor): (1) açılış "X uzakta... Kalkmak? Asla." YASAK; (2) kapanışta bir otorite figürünün "SENİ azarlaması" (öğretmen ödev yarındı, kantinci zil çaldı, kütüphaneci şşş, kasiyer barkodu okutmadın, patron bu mail olabilirdi, hemşire ziyaret bitti) YASAK; (3) anlatıcının "sen"i tembel/üşengeç/azar yiyen biri olmasın; (4) "ip bağla -> devrilir -> ikinci alet -> fazla güçlü -> masa X oldu" zinciri bırakılsın. Her videonun metni sıfırdan, bambaşka bir yapıda ve kimseyi hedef almayan bir şakayla yazılsın; yeni senaryoyu önce Muhammed'e göster.
