# TEKNOFEST

## HAVACILIK, UZAY VE TEKNOLOJĠ FESTĠVALĠ

## ULAġIMDA YAPAY ZEKA YARIġMASI

## KRĠTĠK TASARIM RAPORU

## TAKIM ADI

## AI Tech

## BAġVURU ID

## 408690

#### 1 / 13

# ĠÇĠNDEKĠLER

İÇİNDEKİLER..................................................................................................................................... 2 ŞEKİL LİSTESİ.................................................................................................................................... 3

KISALTMALAR.................................................................................................................................. 3 1. TAKIM ŞEMASI............................................................................................................................. 4

2. PROJE MEVCUT DURUM DEĞERLENDİRMESİ................................................................. 4 3. ALGORİTMALAR VE SİSTEM MİMARİSİ............................................................................. 5
3.1. Veri Setleri....................................................................................................................... 5 3.2. Algoritmalar..................................................................................................................... 6
4. ÖZGÜNLÜK.................................................................................................................................... 9 5. SONUÇLAR VE İNCELEME..................................................................................................... 11
6. KAYNAKÇA.................................................................................................................................. 12
#### 2 / 13

# ŞEKİL LİSTESİ

ġEKĠL 1: TAKIM ORGANĠZASYONU...................................................................................................... 4

ġEKĠL 2: ÖRNEK EĞĠTĠM VĠDEOSUNUN AYRIġTIRILMASI................................................................ 5

ġEKĠL 3: ĠSTENMEYEN KAMERA AÇISI ĠLE ELDE EDĠLMĠġ GÖRÜNTÜ ........................................... 4

ġEKĠL 4: KARANLIKTA KAYDEDĠLMĠġ GÖRÜNTÜ.............................................................................. 4

ġEKĠL 5: MOZAĠK ARTIRMA ĠġLEMĠ SONUCUNDA OLUġAN GÖRSEL............................................. 4

ġEKĠL 6: YOLOV5 MĠMARĠSĠ.................................................................................................................. 7

ġEKĠL 7: FARKLI VERĠ BOYUTLARINDA HAVUZLAMA YAPAN SPP.................................................. 7

ġEKĠL 8: NON-MAX SUPPRESSĠON ALGORĠTMASINI AÇIKLAYAN GÖRSEL.................................. 8

ġEKĠL 9 YOLOV5 MODELLERĠ.............................................................................................................. 8

ġEKĠL 10: ELDE EDĠLEN UAĠ GÖRÜNTÜSÜ......................................................................................... 9

ġEKĠL 11: ELDE EDĠLEN UAP GÖRÜNTÜSÜ....................................................................................... 9

ġEKĠL 12: UAĠ ALANI EKLENMĠġ GÖRSEL........................................................................................... 9

ġEKĠL 13: GENĠġLETĠLMĠġ UAP ALANI.............................................................................................. 10

ġEKĠL 14: UAP VE UAĠ ALANLARIN ĠNĠġ DURUMUNU KONTROL EDEN ALGORĠTMANIN AKIġ
ġEMASI................................................................................................................................................. 10

ġEKĠL 15: TESPĠT EDĠLEN NESNELERĠN SINIFLANDIRMA HĠYERARġĠSĠ...................................... 11

ġEKĠL 16: MODELĠN EĞĠTĠM SONUÇLARI......................................................................................... 11

ġEKĠL 17: MODELĠN DEĞERLENDĠRME VERĠSĠ ÜZERĠNDEKĠ TAHMĠNLERĠ.................................. 12

#### KISALTMALAR

|ÖTR|Ön Tasarım Raporu|
|---|---|
|YOLO|You Only Look Once|
|UAP|Uçan Araba Pisti|
|UAĠ|Uçan ambulans ĠniĢ pisti|
|FLOPS|floating-point operations per second|
|SPP|Spatial Pyramid Pooling|
|CNN|Convolutional neural network|
|PANet|Path Aggregation Network|
|IoU|intersections of union|
|PNG|Portable Network Graphics|

#### 3 / 13

# 1. TAKIM ġEMASI

“AI Tech” takımı 1 kaptan ve 4 üye olmak üzere 5 kiĢiden oluĢmaktadır. Takım üyelerinin tamamı lisede eğitim görmektedir. Takım üyeleri birbirleri arasında tam bir iletiĢim halinde projeyi yürütmektedir. Projenin mevcut durumunun değerlendirilmesi, özgün fikirlerin ortaya atılması ve uygulanması, geliĢtirilen yapay zeka algoritmasının incelenmesi ve sonuçlarının değerlendirilmesi takım üyelerinin tamamının katıldığı toplantılarda görüĢülmektedir. Üyelerin proje kapsamındaki uzmanlık alanları Ģekil 1’de belirtilmiĢtir.

|||Kaptan|||
|---|---|---|---|---|
|||Takım İçi Koordinasyon|||
|ÜYE 1|ÜYE 2||ÜYE 3|ÜYE 4|
|CNN Algoritmaları|Veri İşleme||Görüntü İşleme Teknikleri|Yapay Zeka Algoritmaları|

**Şekil 1 Takım Organizasyonu**

### 2. PROJE MEVCUT DURUM DEĞERLENDĠRMESĠ

Proje kapsamında ÖTR’de belirtildiği üzere Teknofest Komitesi tarafından yarıĢmaca sağlanan örnek eğitim videosu ve VisDrone veri seti kullanılmıĢtır[1]. Bu veri setleri üzerinde yapılan iĢlemler sonucunda etiketlemeye hazır veriler elde edilmiĢtir. Veriler online bir platform olan MakeSense sitesinde etiketlenmiĢtir[2]. Etiketleme yapılırken özgünlük kısmında belirtilen sınıflandırma hiyerarĢisi kullanılmıĢtır. Bu hiyerarĢi ÖTR raporundan sonra ekip üyelerince tasarlanmıĢ ve projeye dahil edilmiĢtir.

Hazırlanan veri seti içerisinde raylı taĢıtlar kategorisine ait veri bulunmamaktadır. Yapılan literatür araĢtırması sonucunda bu kategoriye ait istenilen kriterleri (kamera açısı vb.) karĢılayan bir veri setine rastlanmamıĢtır. Literatür araĢtırması geniĢletilerek ve farklı kaynaklar taranarak ilgili kategoriye ait veri seti araĢtırmasına devam edilmektedir.

Veri etiketleme iĢleminden sonra elde edilen veriler eğitim (train) ve değerlendirme (validation) verisi olmak üzere 2 gruba ayrılmıĢtır. Eğitim verileri algoritmayı eğitmek için, değerlendirme verileri eğitilmiĢ algoritmanın doğruluk değerini ölçmek için kullanılmıĢtır.

Verilerin ayrılma iĢlemi tamamlandıktan sonra YOLOv5 algoritması online ortamdan yerel bilgisayara aktarılmıĢtır[3]. Kullanılan bilgisayarda ÖTR raporundan farklı bir donanım bulunmamaktadır. Aktarılan algoritma etiketli veriler ile eğitimi gerçekleĢtirmek üzere çalıĢtırılmıĢtır. Eğitilen algoritmadan sonuç almak için gerekli yazılımlar hazırlanmıĢtır. Bu yazılımlar görüntü içerisindeki nesneleri ve nesnelerin koordinatlarını tespit ederek bir listeye atamaktadır. Ayrıca bu yazılım özgünlük kısmında detaylandırılan UAP ve UAĠ alanlarının iniĢ durumunun kontrol edilmesini sağlayan algoritmayı da içermektedir.

EğitilmiĢ algoritma önceden belirlenmiĢ değerlendirme (validation) verisi üzerinde teste tabi tutulmuĢtur. Test sonuçları sonuçlar ve inceleme kısmında yer almaktadır.

Eğitim süresinin kısaltmak ve sistem performansını artırmak için bu aĢamadan sonra yazılım “CUDA” aracılığıyla çalıĢtırılacaktır. GerçekleĢtirilecek olan yarıĢma simülasyonu ve yarıĢma esnasında da yine “CUDA” yazılımı kullanılacaktır.

#### 4 / 13

### 3. ALGORĠTMALAR VE SĠSTEM MĠMARĠSĠ

### 3.1. Veri Setleri

### 3.1.1. Örnek Eğitim Videosu

Teknofest komitesi tarafından tarafımıza sağlanan örnek eğitim videosu 292 saniye uzunluğunda olup yaklaĢık olarak 8760 frame içermektedir. Videonun çözünürlüğü 1920x1080 boyutlarındadır. Öncelikle örnek eğitim videosundaki frame’lerin tamamının kullanılması düĢünülmüĢ ancak ardıĢık frame’lerin birbirinin kopyası niteliğinde olması ve 8760 frame’in tamamının kullanılmasının eğitim süresinini oldukça uzatması gerekçeleriyle videodaki framelerin ayrıĢtırılmasına karar verilmiĢtir. Videodaki frame’ler 10’ lu parçalara ayrılmıĢ daha sonra bu 10’lu parçanın ilk frame’i eğitim verisi olarak kullanılmak üzere belirlenmiĢtir[ġekil 2].

**Şekil 2 Örnek Eğitim Videosunun Ayrıştırılması**

AyrıĢtırma iĢleminden sonra örnek eğitim videosundan 876 adet frame elde edilmiĢtir. Elde edilen görüntüler karlı, güneĢli gibi farklı hava durumlarını içerisinde barındırmaktadır. Bu heterojen yapı geliĢtirilen algoritmanın farklı çeĢitteki veriler üzerinde daha yüksek performans sağlamasına sebep olmaktadır.

### 3.1.2. VisDrone Veri Seti

Algoritmanın eğitiminde kullanılan veri setlerinden bir tanesi de “VisDrone” veri setidir[1].Bu veri seti train (eğitim), validation (değerlendirme) ve test baĢlıkları altında yaklaĢık 10000 adet görsel içermektedir. Veri seti yağmurlu, güneĢli gibi farklı hava durumlarını ve sabah, akĢam gibi günün farklı zamanlarını içeren görseller bulundurmaktadır. Veri setindeki bütün görsellerin kullanılmasının iĢlem yükünü artırması sebebi ile veri seti içerisinde yapılan bir eleme iĢlemi ile veri setinin küçültülmesine karar verilmiĢtir. Bu eleme iĢlemi yapılırken yeni oluĢacak veri setinin de heterojen özelliklere sahip olmasına dikkat edilmiĢtir. Ayrıca veri seti içerisinde bulunan istenmeyen kamera açısı ile elde edilmiĢ görüntüler ile çok yüksek irtifadan çekilmiĢ görüntüler veri seti içerisine dahil edilmemiĢtir. Yine gece vakitlerinde çekilen ve düĢük parlaklığa sahip görseller nesnelerin tam olarak ayırt edilmemesi gerekçesiyle veri setine dahil edilmemiĢtir[ġekil 3-4].

#### 5 / 13

**Şekil 3: İstenmeyen Kamera Açısı ile Elde Edilmiş Görüntü Şekil 4: Karanlıkta Kaydedilmiş Görüntü**

Bu eleme iĢlemi sonucunda 60 adet görsel yapay zekanın eğitiminde kullanılmak üzere belirlenmiĢtir. Belirlenen görseller yarıĢma Ģartnamesinde belirtilen UAP ve UĠA alanlarını içermemektedir. Bu eksikliği gidermek için UAP ve UAĠ alanlarını içeren görseller bu veri seti içerisindeki görsellere eklenmiĢtir. Bu iĢlem hakkında detaylı bilgi “özgünlük” kısmında yer almaktadır.

### 3.2. Algoritmalar

YarıĢma Ģartnamesinde belirtilen görevlerin yerine getirilmesini sağlamak üzere “YOLOv5” algoritmasının kullanılmasına karar verilmiĢtir[4]. YOLOv5 önceki YOLO versiyonlarının geliĢtirilmiĢ halidir. YOLO algoritmaları görüntülerdeki veya videolardaki nesneleri ve bu nesnelerin koordinatlarını aynı anda tespit eder [5]. Bu bağlamda YOLOv5 algoritması bir nesne tespit algoritması olup görüntü sınıflandırma (image classification) algoritmalarından farkı tek bir nesneye ait resimleri tanımlamak değil, birden fazla nesne içeren resimlerde her bir nesneyi ayrı ayrı tespit etmesidir.

||Proje ön değerlendirme raporunda belirtildiği üzere algoritmanın farklı nitelikteki verilerle eğitilmesi için|
|---|---|
||“veri artırma (Data Augmentation)” iĢleminin uygulanmasına karar verilmiĢti. Veri artırma iĢlemi sahip olunan veriler üzerinde farklı görüntü iĢleme teknikleri uygulanarak veri sayısının artırılmasını ifade etmektedir. YOLOv5 algoritması ise eğitim sırasında her eğitim grubu (Batch) için veri artırma iĢlemini uygulamaktadır. Bu veri artırma iĢlemleri ölçekleme (scaling), Renk alanı ayarı (Color Space Adjustment) ve Mozaik artırmadır (Mosaic Augmentation)[6]. Bunlardan en yeni olanı ve en önemlisi olan mozaik artırma aynı eğitim grubu içerisindeki 4 görseli oranlı 4 karoya çevirmektedir[ġekil 5].Bu iĢlem sayesinde hem veri sayısı artırılmakta hem de görüntü içerisindeki küçük nesnelerin tespiti daha|
|doğru yapılabilmektedir[6].||

**Şekil 5: Mozaik artırma işlemi sonucunda oluşan görsel**

#### 6 / 13

YOLOv5 mimarisi 1 adet giriĢ katmanı, 1 adet omurga (backbone) katmanı, 1 adet boyun (neck) katmanı ve 1 adet baĢ (head) katmanından oluĢur[ġekil 6].

**Şekil 6: YOLOv5 Mimarisi [7]**

||GiriĢ katmanında algoritmada kullanılacak görsellerin algoritma tarafından alınması sağlanır.|
|---|---|
||Algoritmanın eğitimi sırasında algoritmada kullanılacak görsellerin boyutu 480x480 çözünürlüğe sahip olacak Ģekilde ayarlanmıĢtır. Resim çözünürlüğünün çok küçük olması resim içerisindeki nesnelerin özelliklerini kaybetmesine sebep olurken çözünürlüğün çok büyük olması eğitim için gereken süreyi ve CPU-GPU kullanımını artırmaktadır. Bu bağlamda çözünürlüğün belirlenmesinde bu iki durum göz|
|önüne alınmıĢtır.||

“Backbone” katmanında resimler üzerinde özellik çıkarımı (feature extraction) iĢlemi uygulanır. Backbone katmanında CSP modeli kullanılmaktadır. CSP gradyan kaybolması (Vanishing Gradient) sorununu giderir, ağı özellikleri yeniden kullanmaya teĢvik eder, parametre ve FLOPS sayısını azaltır[6].

“Backbone” katmanında kullanılan bir diğer yapı ise SPP yapısıdır[8]. Bu yapı bir havuzlama (pooling) katmanı olup ağın sabit boyutlu kısıtlamasını kaldıran bir havuz katmanıdır. Bu katman sayesinde CNN’e sabit boyutlu giriĢ görüntüsü gerektirmez. Aynı zamanda ağa giriĢ yapan görseller üzerinde kırpma (crop) ve çözgü (Warp) iĢlemlerinin yapılması ihtiyacını önler.

**Şekil 7: Farklı Veri Boyutlarında Havuzlama Yapan SPP [9]**

Algoritmanın “Neck” katmanında komĢu özellik haritalarından (feature map) daha detaylı bilgilerin çıkarılması sağlanır. Bu kısımda bulunan “PANet” yapısının en önemli özelliği algoritma içerisinde mekânsal bilgiyi korumasıdır[10]. YOLOv3’ten bu yana güncellenen bu yapı büyük nesnelerin sahip

#### 7 / 13

olduğu uzamsal bilginin çok fazla katmana yayılması sorununa çözüm üreterek algoritma içerisinde “kısayol” oluĢturur[11].

|“Head” katmanında ise en küçük sınırlayıcı kutular bulunur ve her kutunun sınıfı belirli bir güven skoru||
|---|---|
|ile tahmin edilir. YOLOv5 içerisinde her nesne için ayrı ayrı en küçük sınırlayıcı kutu oluĢturmaya||
|yarayan “Anchor Box” yöntemi kullanılmaktadır. Temel olarak Anchor Box yöntemi nesnelerin üzerine||
|binlerce sınırlayıcı kutu çizerek bunlar arasından güven skoru en fazla olanı|seçmeye dayalı bir|
|yöntemdir. Güven skoru en fazla olan kutuların seçilmesinde “Non Max Suppression” algoritması||
|kullanılır. Bu algoritma IoU yöntemi ile sınırlayıcı kutu sayısını minimuma indirir[12][ġekil 8].||

**Şekil 8: Non-Max Suppression Algoritmasını Açıklayan Görsel[13]**

YOLOv5 “s,l,m ve x” olmak üzere 4 farklı modele sahiptir. Bu modeller kendi içinde doğruluk ve eğitim süresi açısından avantajlara ve dezavantajlara sahiptir [ġekil 2]. Ekibimiz tarafından doğruluk oranı en yüksek olan “YOLOv5x” kullanılmıĢtır. Algoritmanın eğitimi sırasında baĢlangıç ağırlıkları (initial weights) olarak “COCO” veri seti üzerinde eğitilmiĢ YOLO modelinin ağırlıkları kullanılmıĢtır. Böylece algoritmanın eğitim sırasında doğruluk oranının daha hızlı artması sağlanmıĢtır.

**Şekil 9 YOLOv5 Modelleri [14]**

#### 8 / 13

### 4. Özgünlük

### 4.1. Veriler üzerinde UAP ve UAĠ alanlarının çoğaltılması

Veri seti içerisinde bulunan UAP ve UAĠ alanlarını içeren verilerin sayısının az olması ve bu alanların tespitinin algoritmanın önemli noktalarından biri olması sebebiyle takımımız tarafından UAP ve UAĠ alanlarının çoğaltılması kararlaĢtırılmıĢtır. Ġlk olarak elimizde mevcut olan UAP ve UAĠ alanları fotoğraf düzenleme uygulamaları yardımıyla ilgili resimlerden kesilerek arka planı boĢ matrislerden oluĢan bir resim formatı olan “png”ye dönüĢtürülmüĢtür[Görsel]. Daha sonra bu görseller içerisinde UAP ve UAĠ alanları içermeyen “VisDrone” veri setindeki görseller üzerine eklenmiĢtir[Görsel]. Ġlk baĢta UAP ve UAĠ içeren görsel sayısı 112 iken bu iĢlemden sonra görsel sayısı 173’ya çıkarılmıĢtır.

**Şekil 10: Elde Edilen UAİ Görüntüsü**

**Şekil 11: Elde Edilen UAP Görüntüsü**

**Şekil 12: UAİ Alanı Eklenmiş Görsel**

#### 9 / 13

### 4.2. UAP ve UAĠ alanlarının iniĢ durumunun kontrol edilmesinin sağlayan algoritma

YarıĢma Ģartnamesinde belirtilen görevlerden bir tanesi de UAP ve UAĠ alanlarının iniĢ için uygun olup olmadığının kontrol edilmesidir. Takımımız da bu göreve yönelik olarak özgün bir algoritma geliĢtirmiĢtir. Algoritma öncelikli olarak değerlendirilen frame(görüntü) içerisinde UAP veya UAĠ alanlarının olup olmadığını kontrol etmektedir. Frame içerisinde bu alanların bulunması halinde ilgili alanların koordinatları YOLOv5 algoritması yardımıyla tespit edilmektedir. Belirlenen bu koordinatlar üzerinde geniĢletme iĢlemi uygulanmaktadır[Görsel 1-2]. Bu iĢlemin uygulanmasının amacı ilgili alanların sadece üzerinde değil aynı zamanda yakınında da iniĢi engelleyecek nesnelerin bulunup bulunmadığının kontrol edilmesidir. Alanların geniĢletilmesinden sonra geliĢtirilen algoritma ilgili koordinatların içerisinde baĢka nesnelerin bulunup bulunmadığını kontrol etmektedir. Bu noktada diğer nesnelerin koordinatları yine YOLOv5 aracılığıyla elde edilmektedir. UAP ve UAĠ alanlarının koordinatları içerisinde baĢka nesnelerin bulunması halinde iniĢ durumu uygunsuz olarak nitelendirilmektedir. Algoritma çalıĢma mantığı ġekil ..’daki akıĢ Ģemasında belirtilmiĢtir.

**Şekil 13: Genişletilmiş UAP Alanı**

**Şekil 14: UAP ve UAİ Alanların İniş Durumunu Kontrol Eden Algoritmanın Akış Şeması**

#### 10 / 13

### 4.3. Tespit edilecek nesnelerin gruplandırılması

YarıĢma Ģartnamesinde Motorlu Karayolu TaĢıtları ve Raylı TaĢıtların “TaĢıt” olarak sınıflandırılması gerektiği belirtilmiĢtir. Ancak eğitilecek olan yapay zeka modeline bu taĢıtların hepsini bir tür olarak vermek sınıfsal doğruluğu düĢürecek ve algoritmanın daha kötü sonuç vermesine sebep olacaktır. Örneğin “Kamyon” taĢıtı ile “Motosiklet” taĢıtının aynı kategoride sınıflandırılması o sınıfa ait özgün özelliklerin algoritma tarafından öğrenilememesine sebep olacaktır. Ekibimiz de bu sorunun önüne geçmek için tespit edilecek nesne türlerini yeniden sınıflandırmıĢtır[ġekil]. Bu sınıflandırma sonucunda yapılan tahminler düzenlenerek tekrardan yarıĢma Ģartnamesinde belirtilen sınıflandırma formatına uygun hale dönüĢtürülmüĢtür.

**Şekil 15: Tespit Edilen Nesnelerin Sınıflandırma Hiyerarşisi**

### 5. SONUÇLAR VE ĠNCELEME

Yapay zeka modelinin eğitimi tamamlandıktan sonra ekibimiz modelin doğruluğunu ve performansını değerlendirmiĢtir. Yapay zeka modeli 50 epochs değeri için çalıĢtırılmıĢtır. 50. epochs değerinden sonra doğruluk oranında önemli bir artıĢ görülmediği için bu değer yeterli görülmüĢtür. Her bir epochs içerisinde bütün veriler 16’lı grup Ģeklinde modelden geçmiĢtir. Bu noktada ilk baĢta gruptaki veri sayısını belirten parametre (batch size) 32 olarak belirlenmiĢ fakat yüksek çözünürlükteki çok sayıda resmin sistem donanımının performans özelliklerini aĢtığı görülünce gruplar 16’lı olacak Ģekilde düzenleme yapılmıĢtır.

Algoritmanın 50 epochs değeri için gösterdiği performans grafikleri ġekil 16’da verilmiĢtir.

**Şekil 46: Modelin Eğitim Sonuçları**

#### 11 / 13

Grafikler incelendiğinde model mAP_0.5 parametresi için %89 doğruluk oranı gösterdiği belirlenmiĢtir. Ayrıca modelin kayıp oranının da oldukça düĢük olduğu fark edilmektedir. Bu da modelin görüntülerdeki küçük nesneleri de tespit etme yetisine sahip olduğunu göstermektedir. Bu sonuç algoritmada kullanılan SPP yapısının etkisini göstermektedir.

Modelin değerlendirme verisi üzerinde yaptığı bazı tahminler Ģekil 17’de verilmiĢtir. Resim üzerine yazı yazdırma iĢleminde Türkçe karakter problemi yaĢanmıĢtır. En kısa zamanda düzeltilecektir.

**Şekil 17: Modelin Değerlendirme Verisi Üzerindeki Tahminleri**

### 6. KAYNAKÇA

#### [1] Veri Seti EriĢim Linki: <u>[http://aiskyeye.com/](http://aiskyeye.com/)</u>

#### [2] Ġnternet Sitesi EriĢim Linki: <u>[https://www.makesense.ai/](https://www.makesense.ai/)</u>

#### [3] Kaynak Kod EriĢim Linki: <u>[https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)</u>

[4] Couturier, R., Noura, H.N., Salman, O., Sider, A., 6 Temmuz 2021, A DEEP LEARNING OBJECT DETECTION METHOD FOR AN EFFICIENT CLUSTERS INITIALIZATION

[5] Akdeniz, A.N., Yolov5 ile Nesne Tespiti, 4 Ağustos 2021, EriĢim Adresi: <u>[https://medium.com/@akdenizz7/yolov5-ile-nesne-tespiti-](https://medium.com/@akdenizz7/yolov5-ile-nesne-tespiti-)</u> <u>8aa370febfc0#:~:text=Nesne%20Tespiti(Object%20Detection)%3B,ile%20ilgili%20bir%20bilgisayar%</u> <u>20teknolojisidir</u>.

[6] Solawetz, J., YOLOv5 New Version-Improvements And Evaluation, 29 Haziran 2020, EriĢim Adresi: <u>[https://blog.roboflow.com/yolov5-improvements-and-evaluation/](https://blog.roboflow.com/yolov5-improvements-and-evaluation/)</u>

[7] Görsel EriĢim Adresi: <u>[https://www.researchgate.net/figure/YOLO-v5-Architecture-Overview-](https://www.researchgate.net/figure/YOLO-v5-Architecture-Overview-)</u> <u>3_fig2_351355008</u>

[8] He, K.; Zhang, X.; Ren, S.; Sun, J.; 18 Haziran 2014; Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition

#### 12 / 13

[9] Görsel EriĢim Adresi: <u>[https://www.researchgate.net/figure/The-network-structure-with-a-spatial-](https://www.researchgate.net/figure/The-network-structure-with-a-spatial-)</u> <u>pyramid-pooling-layer_fig1_329147074</u>

[10] S. Liu, L. Qi, H. Qin, J. Shi and J. Jia, 18 Eylül 2018, Path Aggregation Network for Instance Segmentation

[11] R, M., PANet: Path Aggregation Network In YOLOv4, 3 Temmuz 2020, EriĢim Tarihi: 02.06.2022, EriĢim adresi: <u>[https://medium.com/clique-org/panet-path-aggregation-network-in-yolov4-](https://medium.com/clique-org/panet-path-aggregation-network-in-yolov4-)</u> <u>b1a6dd09d158</u>

[12]K, S., 1 Ekim 2019, Non-maximum Suppression (NMS), EriĢim Tarihi: 07.06.2022, EriĢim Adresi: <u>[https://towardsdatascience.com/non-maximum-suppression-nms-93ce178e177c](https://towardsdatascience.com/non-maximum-suppression-nms-93ce178e177c)</u>

[13] Görsel EriĢim Adresi: <u>[https://towardsdatascience.com/non-maximum-suppression-nms-](https://towardsdatascience.com/non-maximum-suppression-nms-)</u> <u>93ce178e177c</u>

#### [14] Görsel EriĢim Adresi: [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)

#### 13 / 13
