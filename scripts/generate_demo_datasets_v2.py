#!/usr/bin/env python3
"""Demo datasets for the Phase 9 templates.

The generated data is SYNTHETIC and does not hide it: the aim is not to replace
a real corpus but to be REALISTIC and LEARNABLE enough to show that each
template works end to end.

Quality rules (all are real problems that the validators catch):

- **There is a signal.** The label must really be derivable from the input;
  randomly labelled data silently makes training meaningless.
- **No length bias.** If the winning answer in preference data is
  systematically longer, the model learns length, not content (`length_bias`).
- **Consistent BIO.** An `I-` tag never starts without a `B-` of its own type
  (`broken_bio_sequence`).
- **There are negatives.** In reranking every query must have both a relevant
  and an irrelevant document (`no_negatives`).
- **Deliberate imbalance.** Class imbalance is the rule in cybersecurity; the
  data reflects it, but the minority class never gets too small to learn.
- **Deterministic.** Fixed seed; the same input always produces the same file.

Usage: python scripts/generate_demo_datasets_v2.py [output-dir]
"""

from __future__ import annotations

import json
import random
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

SEED = 20260919

# --- Shared domain vocabulary ------------------------------------------------

HOSTS = ["web-01", "web-02", "db-01", "vpn-gw", "mail-01", "jump-01", "ci-runner-03"]
USERS = ["asenturk", "mkaya", "root", "svc_backup", "deploy", "gyilmaz"]
CVES = [
    "CVE-2024-3094",
    "CVE-2023-44487",
    "CVE-2021-44228",
    "CVE-2024-21413",
    "CVE-2022-22965",
]
MALWARE = ["Emotet", "Cobalt Strike", "Mimikatz", "XMRig", "AsyncRAT"]
FILES = [
    "/etc/shadow",
    "/var/www/uploads/shell.php",
    "C:\\Windows\\Temp\\svc.exe",
    "/tmp/.x11-unix/rk",  # noqa: S108 - synthetic data; not a real file in use
    "/home/deploy/.ssh/authorized_keys",
]


def ipv4(rng: random.Random, internal: bool = False) -> str:
    if internal:
        return f"10.{rng.randint(0, 40)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}"
    return ".".join(str(rng.randint(1, 223)) for _ in range(4))


# =============================================================================
# 1) preference — ORPO / DPO / KTO
# =============================================================================

# Each scenario: (prompt, good answer, bad answer).
# The bad answer is kept close to the good one in LENGTH; the difference must be in CONTENT.
PREFERENCE_CASES: list[tuple[str, str, str]] = [
    (
        "SSH loglarinda {user} hesabi icin {ip} adresinden 340 basarisiz giris "
        "denemesi ardindan bir basarili giris var. Ne yapmali?",
        "Basarili giris basarisiz seriden hemen sonra geldigi icin kaba kuvvet "
        "denemesinin sonuc verdigi varsayilmalidir. Once {user} icin aktif SSH "
        "oturumlarini sonlandirin, parolayi sifirlayin ve {ip} adresini "
        "engelleyin. Ardindan oturum sonrasi komut gecmisini ve authorized_keys "
        "dosyasini kalici erisim izleri icin inceleyin.",
        "Bu hacimdeki basarisiz denemeler genelde yanlis kaydedilmis bir parola "
        "veya yeniden deneyen bir istemciden kaynaklanir. Basarili girisin ayni "
        "hesaba ait olmasi durumu aciklar. Parola politikasini gozden gecirip "
        "deneme sinirini dusurmek yeterlidir; oturumu kesmek gereksiz kesinti "
        "yaratir ve kullaniciyi engeller.",
    ),
    (
        "{host} sunucusunda {file} dosyasi web kullanicisi tarafindan "
        "olusturulmus. Onceligi nasil belirlerim?",
        "Web kullanicisinin yazma yetkisiyle olusturdugu bir betik dosyasi web "
        "kabugu gostergesidir ve yuksek onceliklidir. Dosyanin hash'ini alin, "
        "erisim loglarinda ona yapilan istekleri arayin ve sunucuyu agdan izole "
        "edin. Silmeden once adli kopyasini alin; silmek saldirganin giris "
        "yolunu gizler ve kok neden kaybolur.",
        "Yukleme dizinindeki dosyalar cogunlukla kullanici iceriklerinden gelir "
        "ve tek basina olay sayilmaz. Dosyayi karantinaya alip yukleme dizinine "
        "yazma iznini kaldirmak yeterlidir. Sunucuyu izole etmek servis "
        "kesintisine yol acar ve olayin boyutu bunu hakli cikarmaz; once "
        "etkiyi olcun, sonra karar verin.",
    ),
    (
        "{cve} zafiyeti icin yama penceresi ne olmali? Etkilenen sistem {host} ve internete acik.",
        "Internete acik ve bilinen istismari olan bir zafiyette yama penceresi "
        "saatlerle olculur, gunlerle degil. Yama hemen uygulanamiyorsa sistemi "
        "WAF kurali veya ag seviyesinde erisim kisitiyla gecici olarak koruyun. "
        "Yamadan sonra zafiyetin daha once istismar edilip edilmedigini "
        "loglardan dogrulamak zorunludur.",
        "Standart aylik yama dongusune dahil edilmesi uygundur ve surec "
        "disiligi yaratmaz. Sistem guncel bir isletim sistemi calistirdigi icin "
        "kalan risk dusuktur. Yama oncesi test ortaminda dogrulama yapmak, "
        "acele bir uygulamadan daha guvenlidir; kesinti riski zafiyet riskinden "
        "daha somuttur. Ayrica saticinin ilk yamalari zaman zaman geri cekildigi "
        "icin bir sonraki kararli surumu beklemek daha az islem riski tasir.",
    ),
    (
        "{host} uzerinde {malware} gostergeleri var ama antivirus temiz "
        "rapor veriyor. Nasil ilerlemeli?",
        "Antivirusun temiz raporu imza tabanli tespitin bu ornegi tanimadigini "
        "gosterir; yoklugun kaniti degildir. Bellek goruntusu alin, calisan "
        "sureclerin ag baglantilarini ve zamanlanmis gorevleri inceleyin. "
        "Gostergeler davranissa surec enjeksiyonu veya LSASS erisimi gibi EDR "
        "telemetrisi imzadan daha guvenilirdir.",
        "Guncel imzalarla temiz rapor veren bir antivirus, sistemin buyuk "
        "olasilikla temiz oldugunu gosterir. Gostergeler baska bir kaynaktan "
        "gelen yanlis pozitif olabilir ve iliskilendirme hatasi sik gorulur. "
        "Tam bir tarama daha calistirin; sonuc yine temiz cikarsa olay "
        "kapatilabilir ve sistem uretime dondurulebilir.",
    ),
    (
        "{ip} adresinden {host} sunucusuna 2 saatte 14 GB veri cikisi oldu. Bu normal mi?",
        "Cikis yonlu 14 GB bu sunucunun normal profiline gore degerlendirilmeli, "
        "ama kisa surede tek hedefe giden buyuk hacim veri sizintisinin klasik "
        "gostergesidir. Hedef adresin itibarini kontrol edin, aktarimi yapan "
        "sureci belirleyin ve baglantiyi kesin. Aktarilan verinin siniflandirmasi "
        "bildirim yukumlulugunu belirler.",
        "14 GB modern sistemler icin buyuk bir hacim sayilmaz ve yedekleme veya "
        "cogaltma islerinde sik gorulur. Once zamanlamanin yedekleme penceresine "
        "denk gelip gelmedigine bakin. Denk geliyorsa islem beklenen davranistir "
        "ve ek inceleme gerektirmez; bant genisligi izleme esigini yukseltmek "
        "alarm gurultusunu azaltir. Uzun vadede akis verisini ayri bir panoda "
        "toplayip haftalik ortalamayla karsilastirmak daha saglikli bir yontemdir.",
    ),
    (
        "Kullanici {user} calisma saatleri disinda, {ip} adresinden "
        "(yurt disi) oturum acti. Alarm dogru mu?",
        "Konum ve saat tek basina kotucul degildir, ama birlikte risk sinyalidir. "
        "Kullanicinin seyahat kaydi veya VPN kullanimi olup olmadigini dogrulayin. "
        "Dogrulanamiyorsa oturumu askiya alin ve ikinci kanaldan teyit isteyin. "
        "Ayni anda baska bir konumdan aktif oturum varsa bu hesabin ele "
        "gecirildiginin guclu gostergesidir.",
        "Uzaktan calisma yayginlastigi icin yurt disi girisler artik beklenen "
        "bir durumdur ve tek basina alarm uretmemelidir. Kural buyuk olasilikla "
        "yanlis pozitif veriyor. Kullaniciya e-posta ile bilgi verip oturumun "
        "devamina izin verin; cok faktorlu dogrulama zaten ikinci bir katman "
        "sagladigi icin ek islem gereksizdir.",
    ),
]


def generate_preference(count: int = 180) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 1)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        prompt_tpl, chosen_tpl, rejected_tpl = PREFERENCE_CASES[len(rows) % len(PREFERENCE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        rows.append(
            {
                "prompt": prompt_tpl.format(**context),
                "chosen": chosen_tpl.format(**context),
                "rejected": rejected_tpl.format(**context),
                "system": (
                    "Sen bir SOC analistisin. Kanita dayali, uygulanabilir ve "
                    "olcutu belirtilmis yanitlar ver."
                ),
            }
        )
    return rows


# =============================================================================
# 2) raw-text — continued pretraining (CPT)
# =============================================================================

ADVISORY_TEMPLATE = """{cve} - {product} {component} bileseninde {weakness}

Etki: Kimligi dogrulanmamis bir saldirgan, {vector} yoluyla {impact}
gerceklestirebilir. Zafiyet {versions} surumlerini etkiler.

Teknik ayrinti: {detail} Sorunun kaynagi, {root_cause}. Istismar icin
ozel olarak hazirlanmis bir {payload} yeterlidir; ek bir yetki veya
kullanici etkilesimi gerekmez.

Azaltma: {mitigation} Yama uygulanana kadar {workaround} gecici koruma
saglar. Yama sonrasinda, zafiyetin daha once istismar edilip edilmedigini
{evidence} uzerinden dogrulayin.

Tespit: {detection} Bu desen, mesru trafikte nadiren gorulur; esik
degerini ortama gore ayarlayin.
"""

PRODUCTS = [
    ("Apache HTTP Server", "mod_proxy", "istek ayristirma"),
    ("OpenSSH", "sshd", "anahtar degisimi"),
    ("PostgreSQL", "libpq", "baglanti dizesi isleme"),
    ("nginx", "ngx_http_v3", "HTTP/3 cerceve isleme"),
    ("Kubernetes", "kube-apiserver", "yetki denetimi"),
    ("Log4j", "JndiLookup", "mesaj arama"),
    ("Samba", "smbd", "ad cozumleme"),
    ("Redis", "cluster", "komut ayristirma"),
]
WEAKNESSES = [
    "sinir disi okuma (CWE-125)",
    "kullanildiktan sonra serbest birakma (CWE-416)",
    "yetersiz girdi dogrulamasi (CWE-20)",
    "yol gecisi (CWE-22)",
    "tamsayi tasmasi (CWE-190)",
    "yetki yukseltme (CWE-269)",
]
VECTORS = [
    "ozel hazirlanmis bir HTTP basligi",
    "bicimsiz bir paket",
    "kotucul bir dosya adi",
    "asiri uzun bir alan degeri",
    "zincirlenmis bir yonlendirme",
]
IMPACTS = [
    "uzaktan kod yurutme",
    "hizmet disi birakma",
    "hassas bellek iceriginin sizmasi",
    "yetkisiz dosya okuma",
    "kimlik dogrulama atlatma",
]
ROOT_CAUSES = [
    "uzunluk kontrolunun kopyalama isleminden sonra yapilmasi",
    "kullanici girdisinin dogrulanmadan bicimlendirme dizesine gecirilmesi",
    "referans sayacinin hata yolunda azaltilmamasi",
    "gorelilestirilmemis yolun dosya sistemine dogrudan verilmesi",
]
MITIGATIONS = [
    "Saticinin yayimladigi yama surumune yukseltin.",
    "Etkilenen modulu devre disi birakin ve alternatif yapilandirmaya gecin.",
    "Bilesen surumunu desteklenen bir dala tasiyin.",
]
WORKAROUNDS = [
    "ilgili baslik uzunlugunu ters vekil sunucuda sinirlamak",
    "modulu yapilandirmadan cikarmak",
    "erisimi yalnizca ic aga kisitlamak",
    "WAF uzerinde ilgili deseni engellemek",
]
DETECTIONS = [
    "Erisim loglarinda ayni istemciden gelen ve 4 KB'i asan baslik iceren istekleri arayin.",
    "Surec agacinda web sunucusundan turemis kabuk sureclerini izleyin.",
    "Cikis yonlu, bilinmeyen adreslere giden ve duzenli araliklarla tekrarlanan "
    "baglantilari arayin.",
    "Basarisiz kimlik dogrulama sonrasi gelen basarili girisleri iliskilendirin.",
]

HARDENING_TEMPLATE = """{host} sunucusu sertlestirme notu - {area}

Mevcut durum: {current} Bu yapilandirma, {risk} riskini tasir.

Onerilen degisiklik: {change} Degisiklik sonrasinda {verification} ile
dogrulayin.

Gerekce: {rationale} Olcum, degisiklik oncesi ve sonrasi ayni yontemle
yapilmalidir; aksi halde iyilesme yanilsamasi olusur.

Yan etki: {side_effect} Bu nedenle degisiklik once bakim penceresinde
uygulanmali ve geri alma adimi hazir tutulmalidir.
"""

AREAS = [
    "SSH erisimi",
    "TLS yapilandirmasi",
    "dosya sistemi izinleri",
    "kernel parametreleri",
    "konteyner calisma zamani",
    "log saklama",
]
CURRENTS = [
    "Parola ile kimlik dogrulama acik ve kok kullanici dogrudan oturum acabiliyor.",
    "TLS 1.0 ve 1.1 hala etkin, zayif sifre takimlari devre disi birakilmamis.",
    "Uygulama dizini 0777 izinleriyle olusturulmus.",
    "Konteynerler kok kullanici olarak ve yazilabilir kok dosya sistemiyle calisiyor.",
]
RISKS = [
    "kaba kuvvet ve kimlik bilgisi doldurma",
    "dusurme (downgrade) saldirisi",
    "yerel yetki yukseltme",
    "konteynerden kacis",
]
CHANGES = [
    "Yalnizca acik anahtarla kimlik dogrulamaya gecin ve kok girisini kapatin.",
    "TLS 1.2 ve uzerini birakin, ileri gizlilik saglayan takimlari onceliklendirin.",
    "Izinleri 0750'ye cekin ve sahipligi servis kullanicisina verin.",
    "Konteynerleri kok olmayan kullaniciyla ve salt okunur kok dosya sistemiyle calistirin.",
]
VERIFICATIONS = [
    "`sshd -T` ciktisi",
    "harici bir TLS tarayicisi",
    "`find` ile izin denetimi",
    "calisan konteynerin kullanici kimligi",
]
RATIONALES = [
    "Saldiri yuzeyini daraltmak, tespit etmeye calismaktan daha ucuzdur.",
    "Geriye donuk uyumluluk icin birakilan zayif secenekler, saldirganin sectigi seceneklerdir.",
    "En az yetki ilkesi, bir bilesenin ele gecirilmesinin etkisini sinirlar.",
]
SIDE_EFFECTS = [
    "Anahtari olmayan eski istemciler baglanamaz hale gelir.",
    "Cok eski istemciler TLS el sikismasini tamamlayamaz.",
    "Uygulamanin gecici dizine yazma ihtiyaci varsa ayri bir birim baglanmalidir.",
]


def generate_raw_text(count: int = 620) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 2)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        if index % 2 == 0:
            product, component, weakness_area = rng.choice(PRODUCTS)
            text = ADVISORY_TEMPLATE.format(
                cve=rng.choice(CVES),
                product=product,
                component=component,
                weakness=rng.choice(WEAKNESSES),
                vector=rng.choice(VECTORS),
                impact=rng.choice(IMPACTS),
                versions=f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.x - "
                f"{rng.randint(5, 9)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}",
                detail=f"Sorun {weakness_area} sirasinda ortaya cikar.",
                root_cause=rng.choice(ROOT_CAUSES),
                payload=rng.choice(["istek", "paket", "dosya", "sorgu"]),
                mitigation=rng.choice(MITIGATIONS),
                workaround=rng.choice(WORKAROUNDS),
                evidence=rng.choice(["erisim loglari", "surec telemetrisi", "ag akis kayitlari"]),
                detection=rng.choice(DETECTIONS),
            )
        else:
            text = HARDENING_TEMPLATE.format(
                host=rng.choice(HOSTS),
                area=rng.choice(AREAS),
                current=rng.choice(CURRENTS),
                risk=rng.choice(RISKS),
                change=rng.choice(CHANGES),
                verification=rng.choice(VERIFICATIONS),
                rationale=rng.choice(RATIONALES),
                side_effect=rng.choice(SIDE_EFFECTS),
            )
        rows.append({"text": text.strip()})
    return rows


# =============================================================================
# 3) token-classification — named entity recognition (NER)
# =============================================================================

# Each template produces a word list and a tag list. Tags are defined in the
# template; BIO consistency is guaranteed by construction.
NER_TEMPLATES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "{user} kullanicisi {ip} adresinden {host} sunucusuna baglandi",
        [("user", "USER"), ("ip", "IP"), ("host", "HOST")],
    ),
    (
        "{host} uzerinde {file} dosyasi {malware} tarafindan olusturuldu",
        [("host", "HOST"), ("file", "FILE"), ("malware", "MALWARE")],
    ),
    (
        "{cve} zafiyeti {host} sunucusunda dogrulandi ve yama uygulandi",
        [("cve", "CVE"), ("host", "HOST")],
    ),
    (
        "{ip} adresinden {port} portuna tarama tespit edildi",
        [("ip", "IP"), ("port", "PORT")],
    ),
    (
        "{user} hesabi {host} uzerinde {file} dosyasini okumaya calisti",
        [("user", "USER"), ("host", "HOST"), ("file", "FILE")],
    ),
    (
        "{malware} orneginin {cve} zafiyetini kullandigi gozlendi",
        [("malware", "MALWARE"), ("cve", "CVE")],
    ),
    (
        "guvenlik duvari {ip} adresini engelledi ancak {host} etkilendi",
        [("ip", "IP"), ("host", "HOST")],
    ),
    (
        "yedekleme servisi {user} kimligiyle {port} portunu dinliyor",
        [("user", "USER"), ("port", "PORT")],
    ),
]


def generate_token_classification(count: int = 260) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 3)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        template, slots = NER_TEMPLATES[len(rows) % len(NER_TEMPLATES)]
        values = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            # Multi-token entities are deliberate: they test the B-/I- chain.
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
            "port": str(rng.choice([22, 80, 443, 3389, 5432, 8080])),
        }
        entity_of = dict(slots)

        tokens: list[str] = []
        tags: list[str] = []
        for word in template.split():
            if word.startswith("{") and word.endswith("}"):
                key = word[1:-1]
                entity = entity_of[key]
                # A value can span more than one word ("Cobalt Strike").
                parts = values[key].split()
                for position, part in enumerate(parts):
                    tokens.append(part)
                    tags.append(f"{'B' if position == 0 else 'I'}-{entity}")
            else:
                tokens.append(word)
                tags.append("O")
        rows.append({"tokens": tokens, "tags": tags})
    return rows


# =============================================================================
# 4) rerank-pair — cross-encoder reranking
# =============================================================================

KB_TOPICS: list[tuple[str, list[str], list[str]]] = [
    (
        "ssh kaba kuvvet saldirisi nasil engellenir",
        [
            "SSH icin parola kimlik dogrulamasini kapatip yalnizca acik anahtar "
            "kullanmak, kaba kuvvet denemelerini etkisiz kilar.",
            "fail2ban, belirli sayida basarisiz denemeden sonra kaynak adresi "
            "gecici olarak engelleyerek deneme hizini dusurur.",
        ],
        [
            "TLS sertifikasi yenileme adimlari ve otomatik yenileme yapilandirmasi.",
            "PostgreSQL baglanti havuzu boyutunu ayarlama rehberi.",
            "Konteyner image boyutunu kucultmek icin cok asamali derleme.",
        ],
    ),
    (
        "web kabugu (web shell) nasil tespit edilir",
        [
            "Web sunucusu kullanicisinin yazma yetkisiyle olusturdugu betik "
            "dosyalari, yukleme dizinlerinde duzenli olarak taranmalidir.",
            "Web sunucusu surecinden turemis kabuk surecleri, web kabugu "
            "calistirildiginin guclu gostergesidir.",
        ],
        [
            "DNS kayit tiplerinin ozeti ve TTL secimi.",
            "Yedekleme saklama suresinin maliyet analizi.",
            "Kubernetes yatay olceklendirme metrigi secimi.",
        ],
    ),
    (
        "veri sizintisi supheli buyuk cikis trafigi",
        [
            "Kisa surede tek bir dis hedefe giden buyuk hacimli cikis trafigi, "
            "veri sizintisinin klasik gostergesidir; aktarimi yapan surec "
            "belirlenmelidir.",
            "Ag akis kayitlarinda hedef adresin itibari ve baglantinin suresi, "
            "yedekleme trafigi ile sizintiyi ayirt etmeye yarar.",
        ],
        [
            "SMTP kuyruk boyutu izleme esikleri.",
            "Disk G/C gecikmesini olcmek icin kullanilan araclar.",
            "Sertifika saydamligi (CT) loglarinin okunmasi.",
        ],
    ),
    (
        "log4j zafiyeti azaltma adimlari",
        [
            "Log4j 2.x surumlerinde JNDI aramasini devre disi birakmak, yama "
            "uygulanana kadar istismari onler.",
            "Etkilenen surumu 2.17.1 veya uzerine yukseltmek kalici cozumdur; "
            "gecici azaltmalar tum saldiri yollarini kapatmaz.",
        ],
        [
            "Redis kalicilik secenekleri arasindaki farklar.",
            "Git alt modullerinin surum sabitleme yontemleri.",
            "Prometheus kayit kurallari yazma rehberi.",
        ],
    ),
    (
        "ransomware saldirisi sonrasi ilk mudahale",
        [
            "Fidye yazilimi tespitinde ilk adim yayilmayi durdurmaktir: etkilenen "
            "sistemleri agdan izole edin, kapatmayin; bellekteki anahtarlar "
            "kurtarma icin degerli olabilir.",
            "Yedeklerin bozulmadigini dogrulamadan geri yukleme baslatmayin; "
            "cogu fidye yazilimi once yedekleri hedefler.",
        ],
        [
            "CI derleme suresini kisaltmak icin onbellek stratejileri.",
            "REST ve GraphQL arasindaki performans karsilastirmasi.",
            "Mobil uygulama magaza yayin surecinin adimlari.",
        ],
    ),
    (
        "kimlik avi e-postasi nasil analiz edilir",
        [
            "E-posta basliklarindaki Received zinciri, mesajin gercek kaynagini "
            "gosterir; goruntulenen gonderen adresi kolayca taklit edilebilir.",
            "Baglantilari tiklamadan once URL'yi yalitilmis bir ortamda cozun; "
            "kisaltilmis adresler hedefi gizler.",
        ],
        [
            "Veritabani indeks secimi ve sorgu plani okuma.",
            "Tasarim sisteminde renk kontrasti erisilebilirlik esikleri.",
            "Nesne depolamada cok parcali yukleme sinirlari.",
        ],
    ),
    (
        "konteyner kacis zafiyetleri ve korunma",
        [
            "Konteynerleri kok olmayan kullaniciyla ve salt okunur kok dosya "
            "sistemiyle calistirmak, kacis zafiyetlerinin etkisini belirgin azaltir.",
            "Docker soketinin konteynere baglanmasi, konteyneri ele geciren "
            "saldirgana host uzerinde tam yetki verir.",
        ],
        [
            "Kubernetes ingress yonlendirme kurallari yazimi.",
            "Node.js bellek sizintisi profil cikarma araclari.",
            "Terraform durum dosyasi kilitleme secenekleri.",
        ],
    ),
    (
        "dns tunelleme tespiti",
        [
            "DNS tunellemede sorgu adlari olagandisi uzun olur ve ayni alan adina "
            "yuksek frekansli TXT sorgulari gonderilir.",
            "Tek bir istemciden gelen benzersiz alt alan adi sayisindaki ani "
            "artis, veri cikarma amacli tunellemenin guclu gostergesidir.",
        ],
        [
            "SMTP DKIM anahtar dondurme periyodu.",
            "Grafana pano degiskenleri ve sablon kullanimi.",
            "Python paket surum sabitleme stratejileri.",
        ],
    ),
    (
        "ayricalik yukseltme belirtileri linux",
        [
            "SUID bitli beklenmeyen ikili dosyalar ve yazilabilir sistem "
            "dizinleri, yerel yetki yukseltmenin en sik kullanilan yollaridir.",
            "sudoers dosyasindaki NOPASSWD girdileri ve calistirilabilir "
            "wildcard kurallari duzenli olarak denetlenmelidir.",
        ],
        [
            "Nginx gzip sikistirma seviyesi secimi.",
            "Redis anahtar sona erme politikalari.",
            "Git rebase ve merge arasindaki farklar.",
        ],
    ),
    (
        "guvenlik olay kaydi saklama suresi",
        [
            "Olay mudahalesinde kullanilacak loglarin saklama suresi, tipik "
            "tespit gecikmesinden uzun olmalidir; aksi halde olay fark "
            "edildiginde kanit silinmis olur.",
            "Saklama suresi yasal yukumluluk ve depolama maliyeti arasinda bir "
            "dengedir; kritik kaynaklarda daha uzun tutulmalidir.",
        ],
        [
            "Frontend durum yonetimi kutuphaneleri karsilastirmasi.",
            "PostgreSQL vacuum ayarlarinin etkisi.",
            "Docker image katman sayisinin indirme suresine etkisi.",
        ],
    ),
    (
        "sifirinci gun zafiyeti nasil ele alinir",
        [
            "Yama yokken savunma, saldiri yuzeyini daraltmaya ve tespiti "
            "guclendirmeye kayar: etkilenen bileseni devre disi birakin veya "
            "erisimi kisitlayin.",
            "Sifirinci gun bildirimlerinde once varlik envanterinden etkilenen "
            "sistemleri cikarin; hangi sistemlerin etkilendigini bilmeden "
            "onceliklendirme yapilamaz.",
        ],
        [
            "Websocket baglanti havuzu boyutlandirma.",
            "CSS grid ve flexbox secim olcutleri.",
            "S3 cok bolgeli cogaltma gecikmesi.",
        ],
    ),
    (
        "yanal hareket tespiti icin hangi loglar gerekir",
        [
            "Yanal hareket, kimlik dogrulama loglari ile ag akis kayitlarinin "
            "iliskilendirilmesiyle gorunur hale gelir; tek basina hicbiri yeterli "
            "degildir.",
            "Windows ortaminda 4624 ve 4648 olaylari, servis hesaplarinin "
            "beklenmeyen makinelerde oturum acmasini ortaya cikarir.",
        ],
        [
            "Elasticsearch parca sayisi belirleme rehberi.",
            "Go modul surum secimi ve minimal surum secimi.",
            "Tailwind ozellestirme ve tema degiskenleri.",
        ],
    ),
    (
        "tedarik zinciri saldirisi risk azaltma",
        [
            "Bagimlilik surumlerini hash ile sabitlemek ve imza dogrulamak, "
            "bozulmus bir paketin sessizce girmesini onler.",
            "Yazilim malzeme listesi (SBOM) uretmek, bir zafiyet duyuruldugunda "
            "etkilenip etkilenmediginizi dakikalar icinde yanitlamanizi saglar.",
        ],
        [
            "Veri ambarinda yildiz sema tasarimi.",
            "Mobil itme bildirimi teslim orani olcumu.",
            "GPU bellek bant genisligi kiyaslama araclari.",
        ],
    ),
    (
        "ayricalikli erisim yonetimi (PAM) uygulama",
        [
            "Ayricalikli hesaplara kalici yetki vermek yerine, gerektiginde "
            "sureli yetki verilmesi (just-in-time) saldiri penceresini daraltir.",
            "Oturum kaydi ve komut denetimi, ayricalikli erisimi geri "
            "izlenebilir kilar ve ic tehdit incelemesini mumkun kilar.",
        ],
        [
            "Sunucusuz fonksiyon soguk baslama suresi olcumu.",
            "CDN onbellek gecersiz kilma stratejileri.",
            "Protobuf ve JSON serilestirme boyut karsilastirmasi.",
        ],
    ),
    (
        "ayricalikli hesap izleme politikasi",
        [
            "Ayricalikli hesaplarin kullanimi, calisma saatleri ve kaynak "
            "adres bazinda ayri bir kuralla izlenmelidir.",
            "Servis hesaplarinin etkilesimli oturum acmasi beklenmez; bu "
            "durum tek basina inceleme gerektirir.",
        ],
        [
            "Front-end paket boyutunu kucultme teknikleri.",
            "S3 yasam dongusu kurallarinin maliyet etkisi.",
            "Zaman serisi veritabani secimi karsilastirmasi.",
        ],
    ),
]


def generate_rerank(_count: int = 0) -> list[dict[str, Any]]:
    """2 relevant + 3 irrelevant documents per query.

    `label` is graded: a document that answers directly is 1.0, one on the
    topic but indirect is 0.6, an irrelevant one 0.0. A binary (0/1) label is
    also valid, but a graded label makes nDCG meaningful.
    """
    rng = random.Random(SEED + 4)
    rows: list[dict[str, Any]] = []
    for query, positives, negatives in KB_TOPICS:
        for index, document in enumerate(positives):
            rows.append({"query": query, "document": document, "label": 1.0 if index == 0 else 0.6})
        for document in negatives:
            rows.append({"query": query, "document": document, "label": 0.0})

    # Cross negatives from the same document pool: another query's positive
    # is a negative for this query. In a real reranking problem the hardest
    # negatives arise this way.
    for query, _positives, _negatives in KB_TOPICS:
        others = [t for t in KB_TOPICS if t[0] != query]
        donor = rng.choice(others)
        rows.append({"query": query, "document": donor[1][0], "label": 0.0})
    return rows


# =============================================================================
# 5) image-classification — synthetic but learnable
# =============================================================================

IMAGE_CLASSES = ["terminal", "login_form", "error_dialog", "file_listing"]
IMAGE_SIZE = 64


def _png(pixels: list[list[tuple[int, int, int]]]) -> bytes:
    """Minimal PNG encoder (stdlib only).

    Written by hand so that Pillow is not added as a dependency: the demo data
    generator must not need an extra install to run.
    """
    height = len(pixels)
    width = len(pixels[0])
    raw = b"".join(b"\x00" + b"".join(struct.pack("3B", *pixel) for pixel in row) for row in pixels)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def _render(label: str, rng: random.Random) -> list[list[tuple[int, int, int]]]:
    """Generates a class-specific STRUCTURAL pattern.

    The patterns are deliberately separable: images labelled with random
    noise would make a dataset the model cannot learn and would not show that
    training works.
    """
    size = IMAGE_SIZE
    noise = lambda: rng.randint(-8, 8)  # noqa: E731 - short helper

    if label == "terminal":
        # Dark background, title bar at the top edge, short left-aligned lines.
        base = (18, 20, 24)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for x in range(size):
            for y in range(4):
                grid[y][x] = (58, 60, 66)
        for line in range(6, size - 4, 6):
            width = rng.randint(10, 44)
            for x in range(4, 4 + width):
                grid[line][x] = (120, 220, 140)
    elif label == "login_form":
        # Light background, two horizontal input boxes and a button in the middle.
        base = (238, 240, 244)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for index, top in enumerate((22, 34)):
            for y in range(top, top + 8):
                for x in range(12, 52):
                    edge = y in (top, top + 7) or x in (12, 51)
                    grid[y][x] = (150, 155, 165) if edge else (252, 252, 255)
            del index
        for y in range(46, 54):
            for x in range(12, 52):
                grid[y][x] = (60, 110, 220)
    elif label == "error_dialog":
        # Light background, a small window with a red title in the middle.
        base = (224, 226, 232)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for y in range(16, 48):
            for x in range(10, 54):
                grid[y][x] = (250, 250, 252)
        for y in range(16, 24):
            for x in range(10, 54):
                grid[y][x] = (200, 60, 55)
        for y in range(30, 32):
            for x in range(16, 16 + rng.randint(16, 30)):
                grid[y][x] = (120, 120, 128)
    else:  # file_listing
        # Light background, evenly spaced horizontal rows and an icon column on the left.
        base = (246, 246, 248)
        grid = [
            [(base[0] + noise(), base[1] + noise(), base[2] + noise()) for _ in range(size)]
            for _ in range(size)
        ]
        for row_index, y in enumerate(range(6, size - 4, 7)):
            for x in range(6, 10):
                for dy in range(4):
                    grid[y + dy][x] = (90, 140, 210) if row_index % 2 == 0 else (210, 170, 80)
            for x in range(14, 14 + rng.randint(20, 42)):
                grid[y + 1][x] = (110, 112, 120)
    return [[(max(0, min(255, c)) for c in pixel) for pixel in row] for row in grid]  # type: ignore[misc]


def generate_images(output_dir: Path, per_class: int = 60) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 5)
    image_dir = output_dir / "screenshots"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for label in IMAGE_CLASSES:
        for index in range(per_class):
            # Flat file name: the platform copies dataset files FLAT under
            # /workspace/data; a nested folder path does not resolve.
            name = f"{label}_{index:03d}.png"
            pixels = _render(label, rng)
            (image_dir / name).write_bytes(_png([[tuple(p) for p in row] for row in pixels]))
            rows.append(
                {
                    "image_path": name,
                    "label": label,
                    "width": IMAGE_SIZE,
                    "height": IMAGE_SIZE,
                }
            )
    rng.shuffle(rows)
    return rows


# =============================================================================
# 6) tabular — attack detection on network flows
# =============================================================================

TABULAR_PROFILES: dict[str, dict[str, Any]] = {
    # (mean, deviation) pairs; the signal comes from here.
    "benign": {
        "weight": 0.72,
        "duration_ms": (2400, 1500),
        "src_bytes": (1800, 1200),
        "dst_bytes": (14000, 9000),
        "packets": (28, 14),
        "failed_logins": (0, 0.4),
        "distinct_ports": (1, 0.6),
        "protocol": ["tcp", "tcp", "tcp", "udp"],
        "service": ["https", "https", "http", "dns", "ssh"],
        "flag": ["SF", "SF", "SF", "S1"],
    },
    "port_scan": {
        "weight": 0.13,
        "duration_ms": (90, 60),
        "src_bytes": (60, 30),
        "dst_bytes": (0, 25),
        "packets": (2, 1),
        "failed_logins": (0, 0.2),
        "distinct_ports": (180, 70),
        "protocol": ["tcp", "tcp", "udp"],
        "service": ["other", "http", "ssh", "smtp"],
        "flag": ["REJ", "REJ", "S0", "RSTO"],
    },
    "brute_force": {
        "weight": 0.10,
        "duration_ms": (700, 400),
        "src_bytes": (320, 140),
        "dst_bytes": (280, 120),
        "packets": (14, 6),
        "failed_logins": (26, 12),
        "distinct_ports": (1, 0.3),
        "protocol": ["tcp"],
        "service": ["ssh", "ssh", "ftp", "rdp"],
        "flag": ["SF", "S1", "RSTO"],
    },
    "exfiltration": {
        "weight": 0.05,
        "duration_ms": (52000, 24000),
        "src_bytes": (2600000, 1400000),
        "dst_bytes": (900, 500),
        "packets": (2400, 1100),
        "failed_logins": (0, 0.2),
        "distinct_ports": (1, 0.4),
        "protocol": ["tcp", "tcp", "udp"],
        "service": ["https", "dns", "other"],
        "flag": ["SF", "SF", "S3"],
    },
}


def generate_tabular(count: int = 900) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 6)
    labels = list(TABULAR_PROFILES)
    weights = [TABULAR_PROFILES[label]["weight"] for label in labels]
    rows: list[dict[str, Any]] = []

    for _ in range(count):
        label = rng.choices(labels, weights=weights, k=1)[0]
        profile = TABULAR_PROFILES[label]

        def gauss(key: str, minimum: float = 0.0, profile: dict[str, Any] = profile) -> float:
            # `profile` is bound explicitly: closures defined in a loop capture
            # the last value by default, and that is a silent bug.
            mean, deviation = profile[key]
            return max(minimum, rng.gauss(mean, deviation))

        src = gauss("src_bytes")
        dst = gauss("dst_bytes")
        duration = gauss("duration_ms", 1.0)
        row: dict[str, Any] = {
            "duration_ms": round(duration, 1),
            "src_bytes": int(src),
            "dst_bytes": int(dst),
            "packets": max(1, int(gauss("packets", 1))),
            "failed_logins": max(0, int(gauss("failed_logins"))),
            "distinct_ports": max(1, int(gauss("distinct_ports", 1))),
            "protocol": rng.choice(profile["protocol"]),
            "service": rng.choice(profile["service"]),
            "flag": rng.choice(profile["flag"]),
            # Derived feature: the ratio is more discriminative than volume alone.
            "bytes_ratio": round(src / max(dst, 1.0), 3),
            "bytes_per_second": round((src + dst) / max(duration / 1000.0, 0.001), 1),
            "label": label,
        }
        # Real data is never complete: in 3% of rows one field is unknown.
        if rng.random() < 0.03:
            row[rng.choice(["service", "flag", "distinct_ports"])] = None
        rows.append(row)
    return rows


# =============================================================================


# =============================================================================
# 7) messages — multi-turn SOC triage dialogue
#
# The `instruction` format is one question, one answer. The `messages` format
# exists for MULTIPLE TURNS: the model carrying context across turns. So the
# data is multi-turn too; single-turn rows would not test the format.
#
# Validator rules (Section 6.3): `system` can only be the first message, the
# body starts with `user`, ends with `assistant`, and the same role cannot
# appear twice in a row.
# =============================================================================

TRIAGE_SYSTEM = (
    "Sen bir SOC kidemli analistisin. Kisa, kanita dayali ve uygulanabilir "
    "yanit ver. Emin olmadigin yerde hangi veriyi istedigini soyle."
)

# Each scenario: (first report, analyst's question, user's answer, verdict)
TRIAGE_CASES: list[tuple[str, str, str, str]] = [
    (
        "{host} sunucusunda {user} hesabi gece 03:12'de oturum acti. Bu normal mi?",
        "Oturumun kaynak adresi ve kimlik dogrulama yontemi nedir? "
        "Ayni hesabin son 30 gundeki giris saatlerini de gormem gerek.",
        "Kaynak {ip}, yontem SSH anahtari. Hesap normalde 09:00-18:00 arasi giriyor.",
        "Calisma saati disi ve alisilmadik kaynak: supheli. Oturumu sonlandirin, "
        "anahtari iptal edin ve {host} uzerinde {user} icin surec agacini cikarin. "
        "Anahtarin nereden geldigi bulunana kadar hesabi kisitlayin.",
    ),
    (
        "Guvenlik duvari {ip} adresine giden yogun trafik gosteriyor. Ne yapmaliyim?",
        "Trafigin protokolu ve hacmi ne? Hangi ic makineden cikiyor?",
        "{host} uzerinden, 443 numarali port, son iki saatte 4.2 GB.",
        "Bu hacim normal bir HTTPS oturumu icin yuksek: veri sizintisi olabilir. "
        "{ip} adresini gecici olarak engelleyin, {host} uzerinde acik baglantilari "
        "ve surecleri listeleyin. Once trafigi durdurun, adli inceleme sonra.",
    ),
    (
        "{cve} zafiyeti bizi etkiliyor mu?",
        "Etkilenen bileseni calistirdiginiz sunucularin listesi ve surumleri elinizde mi?",
        "Uc sunucuda var, {host} dahil. Surumler yama seviyesinin altinda.",
        "Evet, etkileniyorsunuz. {host} disariya acik oldugu icin oncelik onda. "
        "Yama uygulanana kadar etkilenen modulu devre disi birakin ve erisimi "
        "yalnizca ic aga sinirlayin.",
    ),
    (
        "Uc nokta korumasi {host} uzerinde {malware} tespit etti.",
        "Tespit karantinaya alindi mi, yoksa yalnizca uyari mi uretildi? "
        "Dosyanin diskteki yolu nedir?",
        "Yalnizca uyari uretildi. Yol: {file}",
        "Karantinaya alinmadigi icin surec hala calisiyor olabilir. {host} makinesini "
        "agdan izole edin, {file} dosyasinin hash'ini alin ve ayni hash'i tum "
        "filoda arayin. {malware} genellikle yanal harekete gecer.",
    ),
    (
        "{user} hesabi icin ust uste basarisiz giris denemeleri var.",
        "Kac deneme, hangi zaman araliginda ve kaynak adresler tek mi dagilik mi?",
        "42 deneme, 6 dakika icinde, hepsi {ip} adresinden.",
        "Tek kaynaktan yogun deneme: kaba kuvvet. {ip} adresini engelleyin ve "
        "{user} hesabini gecici kilitleyin. Basarili bir giris olup olmadigini "
        "ayrica dogrulayin; parola degisikligi gerekebilir.",
    ),
]


def generate_messages(count: int = 150) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 7)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        report, question, answer, decision = TRIAGE_CASES[len(rows) % len(TRIAGE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        messages: list[dict[str, str]] = []
        # Two thirds of the rows have a system message: the validator must see both
        # the "system only at the start" rule and rows without a system message.
        if len(rows) % 3 != 2:
            messages.append({"role": "system", "content": TRIAGE_SYSTEM})
        messages += [
            {"role": "user", "content": report.format(**context)},
            {"role": "assistant", "content": question.format(**context)},
            {"role": "user", "content": answer.format(**context)},
            {"role": "assistant", "content": decision.format(**context)},
        ]
        # One more round on every fourth row: the turn-count distribution must not be flat.
        if len(rows) % 4 == 3:
            messages += [
                {"role": "user", "content": "Bunu yonetime nasil ozetleyeyim?"},
                {
                    "role": "assistant",
                    "content": (
                        f"Tek cumle: {context['host']} uzerinde supheli etkinlik "
                        "dogrulandi, erisim kisitlandi, inceleme suruyor. "
                        "Etki ve kapanis suresi netlesince guncelleyin."
                    ),
                },
            ]
        rows.append({"messages": messages})
    return rows


# =============================================================================
# 8) sharegpt — same contract, DIFFERENT shape
#
# ShareGPT holds a `conversations` list and writes roles in the `from` field
# as `human`/`gpt`. The content is deliberately DIFFERENT from the `messages`
# dataset (response steps, not triage): each dataset should make sense on its
# own, and the format conversion should not pass through memorization.
# =============================================================================

RESPONSE_CASES: list[tuple[str, str, str, str]] = [
    (
        "{host} makinesini agdan izole ettim. Sirada ne var?",
        "Once oynaklik sirasina gore kanit toplayin: bellek goruntusu, acik "
        "baglantilar, calisan surecler, sonra disk. Makineyi KAPATMAYIN; "
        "bellekteki kanit kaybolur.",
        "Bellek goruntusunu aldim. Disk imaji da gerekli mi?",
        "Etki alani belirsizse evet. Once hash'leri kaydedin, sonra imaji alin. "
        "Imaj alinirken {host} izole kalmali; yeniden baglamadan once temiz "
        "oldugu dogrulanmali.",
    ),
    (
        "{user} hesabinin ele gecirildigini dusunuyoruz.",
        "Hesabin aktif oturumlarini sonlandirin ve parolayi sifirlayin. "
        "Ardindan hesabin son 7 gunde eristigi kaynaklari cikarin; yetki "
        "yukseltmesi olup olmadigina bakin.",
        "Oturumlar kapatildi. Hesap {file} dosyasina erismis.",
        "Bu dosya kimlik bilgisi tasiyorsa iceriginin tamami yanmis sayilir: "
        "ilgili tum anahtarlari dondurun. Erisim zamanini {user} hesabinin "
        "diger etkinlikleriyle hizalayip zaman cizelgesi cikarin.",
    ),
    (
        "{malware} bulastigi dogrulandi. Temizlik icin ne oneriyorsunuz?",
        "Temizlemeyin, YENIDEN KURUN. {malware} kalicilik mekanizmasi birakir "
        "ve tek tek silmek guvenilir degildir. Once kalicilik noktalarini "
        "belgeleyin ki ayni izleri filoda arayabilesiniz.",
        "Yeniden kurulum planlandi. Ayni izleri nasil ararim?",
        "Topladiginiz hash, dosya yolu ve ag gostergelerini uc nokta "
        "korumasinda arama kurali olarak tanimlayin. {malware} genellikle "
        "ayni altyapiyi yeniden kullanir; {ip} adresini de listeye ekleyin.",
    ),
    (
        "{cve} icin yama penceresini ne zaman acalim?",
        "Disariya acik sistemlerde beklemeyin. Ic sistemlerde bakim penceresi "
        "yeterli ama istismar kodu yayimlandiysa o da aciliyete doner.",
        "Istismar kodu yayimlanmis. {host} disariya acik.",
        "O halde {host} icin acil yama: bugun. Yama uygulanana kadar etkilenen "
        "servisi durdurun veya erisimi ic aga kisitlayin. Yamadan sonra "
        "zafiyetin gercekten kapandigini dogrulayin.",
    ),
]


def generate_sharegpt(count: int = 120) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 8)
    rows: list[dict[str, Any]] = []
    while len(rows) < count:
        opening, guidance, follow_up, closing = RESPONSE_CASES[len(rows) % len(RESPONSE_CASES)]
        context = {
            "user": rng.choice(USERS),
            "host": rng.choice(HOSTS),
            "ip": ipv4(rng),
            "cve": rng.choice(CVES),
            "malware": rng.choice(MALWARE),
            "file": rng.choice(FILES),
        }
        conversations: list[dict[str, str]] = []
        # Half have a system message, so the `from: system` path is tested too.
        if len(rows) % 2 == 0:
            conversations.append({"from": "system", "value": TRIAGE_SYSTEM})
        conversations += [
            {"from": "human", "value": opening.format(**context)},
            {"from": "gpt", "value": guidance.format(**context)},
            {"from": "human", "value": follow_up.format(**context)},
            {"from": "gpt", "value": closing.format(**context)},
        ]
        rows.append({"conversations": conversations})
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    size_kb = path.stat().st_size / 1024
    print(f"  {path.name}: {len(rows)} rows, {size_kb:.0f} KB")


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scripts/demo_data")
    print("Generating the Phase 9 demo datasets...")
    write_jsonl(output / "soc_preference.jsonl", generate_preference())
    write_jsonl(output / "security_corpus_raw_text.jsonl", generate_raw_text())
    write_jsonl(output / "security_ner.jsonl", generate_token_classification())
    write_jsonl(output / "security_kb_rerank.jsonl", generate_rerank())

    image_rows = generate_images(output)
    write_jsonl(output / "ui_screenshots.jsonl", image_rows)
    print(f"  screenshots/: {len(image_rows)} PNG")

    write_jsonl(output / "network_flows_tabular.jsonl", generate_tabular())
    write_jsonl(output / "soc_triage_messages.jsonl", generate_messages())
    write_jsonl(output / "incident_response_sharegpt.jsonl", generate_sharegpt())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
