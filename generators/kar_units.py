"""Kar kuremek "nasil icat edersin" videosu (Thunderbolt tasarimi). Her birim = bir TTS parcasi + bir gorsel sahne.
Zincir: her sorun bir oncekinin dogrudan sonucu. Kimseyi hedef almaz."""
UNITS = [
    ("kar", "Kar durmadan yağıyor, köyün bütün yolları kapanıyor!", "Kar durmadan yağıyor, köyün bütün yolları kapanıyor!"),
    ("sorun", "Sorun şu: kar diz boyu oldu, kimse bir adım atamıyor.", "Sorun şu: kar diz boyu oldu, kimse bir adım atamıyor."),
    ("levha", "O zaman iki tahtayı birleştirip büyük bir levha yaparsın.", "O zaman iki tahtayı birleştirip büyük bir levha yaparsın."),
    ("it", "Levhayı itiyorsun, yol açılıyor! Ama kar önünde dağ gibi birikiyor.", "Levhayı itiyorsun, yol açılıyor! Ama kar önünde dağ gibi birikiyor."),
    ("agir", "Artık levha o kadar ağır ki, yerinden oynamıyor.", "Artık levha o kadar ağır ki, yerinden oynamıyor."),
    ("egik", "O zaman levhayı eğik yaparsın, kar da yanlara kayar.", "O zaman levhayı eğik yaparsın, kar da yanlara kayar."),
    ("kapi", "Yol açıldı! Ama kar yanlarda yığılıp evin kapısını kapatıyor.", "Yol açıldı! Ama kar yanlarda yığılıp evin kapısını kapatıyor."),
    ("adam", "O zaman yığılan karı yuvarlayıp kardan adam yaparsın.", "O zaman yığılan karı yuvarlayıp kardan adam yaparsın."),
    ("koy", "Artık yollar açık, kapılar açık ve köy kardan adam dolu!", "Artık yollar açık, kapılar açık ve köy kardan adam dolu!"),
    ("son", "Tebrikler! Az önce kar küreme pulluğunu icat ettin! Sen olsan kardan adama ne takardın?", "Tebrikler! Az önce kar küreme pulluğunu icat ettin! Sen olsan kardan adama ne takardın?"),
]
