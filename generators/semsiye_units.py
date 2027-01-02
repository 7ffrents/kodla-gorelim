"""Semsiye "nasil icat edersin" videosu (Thunderbolt tasarimi). Her birim = bir TTS parcasi + bir gorsel sahne.
Zincir: her sorun bir oncekinin dogrudan sonucu. Kimseyi hedef almaz."""
UNITS = [
    ("yagmur", "Yağmur bardaktan boşanırcasına yağıyor, köyde kuru yer kalmadı!", "Yağmur bardaktan boşanırcasına yağıyor, köyde kuru yer kalmadı!"),
    ("islak", "Sorun şu: yağmur tam tepene yağıyor ve sırılsıklam oldun.", "Sorun şu: yağmur tam tepene yağıyor ve sırılsıklam oldun."),
    ("yaprak", "O zaman koca bir yaprak alıp başının üstünde tutarsın.", "O zaman koca bir yaprak alıp başının üstünde tutarsın."),
    ("ruzgar", "Ama rüzgâr esiyor ve yaprak elinden kaçıp uçuyor.", "Ama rüzgâr esiyor ve yaprak elinden kaçıp uçuyor."),
    ("sopa", "O zaman yaprağı bir sopaya bağlarsın, artık rüzgâr götüremez.", "O zaman yaprağı bir sopaya bağlarsın, artık rüzgâr götüremez."),
    ("birik", "Ama yaprak düz olduğu için su ortasında birikiyor ve bir anda tepene boşalıyor!", "Ama yaprak düz olduğu için su ortasında birikiyor ve bir anda tepene boşalıyor!"),
    ("kubbe", "O zaman yaprağı ortadan yukarı kabartırsın, su da kenarlara kayar.", "O zaman yaprağı ortadan yukarı kabartırsın, su da kenarlara kayar."),
    ("dar", "Ama yaprak küçük kalınca, su kenardan omuzlarına akıyor.", "Ama yaprak küçük kalınca, su kenardan omuzlarına akıyor."),
    ("genis", "O zaman yaprağı genişletip tellerle gererek şemsiye yaparsın.", "O zaman yaprağı genişletip tellerle gererek şemsiye yaparsın."),
    ("koy", "Artık yağmur yağsa da köyde herkes kuru, tavuk bile!", "Artık yağmur yağsa da köyde herkes kuru, tavuk bile!"),
    ("son", "Tebrikler! Az önce şemsiyeyi icat ettin! Sen olsan şemsiyen ne renk olurdu?", "Tebrikler! Az önce şemsiyeyi icat ettin! Sen olsan şemsiyen ne renk olurdu?"),
]
