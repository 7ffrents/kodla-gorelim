"""Yel degirmeni "nasil icat edersin" videosu (Thunderbolt tasarimi). Her birim = bir TTS parcasi + bir gorsel sahne.
Zincir: her sorun bir oncekinin dogrudan sonucu. Kimseyi hedef almaz."""
UNITS = [
    ("ruzgar", "Rüzgâr hiç durmuyor, köyün çarşafları ve şapkaları uçup gidiyor!", "Rüzgâr hiç durmuyor, köyün çarşafları ve şapkaları uçup gidiyor!"),
    ("sorun", "Sorun şu: bu koca rüzgâr bedava ama boşa esiyor.", "Sorun şu: bu koca rüzgâr bedava ama boşa esiyor."),
    ("kanat", "O zaman tepeye bir direk dikip dört çarşafı kanat yaparsın.", "O zaman tepeye bir direk dikip dört çarşafı kanat yaparsın."),
    ("don", "Artık kanatlar dönüyor! Ama hiçbir şeyi çevirmiyorlar.", "Artık kanatlar dönüyor! Ama hiçbir şeyi çevirmiyorlar."),
    ("tas", "O zaman direğin içine bir değirmen taşı koyarsın.", "O zaman direğin içine bir değirmen taşı koyarsın."),
    ("bugday", "Taş dönüyor ama ezecek bir şey yok. O zaman üstüne buğday dökersin.", "Taş dönüyor ama ezecek bir şey yok. O zaman üstüne buğday dökersin."),
    ("un", "Taş buğdayı ezip un yapıyor! Ama rüzgâr unu kapıp bütün köyü beyaza boyuyor!", "Taş buğdayı ezip un yapıyor! Ama rüzgâr unu kapıp bütün köyü beyaza boyuyor!"),
    ("cuval", "O zaman taşın altına bir çuval bağlarsın.", "O zaman taşın altına bir çuval bağlarsın."),
    ("firin", "Çuvallar doluyor. Ama un yenmez, o zaman bir fırın yakarsın.", "Çuvallar doluyor. Ama un yenmez, o zaman bir fırın yakarsın."),
    ("ekmek", "Artık fırından sıcacık ekmekler çıkıyor ve bütün köy ekmek kokuyor!", "Artık fırından sıcacık ekmekler çıkıyor ve bütün köy ekmek kokuyor!"),
    ("son", "Tebrikler! Az önce yel değirmenini icat ettin! Sen olsan o unla ne pişirirdin?", "Tebrikler! Az önce yel değirmenini icat ettin! Sen olsan o unla ne pişirirdin?"),
]
