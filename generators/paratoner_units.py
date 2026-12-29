"""Paratoner "nasil icat edersin" videosu (Thunderbolt tasarimiyla). Her birim = bir TTS parcasi + bir gorsel sahne.
Zincir: her sorun bir oncekinin dogrudan sonucu. Kimseyi hedef almaz."""
UNITS = [
    ("firtina", "Yıldırım evin çatısına düştü ve ev yandı.", "Yıldırım evin çatısına düştü ve ev yandı."),
    ("sorun1", "Sorun yıldırım değildi.", "Sorun yıldırım değildi."),
    ("sorun2", "Sorun, yıldırımın doğrudan evin çatısına inmesiydi.", "Sorun, yıldırımın doğrudan evin çatısına inmesiydi."),
    ("cubuk1", "O zaman çatıya uzun bir metal çubuk dikersin.", "O zaman çatıya uzun bir metal çubuk dikersin."),
    ("cubuk2", "Artık yıldırım çatıya değil, çubuğa düşüyor!", "Artık yıldırım çatıya değil, çubuğa düşüyor!"),
    ("icerde", "Ama akım çubuktan çatıya, oradan da evin içine geçiyor. Lambalar patlıyor.", "Ama akım çubuktan çatıya, oradan da evin içine geçiyor. Lambalar patlıyor."),
    ("tel1", "O zaman çubuğa kalın bir bakır tel bağlarsın.", "O zaman çubuğa kalın bir bakır tel bağlarsın."),
    ("tel2", "Teli çatıdan duvara, duvardan da aşağı indirirsin.", "Teli çatıdan duvara, duvardan da aşağı indirirsin."),
    ("tel3", "Artık akım evin içine girmiyor. Ama tel yerde bitiyor.", "Artık akım evin içine girmiyor. Ama tel yerde bitiyor."),
    ("yayilma", "Akım yere çarpıp bahçeye yayılıyor. Bahçedeki komşu da havaya zıplıyor!", "Akım yere çarpıp bahçeye yayılıyor. Bahçedeki komşu da havaya zıplıyor!"),
    ("toprak1", "O zaman teli, toprağın metrelerce derinine çaktığın bir metal çubuğa bağlarsın.", "O zaman teli, toprağın metrelerce derinine çaktığın bir metal çubuğa bağlarsın."),
    ("toprak2", "Artık akım yerin derinine iniyor ve orada sönüyor.", "Artık akım yerin derinine iniyor ve orada sönüyor."),
    ("komsu", "Ama komşunun çatısında çubuk yok. Yıldırım orayı seçiyor.", "Ama komşunun çatısında çubuk yok. Yıldırım orayı seçiyor."),
    ("herkes", "O zaman bütün mahalleye çubuk dikersin.", "O zaman bütün mahalleye çubuk dikersin."),
    ("gelir", "En sonunda fırtına yine geliyor.", "En sonunda fırtına yine geliyor."),
    ("calar", "Yıldırımlar düşüyor ama kimsenin evine bir şey olmuyor!", "Yıldırımlar düşüyor ama kimsenin evine bir şey olmuyor!"),
    ("son", "Tebrikler! Az önce paratoneri icat ettin!", "Tebrikler! Az önce paratoneri icat ettin!"),
]
