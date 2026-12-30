"""Baraj "nasil icat edersin" videosu (Thunderbolt tasarimi). Her birim = bir TTS parcasi + bir gorsel sahne.
Zincir: her sorun bir oncekinin dogrudan sonucu. Kimseyi hedef almaz."""
UNITS = [
    ("sel", "Yağmur durmadı, dere taştı ve sel köyü bastı!", "Yağmur durmadı, dere taştı ve sel köyü bastı!"),
    ("sorun", "Sorun, bütün suyun aynı anda köye akmasıydı.", "Sorun, bütün suyun aynı anda köye akmasıydı."),
    ("duvar1", "O zaman dereye kalın bir taş duvar örersin.", "O zaman dereye kalın bir taş duvar örersin."),
    ("duvar2", "Artık su köye gitmiyor, duvarın arkasında birikiyor!", "Artık su köye gitmiyor, duvarın arkasında birikiyor!"),
    ("tasti", "Ama göl yükseliyor, su duvarın üstünden taşıyor ve duvar çatırdıyor!", "Ama göl yükseliyor, su duvarın üstünden taşıyor ve duvar çatırdıyor!"),
    ("yuksek", "O zaman duvarı daha yüksek ve daha kalın yaparsın.", "O zaman duvarı daha yüksek ve daha kalın yaparsın."),
    ("tutar", "Artık duvar suyu tutuyor. Ama aşağıdaki dere kurudu.", "Artık duvar suyu tutuyor. Ama aşağıdaki dere kurudu."),
    ("ordek", "Ördek bile ne yapacağını bilemiyor.", "Ördek bile ne yapacağını bilemiyor."),
    ("kapak", "O zaman duvarın dibine bir kapak açarsın.", "O zaman duvarın dibine bir kapak açarsın."),
    ("firla", "Ama su o kadar güçlü çıkıyor ki ördek havaya fırlıyor!", "Ama su o kadar güçlü çıkıyor ki ördek havaya fırlıyor!"),
    ("cark", "O zaman kapağın önüne bir çark koyarsın.", "O zaman kapağın önüne bir çark koyarsın."),
    ("lamba", "Çark dönüyor, dinamo elektrik üretiyor ve köyün lambaları yanıyor!", "Çark dönüyor, dinamo elektrik üretiyor ve köyün lambaları yanıyor!"),
    ("son", "Tebrikler! Az önce barajı icat ettin! Sen olsan o suyla ne yapardın?", "Tebrikler! Az önce barajı icat ettin! Sen olsan o suyla ne yapardın?"),
]
