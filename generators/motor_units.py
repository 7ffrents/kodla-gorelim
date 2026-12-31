"""Motoru sifirdan nasil icat edersin (Thunderbolt tasarimi). Her birim = bir TTS parcasi + bir gorsel sahne. Her sorun bir onceki cozumun dogrudan sonucu."""
_T = [
    ("yokus", "Dolu araba yokuşu çıkamadı ve geri geri kaçtı!"),
    ("guc", "Onu yukarı itecek çok güçlü bir şey lazım."),
    ("benzin", "Benzin yanınca çok güçlü itiyor. Ama açıkta yanınca gücü her yere kaçıyor."),
    ("silindir", "O zaman onu kalın bir metal silindirin içine hapsedersin."),
    ("piston", "Ağzına da tam oturan bir piston koyarsın."),
    ("ucus", "Artık bütün güç pistonu itiyor! Ama piston uzaya gidiyor."),
    ("krank", "O zaman silindiri ters çevirir, pistonu bir kolla krank miline bağlarsın."),
    ("yarim", "Artık piston inince mil dönüyor! Ama yarım turda duruyor."),
    ("volan", "O zaman milin ucuna ağır bir tekerlek takarsın. O hızını alınca piston tekrar yukarı çıkıyor."),
    ("duman", "Ama içerisi duman doldu. Yeni benzin giremiyor."),
    ("supap", "O zaman tepeye iki kapak koyarsın. Birinden benzin ve hava giriyor, ötekinden duman çıkıyor."),
    ("buji", "Ama ateşi kim yakacak? O zaman ortaya bir buji takarsın. Tam zamanında kıvılcım çakıyor."),
    ("dort", "Artık motor emiyor, sıkıştırıyor, patlatıyor, dışarı atıyor!"),
    ("yumurta", "Ama motor o kadar ısındı ki, üstünde yumurta pişiyor!"),
    ("su", "O zaman silindirin etrafından su geçirirsin. Motor serinliyor."),
    ("titre", "Ama tek silindir her patladığında araba zıplıyor."),
    ("dortlu", "O zaman dört silindiri yan yana dizersin. Sırayla patlıyorlar, motor yağ gibi dönüyor."),
    ("cik", "Motoru arabaya takarsın ve dolu araba yokuşu uçarak çıkıyor!"),
    ("son", "Tebrikler! Az önce motoru icat ettin! Sen olsan bu motoru neye takardın?"),
]
UNITS = [(k, t, t) for k, t in _T]
