# Çağrı kesintileri ve örtüşmeler hareket geçmişini nasıl etkiler?

`spans(rows)` işlevini her oturum ve ilgi bölgesi (ROI) için ayrı çağırın. Satırları geliş sırasıyla verin. Her satırda sırasıyla çağrı numarası, milisaniye cinsinden zaman damgası ve bölgenin merkezini kaplayan kutu sayısı bulunur. Bir çağrı eksikse, saat geriye giderse veya merkezin hangi hayvana ait olduğu belirsizleşirse hareket geçmişi kesilir. Bağlantı yeniden kurulduğunda işlevi baştan çağırın. Bu çevrimdışı kontrol, görünür bir kesinti olmadan iki hayvanın kimliğinin yer değiştirdiğini saptayamaz.

DEMO-CUESEQ-18 deneyinde atlanan bir çağrı yüzünden 1,2 saniye gibi görünen hareket, kontrol sonrasında 0,3 saniyelik iki ayrı parçaya ayrıldı. DEMO-CUESWAP-18 deneyinde görünür örtüşme anında geçmişi sıfırlamak, iki kimliği birbirine karıştıran çağrı sayısını altıdan sıfıra indirdi. İkinci hayvan algılanmadığında aynı altı çağrıda karışıklık sürdü. Bu kontroller sentetik girdilerle yapıldı. Yalnızca süreye bakarak hayvanın sıkıntı yaşadığı sonucuna varmayın veya alarm üretmeyin.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/cue_continuity -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
