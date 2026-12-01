# Kandidat sumber gizi untuk enam kategori yang belum lengkap

Tanggal penelusuran: 24 Oktober 2026. Lima entri di bawah diaktifkan pada 10 November 2026 sebagai olahan acuan. Nasi Padang dihitung terpisah dari komponen TKPI AP001, FP062, FP024, FP051, dan DP008 yang dipilih pengguna. Nilai di bawah per 100 gram bagian yang dimakan, bukan per foto atau per porsi pengguna.

| Kategori | Entri sumber | Energi kkal | Protein g | Karbohidrat g | Lemak g | Batas pemetaan |
|---|---|---:|---:|---:|---:|---|
| French Fries | USDA SR Legacy, FDC 170698: Fast foods, potato, french fried in vegetable oil | 312 | 3.43 | 41.4 | 14.7 | Kentang goreng dalam minyak nabati; bukan keripik atau kentang panggang, tanpa asumsi saus/topping tambahan. |
| Pizza | USDA SR Legacy, FDC 173292: Fast Food, Pizza Chain, 14 inch pizza, cheese topping, regular crust | 266 | 11.4 | 33.3 | 9.69 | Pizza keju dengan regular crust; bukan seluruh topping atau ketebalan crust. |
| Nasi Goreng | MyFCD 1997, ID 221021: Rice, fried (Nasi goreng) | 193 | 4.9 | 26.3 | 7.6 | Referensi hidangan Malaysia; bahan dan pelengkap tidak cukup dijelaskan pada halaman entri untuk menyamakannya dengan semua nasi goreng Indonesia. |
| Mie Goreng | MyFCD 1997, ID 221010: Mee (wheat noodle), fried (Mee goreng) | 165 | 5.5 | 23.9 | 5.3 | Mi gandum goreng acuan Malaysia; tidak otomatis berlaku untuk mi instan kering, bihun, atau semua resep Indonesia. |
| Sate | MyFCD 1997, ID 222016: Chicken satay (Satay ayam) | 243 | 18.9 | 12.7 | 12.9 | Sate ayam acuan Malaysia. Halaman tidak menjelaskan secara rinci cakupan bumbu/saus; jangan menganggap saus kacang tambahan atau lontong sudah termasuk tanpa verifikasi. |
| Nasi Padang | Artikel Kemenkes: Bolehkah Makan Nasi Padang saat Diet? | Belum ditetapkan | Belum ditetapkan | Belum ditetapkan | Belum ditetapkan | Artikel memberi contoh paket/energi, bukan tabel lengkap empat zat gizi per 100 gram. Gunakan komposisi acuan atau hitung per komponen. |

## Sumber primer dan cara pemeriksaan

### USDA FoodData Central SR Legacy

- Halaman unduh resmi: https://fdc.nal.usda.gov/download-datasets/
- Arsip JSON resmi: https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_json_2018-04.zip
- Dua entri diperiksa langsung dari arsip JSON, bukan disalin dari situs penghitung kalori pihak ketiga.
- Rekaman lengkap untuk FDC 170698 dan 173292 tersedia di arsip resmi.
- Gunakan nutrient number 208 untuk Energy kcal, 203 untuk Protein, 204 untuk Total lipid (fat), dan 205 untuk Carbohydrate by difference. Jangan mencampur definisi karbohidrat dari situs sekunder.
- Sumber juga mencatat porsi acuan French Fries kecil 71 g, sedang 117 g, besar 154 g; pizza satu slice 107 g. Ini porsi referensi sumber, bukan ukuran universal setiap restoran atau hasil pengukuran makanan pengguna.

### MyFCD 1997 Kementerian Kesehatan Malaysia

- Nasi goreng ID 221021: https://myfcd.moh.gov.my/index.php/1997-food-compositon-database/611-rice%2C-fried-%28nasi-goreng%29.html.tmp
- Mi goreng ID 221010: https://myfcd.moh.gov.my/index.php/1997-food-compositon-database/600-mee-%28wheat-noodle%29%2C-fried-%28mee-goreng%29.html.tmp
- Sate ayam ID 222016: https://myfcd.moh.gov.my/myfcd97/index.php/site/detail_product/222016/0/10/-1/0/0/
- Nilai dibaca dari halaman resmi yang dapat diakses melalui alat penelusuran. Halaman legacy sebagian memiliki format yang tidak rapi; akses langsung ke beberapa endpoint gagal pada sesi ini. Simpan bukti halaman/ekspor resmi dan verifikasi ulang sebelum memasukkan ke laporan atau aplikasi final.
- Tahun dataset harus disebut 1997; jangan menyebut angka ini sebagai pengukuran baru tahun 2026.
- Data dapat menjadi alternatif regional dengan label dan batasan yang jelas. Status sumber resmi tidak membuktikan resepnya sama dengan makanan dalam foto pengguna.

### Nasi Padang

- Artikel resmi: https://keslan.kemkes.go.id/view_artikel/2741/bolehkah-makan-nasi-padang-saat-diet
- Artikel menampilkan contoh komponen nasi putih 150 g, gulai nangka 30 g, daun singkong 70 g, serta pilihan lauk dan energi paket yang berbeda.
- Berat lauk serta seluruh protein/lemak/karbohidrat paket tidak diberikan lengkap. Angka energi paket tidak dapat diubah menjadi makronutrien atau nilai per 100 gram tanpa data tambahan.
- Implementasi yang dapat ditelusuri: tentukan komponen dan gram masing-masing, pilih entri matang yang sesuai pada TKPI, lalu jumlahkan `(berat komponen / 100) x nilai gizi komponen`. Sertakan kuah, sambal, dan minyak yang masuk cakupan perhitungan.

## Keputusan yang disarankan sebelum implementasi

1. French Fries dan pizza: tetapkan varian yang persis dijadikan acuan; sediakan konfirmasi olahan.
2. Nasi goreng, mi goreng, sate ayam: putuskan apakah referensi regional Malaysia diterima sebagai acuan atau tim memilih menghitung resep Indonesia yang spesifik.
3. Nasi Padang: definisikan satu paket acuan atau tambahkan pemilihan komponen di aplikasi. Jangan menyamakan semua kombinasi lauk.
4. Catat sumber, ID, tahun, basis 100 gram, dan batas cakupan pada setiap baris referensi. Perubahan tabel gizi tidak membutuhkan training ulang selama label model tetap sama.
