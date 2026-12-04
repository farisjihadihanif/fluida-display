# Fluida Display

![Preview Marquee Fluida Display](previews/5_simulasi_marquee_portofolio.png)

**Fluida Display** adalah _typeface_ bergaya **Organic Liquid Display Sans-Serif** yang dibangun secara prosedural menggunakan Python. Font ini terinspirasi dari tipografi _liquid-chrome_ bertuliskan _"FARIS JIHADI HANIF LUBIS"_ pada elemen _running text_ (marquee) di Section 1 halaman utama website portofolio pribadi.

Proyek ini disusun untuk memenuhi **Tugas 1 — Perancangan Font Personal** pada mata kuliah **Multimedia, Animasi, dan Visualisasi (MAV)**, Program Studi Informatika, Fakultas Sains dan Teknologi, UIN Sunan Kalijaga Yogyakarta.

---

## Karakteristik Utama

- **Estetika Cair (_Organic Liquid_):** Memadukan kontras antara bagian pinggang goresan yang menyempit (_pinched waist_) dan ujung tetesan yang membulat (_teardrop bulbous terminals_).
- **Smooth-Min SDF Blending:** Pertemuan antar-goresan melebur secara halus menggunakan fungsi _smooth-minimum_ polinomial kubik (_metaball blending_).
- **Cakupan Karakter Lengkap:** Terdiri dari **96 glyph** standar ASCII (`.notdef` + `A–Z`, `a–z`, `0–9`, spasi, dan 32 simbol/tanda baca), termasuk titik tengah pada angka `0` agar mudah dibedakan dari huruf `O`.
- **Dual Format:** Tersedia dalam format **OpenType (`.otf`)** berbasis kurva _Cubic Bezier_ dan **TrueType (`.ttf`)** berbasis kurva _Quadratic Bezier_.

---

## Spesifikasi Teknis

| Parameter                 | Nilai                                                       |
| :------------------------ | :---------------------------------------------------------- |
| **Nama Font**             | Fluida Display Regular                                      |
| **Versi**                 | 1.000                                                       |
| **Format**                | `.otf` (OpenType CFF) & `.ttf` (TrueType)                   |
| **Units Per Em (UPM)**    | 1000                                                        |
| **Ascender / Descender**  | 800 / -200                                                  |
| **Cap Height / X-Height** | 740 / 500                                                   |
| **Total Glyph**           | 96 glyph                                                    |
| **Teknologi**             | Python 3, NumPy, Scikit-Image, Shapely, FontTools (`cu2qu`) |

---

## Pratinjau Karakter & Penggunaan

### Huruf Kapital (`A–Z`)

![Huruf Kapital](previews/1_huruf_kapital_AZ.png)

### Huruf Kecil (`a–z`)

![Huruf Kecil](previews/2_huruf_kecil_az.png)

### Angka (`0–9`) & Simbol

|           Angka (`0–9`)           |            Simbol & Tanda Baca             |
| :-------------------------------: | :----------------------------------------: |
| ![Angka](previews/3_angka_09.png) | ![Simbol](previews/4_simbol_tandabaca.png) |

### Contoh Poster & Uji Skala Tipografi

|                Poster / Headline                 |                Uji Skala & Pangram                 |
| :----------------------------------------------: | :------------------------------------------------: |
| ![Poster](previews/6_contoh_poster_headline.png) | ![Pangram](previews/7_skala_tipografi_pangram.png) |

---

## Struktur Repositori

```text
fluida-display/
├── generate_fluida_display.py       # Skrip generator prosedural 96 glyph (.otf & .ttf)
├── requirements.txt                 # Daftar dependensi Python
├── README.md                        # Dokumentasi repositori
├── fonts/
│   ├── FluidaDisplay-Regular.otf    # Berkas font OpenType siap instal
│   └── FluidaDisplay-Regular.ttf    # Berkas font TrueType siap instal
└── previews/                        # Dokumentasi spesimen & contoh penggunaan font
```

---

## Cara Menggunakan

### 1. Instalasi Langsung (Tanpa Menjalankan Kode)

Unduh berkas `FluidaDisplay-Regular.otf` atau `FluidaDisplay-Regular.ttf` dari folder `fonts/`, lalu klik kanan $\rightarrow$ **Install** (Windows) atau klik dua kali $\rightarrow$ **Install Font** (macOS).

### 2. Generate Ulang dari Kode Sumber (Python)

Pastikan Python 3.9+ sudah terpasang, lalu jalankan perintah berikut di terminal:

```bash
# 1. Clone repositori
git clone [https://github.com/farisjihadihanif/fluida-display.git](https://github.com/farisjihadihanif/fluida-display.git)
cd fluida-display

# 2. Instal dependensi
pip install -r requirements.txt

# 3. Jalankan skrip generator font
python generate_fluida_display.py

Setelah selesai, skrip akan menghasilkan `FluidaDisplay-Regular.otf` dan `FluidaDisplay-Regular.ttf` di direktori aktif.

# 4. Buka font untuk membuka versi otf dan install font
start .\FluidaDisplay-Regular.otf

# 5. Buka font untuk membuka versi otf dan install font
start .\FluidaDisplay-Regular.ttf
```

---

## Penulis

- **Nama:** Faris Jihadi Hanif Lubis
- **NIM:** 23106050031
- **Mata Kuliah:** Multimedia, Animasi, dan Visualisasi (MAV)
- **Dosen Pengampu:** Dr. Ir. Aulia Faqih Rifa'i, M.Kom.
- **Institusi:** Program Studi Informatika, UIN Sunan Kalijaga Yogyakarta
