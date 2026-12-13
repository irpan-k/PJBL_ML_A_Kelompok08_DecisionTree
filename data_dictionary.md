# Data Dictionary: Student Performance (student-por.csv)

Proyek PjBL Machine Learning, Kelompok 8 Kelas A: prediksi status kelulusan mata pelajaran Bahasa Portugis dengan Decision Tree.

## Sumber Kode dan Data

- Repositori proyek: https://github.com/irpan-k/PJBL_ML_A_Kelompok08_DecisionTree
- Dataset asli: Student Performance, UCI Machine Learning Repository, https://doi.org/10.24432/C5TG7T (CC BY 4.0)

## Sumber dan Lisensi

| Item | Keterangan |
| --- | --- |
| Dataset | Student Performance |
| Pembuat | Paulo Cortez (2008) |
| Sumber | UCI Machine Learning Repository, https://doi.org/10.24432/C5TG7T |
| Lisensi | CC BY 4.0 |
| Tanggal akses | 30 November 2026 (sesuaikan dengan tanggal akses sebenarnya) |
| Berkas yang dipakai | student-por.csv (mata pelajaran Bahasa Portugis), pemisah titik koma |
| Ukuran | 649 baris, 33 kolom asli |
| Kualitas data | Nilai kosong: 0; baris duplikat: 0 |
| Data pribadi | Tidak memuat identitas langsung siswa (tanpa nama atau nomor identitas) |

Deskripsi kolom diterjemahkan dari berkas student.txt bawaan dataset. Kolom nilai teramati dihitung dari student-por.csv.

## Fitur Prediktor (30 kolom)

Tipe numerik/ordinal tersimpan sebagai bilangan bulat. Pada notebook, 13 kolom bertipe angka dan 17 kolom bertipe teks (kategorikal).

| No | Kolom | Arti | Tipe | Nilai pada student-por.csv (jumlah siswa) |
| --- | --- | --- | --- | --- |
| 1 | school | Sekolah siswa: GP = Gabriel Pereira, MS = Mousinho da Silveira | Biner | GP (423), MS (226) |
| 2 | sex | Jenis kelamin: F = perempuan, M = laki-laki | Biner | F (383), M (266) |
| 3 | age | Usia siswa (tahun) | Numerik | 15 sampai 22 |
| 4 | address | Tipe tempat tinggal: U = perkotaan, R = pedesaan | Biner | U (452), R (197) |
| 5 | famsize | Ukuran keluarga: LE3 = 3 orang atau kurang, GT3 = lebih dari 3 orang | Biner | GT3 (457), LE3 (192) |
| 6 | Pstatus | Status tinggal orang tua: T = tinggal bersama, A = terpisah | Biner | T (569), A (80) |
| 7 | Medu | Pendidikan ibu: 0 = tidak ada, 1 = SD (kelas 4), 2 = kelas 5 sampai 9, 3 = menengah atas, 4 = pendidikan tinggi | Ordinal | 0 sampai 4 |
| 8 | Fedu | Pendidikan ayah (skala sama dengan Medu) | Ordinal | 0 sampai 4 |
| 9 | Mjob | Pekerjaan ibu: teacher, health (bidang kesehatan), services (pelayanan sipil, mis. administrasi atau polisi), at_home, other | Nominal | other (258), services (136), at_home (135), teacher (72), health (48) |
| 10 | Fjob | Pekerjaan ayah (kategori sama dengan Mjob) | Nominal | other (367), services (181), at_home (42), teacher (36), health (23) |
| 11 | reason | Alasan memilih sekolah: home (dekat rumah), reputation (reputasi), course (pilihan program), other | Nominal | course (285), home (149), reputation (143), other (72) |
| 12 | guardian | Wali siswa: mother, father, other | Nominal | mother (455), father (153), other (41) |
| 13 | traveltime | Waktu tempuh rumah ke sekolah: 1 = kurang dari 15 menit, 2 = 15 sampai 30 menit, 3 = 30 menit sampai 1 jam, 4 = lebih dari 1 jam | Ordinal | 1 sampai 4 |
| 14 | studytime | Waktu belajar per minggu: 1 = kurang dari 2 jam, 2 = 2 sampai 5 jam, 3 = 5 sampai 10 jam, 4 = lebih dari 10 jam | Ordinal | 1 sampai 4 |
| 15 | failures | Jumlah kegagalan kelas sebelumnya | Ordinal | 0 sampai 3 |
| 16 | schoolsup | Mendapat bimbingan belajar tambahan dari sekolah (yes/no) | Biner | no (581), yes (68) |
| 17 | famsup | Mendapat dukungan belajar dari keluarga (yes/no) | Biner | yes (398), no (251) |
| 18 | paid | Mengikuti les berbayar pada mata pelajaran terkait (yes/no) | Biner | no (610), yes (39) |
| 19 | activities | Mengikuti kegiatan ekstrakurikuler (yes/no) | Biner | no (334), yes (315) |
| 20 | nursery | Pernah mengikuti pendidikan prasekolah (yes/no) | Biner | yes (521), no (128) |
| 21 | higher | Ingin melanjutkan ke pendidikan tinggi (yes/no) | Biner | yes (580), no (69) |
| 22 | internet | Memiliki akses internet di rumah (yes/no) | Biner | yes (498), no (151) |
| 23 | romantic | Sedang menjalin hubungan romantis (yes/no) | Biner | no (410), yes (239) |
| 24 | famrel | Kualitas hubungan keluarga: 1 = sangat buruk sampai 5 = sangat baik | Ordinal | 1 sampai 5 |
| 25 | freetime | Waktu luang setelah sekolah: 1 = sangat sedikit sampai 5 = sangat banyak | Ordinal | 1 sampai 5 |
| 26 | goout | Frekuensi keluar bersama teman: 1 = sangat jarang sampai 5 = sangat sering | Ordinal | 1 sampai 5 |
| 27 | Dalc | Konsumsi alkohol pada hari kerja: 1 = sangat rendah sampai 5 = sangat tinggi | Ordinal | 1 sampai 5 |
| 28 | Walc | Konsumsi alkohol pada akhir pekan: 1 = sangat rendah sampai 5 = sangat tinggi | Ordinal | 1 sampai 5 |
| 29 | health | Kondisi kesehatan saat ini: 1 = sangat buruk sampai 5 = sangat baik | Ordinal | 1 sampai 5 |
| 30 | absences | Jumlah ketidakhadiran di sekolah | Numerik | 0 sampai 32 |

## Kolom Nilai dan Target

| Kolom | Arti | Peran dalam proyek | Nilai teramati |
| --- | --- | --- | --- |
| G1 | Nilai periode pertama (skala 0-20) | Tidak dipakai sebagai fitur | 0 sampai 19 |
| G2 | Nilai periode kedua (skala 0-20) | Tidak dipakai sebagai fitur | 0 sampai 19 |
| G3 | Nilai akhir (skala 0-20) | Dasar pembentukan target, tidak dipakai sebagai fitur | 0 sampai 19 |
| status_kelulusan | Kolom turunan buatan kelompok: 1 (Lulus) bila G3 >= 10, 0 (Tidak Lulus) bila G3 < 10 | Variabel target | Lulus 549 (84,59%), Tidak Lulus 100 (15,41%) |

Status kelulusan di sini berarti lulus pada mata pelajaran Bahasa Portugis berdasarkan ambang G3 >= 10. Dataset tidak memuat status kelulusan SMA secara keseluruhan.

## Catatan Perbedaan dengan student.txt

- **failures:** student.txt menulis "n jika 1 <= n < 3, selain itu 4", sedangkan pada berkas ini nilainya 0 sampai 3.
- **absences:** student.txt menulis rentang 0 sampai 93 (berlaku untuk kedua berkas); pada student-por.csv nilai maksimumnya 32.
- **Penomoran:** student.txt memberi nomor 31 pada G1 dan G2 sekaligus; tabel di atas tidak memakai nomor tersebut.
- **Siswa ganda:** student.txt menyebut 382 siswa tercatat di kedua berkas (matematika dan Portugis). Proyek ini hanya memakai berkas Portugis.

## Referensi

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
