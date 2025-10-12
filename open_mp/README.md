# Parallelization Report — Sobel Edge Detection with OpenMP

## Team Information
- **Team ID: onezerone**  
- **Class: K01**  

### Members
| Name                   | Student ID      |
|------------------------|-----------------|
| Najwa Kahani Fatima    | 13523043        |
| Faqih M. Syuhada       | 13523057        |
| Nayla Zahira           | 13523079        |



## List of Contents
1. [Introduction](#1-introduction)  
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)  
3. [Code Changes and Implementation](#3-code-changes-and-implementation)  
4. [Results and Evaluation](#4-results-and-evaluation)  
   - [Correctness](#41-correctness)  
   - [Performance Comparison](#42-performance-comparison)  
   - [Speedup and Efficiency](#43-speedup-and-efficiency)  
5. [Discussion](#5-discussion)  
6. [Conclusion](#6-conclusion)  
7. [Additional Notes (Optional)](#7-additional-notes-optional)  
8. [References](#8-references)  
9. [How to Run](#9-how-to-run)  



## 1. Introduction
Penugasan Tugas Kecil 2 ini bertujuan untuk meningkatkan efisiensi komputasi dalam pemrosesan gambar digital dengan menerapkan paralelisasi berbasis OpenMP pada algoritma Sobel Edge Detection. Algoritma Sobel digunakan untuk mendeteksi tepi (edge) dalam gambar dengan menghitung estimasi gradien intensitas piksel pada arah horizontal dan vertikal.
Perhitungan ini memerlukan operasi konvolusi pada setiap piksel yang relatif mahal secara komputasi bila dijalankan secara sekuensial. Dengan memanfaatkan OpenMP, tugas komputasi Sobel dapat diparalelkan menggunakan shared memory model, di mana beberapa thread bekerja secara bersamaan dalam satu ruang memori. Setiap thread memproses sebagian baris gambar (domain decomposition), sehingga keseluruhan waktu eksekusi dapat berkurang signifikan dibandingkan implementasi serial yang memproses seluruh piksel secara berurutan.



## 2. Theory: Parallelizable Operations
Langkah paralelisasi dilakukan pada fungsi sobel() menggunakan OpenMP pragma directives, dengan tujuan agar setiap iterasi per baris gambar diproses secara paralel. Prinsip dasar paralelisasi dalam program ini meliputi:
- Data yang independen: Perhitungan gradien Sobel untuk satu piksel hanya bergantung pada nilai intensitas piksel tetangga dalam kernel 3×3. Sehingga, perhitungan untuk satu piksel tidak bergantung pada hasil perhitungan piksel lain yang tidak berdekatan.
- Dekomposisi Domain: Pendekatan paralelisasi dilakukan dengan mengimplementasikan teknik dekomposisi domain di mana gambar dibagi berdasarkan baris. Setiap thread memproses piksel dalam barisnya sendiri secara independen dan simultan.
- Load Balancing and Scheduling: Kode paralellisasi memastikan distribusi beban kerja yang merata antar-thread dengan menggunakan schedule(static). Hal ini dilakukan karena setiap piksel memerlukan waktu komputasi yang hampir sama.
- Shared Memory: OpenMP menggunakan shared memory parallelism, di mana seluruh thread berbagi data yang sama tanpa perlu mekanisme pengiriman pesan. Hal ini sangat efisien untuk komputasi pixel-wise seperti Sobel karena akses memori yang cepat dan overhead komunikasi yang minimal.


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Pendekatan paralelisasi dilakukan dengan membagi domain gambar berdasarkan baris piksel (rows) sehingga masing-masing thread menangani subset baris yang berbeda. Dengan shared memory model, seluruh thread membaca data dari gambar input yang sama dan menuliskan hasilnya ke buffer keluaran yang sama dengan indeks yang berbeda untuk tiap piksel sehingga tidak terjadi konflik data (race condition).

### 3.2 Code Modifications
Berikut adalah perubahan utama pada kode untuk menjalankan komputasi paralel pada program ini

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
diubah menjadi
``` cpp
// Parallel version with OpenMP (row distribution)
#pragma omp parallel for collapse(2) schedule(static)
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```

## 4. Results and Evaluation

### 4.1 Correctness
Komputasi versi paralel menghasilkan gambar keluaran yang sama dengan versi serial. Hal ini karena algoritma Sobel yang digunakan identik, hanya cara pembagian dan pemrosesannya yang berbeda. Dalam versi paralel, setiap thread menghitung gradien untuk subset baris piksel secara mandiri menggunakan model shared memory, kemudian seluruh hasil ditulis langsung ke buffer keluaran bersama tanpa mengubah nilai piksel dari thread lain. Dengan demikian, tidak terdapat perbedaan hasil antara versi serial dan versi paralel. Perbedaannya hanya terletak pada waktu eksekusi, di mana versi paralel memproses gambar berukuran besar dengan jauh lebih cepat karena beban kerja dibagi secara simultan antar-thread. Sebagai contoh, hasil pengujian berikut menunjukkan bahwa gambar keluaran versi serial dan OpenMP parallel menghasilkan output yang identik.

Example:

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/birds.jpg) | ![serial](../serial/test1.jpg) | ![parallel](test1.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/test2.jpg) | ![parallel](test2.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/test3.jpg) | ![parallel](test3.jpg)  |


### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg  | 76              | 9                     | 14               | 99              |
| fish.jpg   | 223             | 418                   | 123              | 764             |
| lion.jpg   | 49              | 41                    | 43               | 133             |

#### Parallel Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg  | 20              | 1                     | 24               | 45              |
| fish.jpg   | 165             | 153                   | 93               | 411             |
| lion.jpg   | 22              | 47                    | 50               | 119             |


### 4.3 Speedup and Efficiency
Perhitungan dilakukan menggunakan total time agar dapat mempertimbangkan overhead waktu insialisasi thread OpenMP.
| Image Name | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
|------------|-----------------|---------------------|---------|------------|
| birds.jpg  | 99              | 45                  | 2.2     | 27.5       |
| fish.jpg   | 764             | 411                 | 1.86    | 23.25%     |
| lion.jpg   | 133             | 119                 | 1.12    | 14%        |


## 5. Discussion
Pendekatan paralelisasi dengan OpenMP menggunakan pembagian kerja secara row-wise berjalan dengan baik karena setiap thread menangani bagian baris gambar yang relatif seimbang untuk diproses. Penambahan klausa collapse(2) pada pragma directive berhasil meningkatkan efisiensi dengan menggabungkan dua loop bersarang menjadi satu ruang iterasi yang lebih besar sehingga menghasilkan load balancing yang lebih optimal. Pemilihan skema schedule(static) juga terbukti efisien, sebab setiap piksel memiliki beban komputasi yang hampir identik. Dengan model shared memory, seluruh thread dapat mengakses gambar input secara langsung tanpa adanya overhead komunikasi seperti pada MPI.

Tantangan utama dalam implementasi kode terletak pada penentuan strategi pembagian beban kerja yang optimal. #pragma omp parallel for hanya melakukan paralelisasi loop terluar (iterasi baris), sehingga untuk gambar dengan jumlah baris yang sedikit, tidak semua thread dapat dimanfaatkan secara maksimal. Selain itu, pemilihan strategi penjadwalan juga penting. Pada gambar dengan distribusi intensitas yang lebih kompleks, pendekatan penjadwalan dinamis dapat memberikan load balancing yang lebih baik dibandingkan statik.

Terdapat overhead dari inisialisasi thread dan manajemen runtime OpenMP, terutama saat jumlah thread yang digunakan melebihi jumlah baris gambar yang diparalelkan. Sehingga pada citra berukuran kecil, versi paralel dapat berjalan lebih lambat dibandingkan versi serial karena biaya overhead tidak sebanding dengan total beban komputasi. Namun, pada citra berukuran besar, beban komputasi yang tinggi membuat overhead tersebut menjadi relatif kecil sehingga paralelisasi tetap memberikan percepatan kinerja (performance speedup) yang signifikan terhadap program.


## 6. Conclusion
Implementasi paralelisasi Sobel Edge Detection menggunakan OpenMP terbukti efektif dalam meningkatkan kinerja pemrosesan gambar. Dengan membagi beban kerja ke beberapa thread, waktu eksekusi berkurang secara signifikan dibandingkan versi serial. Walaupun terdapat sedikit overhead akibat inisialisasi thread OpenMP, peningkatan kecepatan komputasi secara keseluruhan tetap jauh lebih besar dibandingkan biaya overhead tersebut. Secara keseluruhan, hasil eksperimen menunjukkan bahwa paralelisasi berbasis OpenMP berhasil mempertahankan correctness (hasil keluaran identik dengan versi serial) dan memberikan efisiensi waktu komputasi yang signifikan.


## 7. Additional Notes (Optional)
Untuk pengembangan lebih lanjut, program dapat ditingkatkan dengan beberapa pendekatan optimasi, antara lain:
- Kombinasi paralelisasi antar-node menggunakan OpenMPI dan intra-node menggunakan OpenMP dapat digunakan untuk skala komputasi yang lebih besar. Dengan ini, setiap proses MPI dapat memanfaatkan multithreading OpenMP di dalam node sehingga resource CPU dapat digunakan lebih efisien
- Penggunaan struktur data cache-friendly dapat meningkatkan efisiensi cache CPU, terutama untuk citra besar 
- Pada gambar dengan intensitas piksel yang sangat bervariasi, penggunaan schedule(dynamic) dapat menjadi opsi untuk mengoptimalkan load balancing


## 8. References
- An Overview of OpenMP – Ruud van der Pas – Sun Microsystems: https://www.openmp.org/wp-content/uploads/ntu-vanderpas.pdf

## 9. How to Run
1. Clone Repository
   ```bash
      git clone https://github.com/labsister22/tugas-kecil-if3130-sistem-paralel-dan-terdistribusi-onezerone.git
   ```
2. Install dependencies.
   ```bash
      sudo apt update
      sudo apt install libopencv-dev
   ```
3. Kompilasi file mpi.cpp menjadi file binary
   ```bash
      g++ open_mp/mp.cpp --openmp -o mp `pkg-config --cflags --libs opencv4`
   ```
4. Jalankan program
   ```bash
      ./mp 0 test_cases/birds.jpg open_mp/test1.jpg > open_mp/test1.txt
      ./mp 1 test_cases/fish.jpg open_mp/test2.jpg > open_mp/test2.txt
      ./mp 4 test_cases/lion.jpg open_mp/test3.jpg > open_mp/test3.txt
   ```
