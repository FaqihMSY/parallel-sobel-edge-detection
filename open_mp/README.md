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
| ![input](../test_cases/birds.jpg) | ![serial](../serial/birds0.jpg) | ![parallel](birds0t2.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/fish1.jpg) | ![parallel](fish1t4.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/lion4.jpg) | ![parallel](lion4t4.jpg)  |


### 4.2 Performance Comparison

#### Serial Version
| Image Name | Mode | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg  | 0    | 34              | 3                     | 14               | 51              |
| birds.jpg  | 1    | 12              | 8                     | 9                | 29              |
| birds.jpg  | n    | 8               | 20                    | 8                | 36              |
| fish.jpg   | 0    | 176             | 427                   | 211              | 814             |
| fish.jpg   | 1    | 223             | 418                   | 123              | 764             |
| fish.jpg   | n    | 213             | 1265                  | 170              | 1639            |
| lion.jpg   | 0    | 81              | 39                    | 44               | 164             |
| lion.jpg   | 1    | 18              | 55                    | 28               | 101             |
| lion.jpg   | n    | 39              | 127                   | 49               | 215             |

#### Parallel Version
| Image Name | Mode | Number of Threads | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|------|-------------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg  | 0    | 2                 | 10              | 2                     | 8                | 20              |
| birds.jpg  | 0    | 4                 | 16              | 1                     | 5                | 22              |
| birds.jpg  | 0    | 8                 | 12              | 2                     | 12               | 26              |
| birds.jpg  | 1    | 2                 | 15              | 2                     | 10               | 27              |
| birds.jpg  | 1    | 4                 | 16              | 2                     | 6                | 24              |
| birds.jpg  | 1    | 8                 | 13              | 3                     | 14               | 30              |
| birds.jpg  | n    | 2                 | 14              | 6                     | 12               | 32              |
| birds.jpg  | n    | 4                 | 10              | 3                     | 13               | 26              |
| birds.jpg  | n    | 8                 | 16              | 3                     | 16               | 35              |
| fish.jpg   | 0    | 2                 | 148             | 256                   | 268              | 672             |
| fish.jpg   | 0    | 4                 | 156             | 186                   | 220              | 562             |
| fish.jpg   | 0    | 8                 | 147             | 150                   | 239              | 536             |
| fish.jpg   | 1    | 2                 | 175             | 290                   | 86               | 551             |
| fish.jpg   | 1    | 4                 | 160             | 183                   | 86               | 429             |
| fish.jpg   | 1    | 8                 | 154             | 169                   | 88               | 411             |
| fish.jpg   | n    | 2                 | 152             | 704                   | 153              | 1009            |
| fish.jpg   | n    | 4                 | 150             | 499                   | 161              | 810             |
| fish.jpg   | n    | 8                 | 158             | 484                   | 221              | 863             |
| lion.jpg   | 0    | 2                 | 73              | 29                    | 36               | 138             |
| lion.jpg   | 0    | 4                 | 20              | 16                    | 44               | 80              |
| lion.jpg   | 0    | 8                 | 18              | 27                    | 60               | 105             |
| lion.jpg   | 1    | 2                 | 13              | 23                    | 32               | 68              |
| lion.jpg   | 1    | 4                 | 20              | 24                    | 47               | 91              |
| lion.jpg   | 1    | 8                 | 19              | 28                    | 48               | 95              |
| lion.jpg   | n    | 2                 | 25              | 67                    | 111              | 203             |
| lion.jpg   | n    | 4                 | 17              | 51                    | 43               | 111             |
| lion.jpg   | n    | 8                 | 86              | 65                    | 48               | 199             |


### 4.3 Speedup and Efficiency
Perhitungan dilakukan menggunakan total time agar dapat mempertimbangkan overhead waktu insialisasi thread OpenMP.
| Image Name | Mode | Number of Threads | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
|------------|------|-------------------|-----------------|---------------------|---------|------------|
| birds.jpg  | 0    | 2                 | 51              | 20                  | 2.55    | 127.5%     |
| birds.jpg  | 0    | 4                 | 51              | 22                  | 2.32    | 58%        |
| birds.jpg  | 0    | 8                 | 51              | 26                  | 1.96    | 24.5%      |
| birds.jpg  | 1    | 2                 | 29              | 27                  | 1.07    | 53.5%      |
| birds.jpg  | 1    | 4                 | 29              | 24                  | 1.21    | 30.3%      |
| birds.jpg  | 1    | 8                 | 29              | 30                  | 0.97    | 12.1%      |
| birds.jpg  | n    | 2                 | 36              | 32                  | 1.13    | 56.5%      |
| birds.jpg  | n    | 4                 | 36              | 26                  | 1.38    | 34.5%      |
| birds.jpg  | n    | 8                 | 36              | 35                  | 1.03    | 12.9%      |
| fish.jpg   | 0    | 2                 | 814             | 672                 | 1.21    | 60.5%      |
| fish.jpg   | 0    | 4                 | 814             | 562                 | 1.45    | 36.3%      |
| fish.jpg   | 0    | 8                 | 814             | 536                 | 1.52    | 19%        |
| fish.jpg   | 1    | 2                 | 764             | 551                 | 1.39    | 69.5%      |
| fish.jpg   | 1    | 4                 | 764             | 429                 | 1.78    | 44.5%      |
| fish.jpg   | 1    | 8                 | 764             | 411                 | 1.86    | 23.3%      |
| fish.jpg   | n    | 2                 | 1639            | 1009                | 1.62    | 81%        |
| fish.jpg   | n    | 4                 | 1639            | 810                 | 2.02    | 50.5%      |
| fish.jpg   | n    | 8                 | 1639            | 863                 | 1.90    | 23.8%      |
| lion.jpg   | 0    | 2                 | 164             | 138                 | 1.19    | 59.5%      |
| lion.jpg   | 0    | 4                 | 164             | 80                  | 2.05    | 51.3%      |
| lion.jpg   | 0    | 8                 | 164             | 105                 | 1.56    | 19.5%      |
| lion.jpg   | 1    | 2                 | 101             | 68                  | 1.49    | 74.5%      |
| lion.jpg   | 1    | 4                 | 101             | 91                  | 1.11    | 27.8%      |
| lion.jpg   | 1    | 8                 | 101             | 95                  | 1.06    | 13.3%      |
| lion.jpg   | n    | 2                 | 215             | 203                 | 1.06    | 53%        |
| lion.jpg   | n    | 4                 | 215             | 111                 | 1.94    | 48.5%      |
| lion.jpg   | n    | 8                 | 215             | 199                 | 1.97    | 24.6%      |


## 5. Discussion
Pendekatan paralelisasi dengan OpenMP menggunakan pembagian kerja secara row-wise berjalan dengan baik karena setiap thread menangani bagian baris gambar yang relatif seimbang untuk diproses. Penambahan klausa collapse(2) pada pragma directive berhasil meningkatkan efisiensi dengan menggabungkan dua loop bersarang menjadi satu ruang iterasi yang lebih besar sehingga menghasilkan load balancing yang lebih optimal. Pemilihan skema schedule(static) juga terbukti efisien, sebab setiap piksel memiliki beban komputasi yang hampir identik. Dengan model shared memory, seluruh thread dapat mengakses gambar input secara langsung tanpa adanya overhead komunikasi seperti pada MPI.

Hasil pengujian menunjukkan bahwa efektivitas paralelisasi sangat bergantung pada ukuran citra dan jumlah thread. Pada citra berukuran kecil seperti birds.jpg, overhead inisialisasi thread OpenMP sangat berpengaruh. Hal ini terlihat pada efisiensi yang menurun seiring peningkatan jumlah thread. Pada mode 0 dengan 2 thread, speedup mencapai 2.55× (127.5%), tetapi pada saat menggunakan 8 thread hal ini menurun menjadi 1.96× (24.5%). Ini menunjukkan bahwa ketika workload terlalu kecil, biaya inisialisasi dan manajemen thread lebih besar dari manfaat paralelisasi. Hal ini berlaku sebaliknya pada citra berukuran sedang hingga besar seperti fish.jpg dan lion.jpg. Pada fish.jpg dan lion.jpg, efisiensi tertinggi diraih pada saat penggunaan 4 thread, yaitu dengan hasil speedup 2.02× (50.5%) dan 2.05× (51.3%). Pada kasus ini, beban komputasi yang lebih besar membuat overhead inisialisasi thread menjadi relatif kecil sehingga paralelisasi memberikan peningkatan kinerja yang signifikan.

Tantangan utama dalam implementasi kode terletak pada penentuan strategi pembagian beban kerja yang optimal. #pragma omp parallel for hanya melakukan paralelisasi loop terluar (iterasi baris), sehingga untuk gambar dengan jumlah baris yang sedikit, tidak semua thread dapat dimanfaatkan secara maksimal. Selain itu, pemilihan strategi penjadwalan juga penting. Pada gambar dengan distribusi intensitas yang lebih kompleks, pendekatan penjadwalan dinamis dapat memberikan load balancing yang lebih baik dibandingkan statik.

Terdapat overhead dari inisialisasi thread dan manajemen runtime OpenMP, terutama saat jumlah thread yang digunakan melebihi jumlah baris gambar yang diparalelkan. Sehingga pada citra berukuran kecil, versi paralel dapat berjalan lebih lambat dibandingkan versi serial karena biaya overhead tidak sebanding dengan total beban komputasi. Namun, pada citra berukuran besar, beban komputasi yang tinggi membuat overhead tersebut menjadi relatif kecil sehingga paralelisasi tetap memberikan percepatan kinerja (performance speedup) yang signifikan terhadap program.


## 6. Conclusion
Berdasarkan hasil pengujian terhadap tiga dataset (birds.jpg, fish.jpg, dan lion.jpg), implementasi paralelisasi Sobel Edge Detection menggunakan OpenMP terbukti efektif dalam meningkatkan kinerja pemrosesan gambar dengan hasil yang identik, terutama pada gambar berukuran besar. Pada gambar berukuran besar, paralelisasi memberikan peningkatan performa yang signifikan, terlihat pada citra fish.jpg, di mana waktu eksekusi berkurang dari 1639 ms menjadi 810 ms dengan penggunaan 4 thread (speedup 2.02×, efisiensi 50.5%). Namun, pada citra kecil seperti birds.jpg, paralelisasi justru menunjukkan performa yang lebih rendah pada jumlah thread tinggi karena overhead manajemen thread yang melebihi beban komputasi aktual. Hal ini menunjukkan bahwa efektivitas paralelisasi sangat bergantung pada ukuran data dan jumlah thread yang digunakan. Meskipun demikian, secara keseluruhan terbukti bahwa OpenMP merupakan pendekatan yang efisien dan mudah diimplementasikan untuk mempercepat operasi pixel-wise seperti Sobel Edge Detection di lingkungan shared memory, selama pemilihan jumlah thread dilakukan secara proporsional terhadap ukuran data dan sumber daya sistem.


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
   ```cpp
      OMP_NUM_THREADS={jumlah thread} ./mp {mode} input.jpg output.jpg > output.txt

      // contoh:
      OMP_NUM_THREADS=2 ./mp 0 test_cases/birds.jpg open_mp/test1.jpg > open_mp/test1.txt
      OMP_NUM_THREADS=4 ./mp 1 test_cases/fish.jpg open_mp/test2.jpg > open_mp/test2.txt
      OMP_NUM_THREADS=8 ./mp 4 test_cases/lion.jpg open_mp/test3.jpg > open_mp/test3.txt
   ```
