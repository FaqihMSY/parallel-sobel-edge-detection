# Parallelization Report — Sobel Edge Detection with OpenMPI

## Team Information
- **Team ID: onezerone**  
- **Class: K01**  

### Members
| Name      | Student ID |
|-----------|------------|
| Najwa Kahani Fatima    | 13523043        |
| Faqih M. Syuhada    | 13523057        |
| Nayla Zahira    | 13523079        |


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
Penugasan Tugas Kecil 1 ini bertujuan untuk meningkatkan efisiensi komputasi pemrosesan gambar dengan menerapkan paralelisasi pada algoritma Sobel Edge Detection. Algoritma Sobel berfungsi untuk mendeteksi tepi (batas objek) dalam suatu citra digital dengan menghitung estimasi gradien intensitas piksel. OpenMPI digunakan untuk mencapai paralelisasi dengan membagi beban kerja _edge detection_ di antara beberapa prosesor atau node. Dengan melakukan partisi pada tugas komputasi yang cukup besar menjadi subtugas yang lebih kecil yang dikerjakan secara bersamaan, diharapkan waktu eksekusi dapat dikurangi secara signifikan dibandingkan dengan implementasi sekuensial (serial) yang memproses semua piksel secara berurutan.

## 2. Theory: Parallelizable Operations
Langkah **perhitungan sobel per piksel** dapat dilakukan secara paralel dengan alasan sebagai berikut:
   - Data yang independen: Perhitungan gradien Sobel untuk satu piksel hanya bergantung pada nilai intensitas piksel tetangga dalam kernel 3×3. Perhitungan untuk satu piksel tidak bergantung pada hasil perhitungan piksel lain yang tidak berdekatan.
   - Dekomposisi domain: Kode sudah mengimplementasikan teknik dekomposisi domain di mana gambar dibagi berdasarkan baris. Setiap proses menerima baris-baris sendiri, dan setiap proses kemudian dapat menjalankan perhitungan Sobel pada baris pikselnya secara independen dan simultan tanpa harus menunggu proses lain.
   - Beban kerja yang berat: Operasi ini adalah bagian yang paling intensif secara komputasi dalam program, sehingga menjadi kandidat utama untuk percepatan melalui komputasi paralel.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Pekerjaan dibagi secara **row-wise distributio**n, yaitu setiap proses MPI memproses sejumlah baris tertentu dari gambar. Proses dengan rank 0 membaca seluruh gambar, lalu membagi data menjadi beberapa potongan horizontal (strip) sesuai jumlah proses. Setiap proses menerima bagian citra yang ukurannya hampir sama, termasuk satu baris tambahan di atas dan bawah (ghost row) untuk menghitung tepi di perbatasan.

Pengujian dilakukan dengan beberapa jumlah proses, mulai dari 2 hingga 8 proses pada dua VM berbeda, untuk melihat pengaruh pembagian beban dan komunikasi antar node terhadap kinerja. Test case birds.jpg menggunakan mode 0, fish.jpg menggunakan mode 1, dan lion.jpg menggunakan mode 2 dengan jumlah bins sebanyak 4 (3 threshold).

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
// Parallel version with MPI (row distribution example)
int rows_per_proc = img.h / size;
int remaining = img.h % size;
int offset = 0;
        for (int i = 1; i < size; i++) {
            int send_rows = rows_per_proc + (i <= remaining ? 1 : 0);
            MPI_Send(&width, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
            MPI_Send(&send_rows, 1, MPI_INT, i, 1, MPI_COMM_WORLD);
            MPI_Send(&img.p[offset * width], send_rows * width, MPI_UNSIGNED_CHAR, i, 2, MPI_COMM_WORLD);
            offset += send_rows;
        }
```
## 4. Results and Evaluation

### 4.1 Correctness
Komputasi versi paralel menghasilkan citra keluaran yang sama dengan versi serial. Hal ini karena algoritma Sobel yang digunakan identik, hanya cara pembagian dan pemrosesannya yang berbeda. Setiap proses MPI mengolah bagian citra masing-masing, kemudian hasilnya digabungkan kembali oleh proses utama tanpa mengubah nilai piksel. Sebagai contoh, citra input berupa gambar gambar-gambar di bawah ini identik pada kedua versi. Perbedaannya hanya pada waktu eksekusi dimana versi paralel memproses lebih cepat pada citra berukuran besar karena komputasi dibagi ke beberapa proses secara bersamaan.

Example:

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/birds.jpg) | ![serial](../serial/birds0.jpg) | ![parallel](birds0c8.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/fish1.jpg) | ![parallel](fish1c8.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/lion4.jpg) | ![parallel](lion4c8.jpg)  |


### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg  | 76              | 9                     | 14               | 99              |
| fish.jpg   | 223             | 418                   | 123              | 764             |
| lion.jpg   | 49              | 41                    | 43               | 133             |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           | 163              | 8                    | 3               | 174                |
| birds.jpg | 4           | 8                | 0                     | 1                 | 9                |
| birds.jpg | 8           | 11                | 0                     | 2                 | 13                |
| fish.jpg | 2           | 99               | 928                  | 81               | 1108            |
| fish.jpg | 4           | 93                | 12                      | 17                 | 122                |
| fish.jpg | 8           | 121                | 7                      |  27                | 155                |
| lion.jpg | 2           | 14              | 246                   | 9                | 269             |
| lion.jpg | 4           |  8               |  6                     |  5                | 19                |
| lion.jpg | 8           | 9                |  4                     | 4                 |  17               |



### 4.3 Speedup and Efficiency
Perhitungan dilakukan menggunakan total time agar dapat mempertimbangkan overhead waktu komunikasi antar VM.
| Image Name | Core Number | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           | 99             | 174                  | 0.57             | 29%               |
| birds.jpg | 4           | 99               | 9                     | 11.00                 | 275%               |
| birds.jpg | 8           | 99                | 13                     | 7.62                 | 95%                |
| fish.jpg | 2           | 764              | 1108                 | 0.69         | 34%            |
| fish.jpg | 4           | 764               | 122                     | 6.26                 | 157%                |
| fish.jpg | 8           | 764                | 155                     |  4.93            | 62%                |
| lion.jpg | 2           | 133             | 269                | 0.49                | 25%         |
| lion.jpg | 4           | 133              |  19                     |  7.00                | 175%                |
| lion.jpg | 8           | 133              |  17                    | 7.82            |  98%         |


## 5. Discussion
Pendekatan paralelisasi dengan pembagian kerja secara row-wise berjalan dengan baik karena setiap proses MPI mendapat bagian citra yang relatif seimbang untuk diproses. Komunikasi antar proses juga efisien karena hanya melibatkan pertukaran data kecil berupa _ghost row_ di batas antar potongan citra. Selain itu, penggunaan MPI_Sendrecv membantu mencegah deadlock saat bertukar data, dan hasil akhirnya dapat digabung kembali tanpa kehilangan informasi tepi citra. Pendekatan ini memberikan performansi yang baik terutama pada citra berukuran besar. <br>

Tantangan utama dalam implementasi kode terletak pada pembagian data dan komunikasi antar proses. Diperlukan perhitungan yang tepat untuk menentukan jumlah baris yang dikirim ke setiap proses, termasuk pengelolaan _ghost row_ agar hasil tepi di perbatasan tetap akurat. Selain itu, pengaturan sinkronisasi agar semua proses selesai memproses sebelum hasil digabung juga penting. Tantangan tambahan juga dihadapi saat menjalankan program pada beberapa VM, terutama dalam konfigurasi IP, SSH tanpa password, dan penyamaan lingkungan MPI di setiap VM. <br>

Terdapat overhead komunikasi dan sinkronisasi antar proses, terutama saat ukuran gambar kecil atau jumlah proses terlalu banyak. Overhead ini berasal dari pengiriman data, pertukaran _ghost row_, serta waktu inisialisasi MPI di beberapa node. Sehingga memberikan dampak untuk citra kecil versi paralel bisa lebih lambat dari versi serial. Namun, pada citra berukuran besar, beban komputasi yang tinggi membuat overhead tersebut menjadi relatif kecil sehingga paralelisasi tetap memberikan percepatan _performance_ program.

## 6. Conclusion
Paralisasi terbukti cukup efektif dalam meningkatkan kinerja program, terutama pada gambar berukuran besar yang membutuhkan banyak komputasi. Dengan membagi beban kerja ke beberapa proses, waktu eksekusi berkurang secara signifikan dibanding versi serial. Namun, terdapat _trade-off_ antara kecepatan komputasi dan _communication overhead_, yaitu semakin banyak proses yang digunakan, semakin besar pula biaya komunikasi dan sinkronisasi antar proses. Pada gambar berukuran kecil, overhead ini dapat mengimbangi keuntungan paralelisasi, tetapi pada gambar berukuran besar, peningkatan kecepatan tetap terasa dan efisiensi paralel mencapai hasil yang baik.

## 7. Additional Notes (Optional)
Untuk pengembangan lebih lanjut, program dapat ditingkatkan menggunakan pendekatan hybrid menggunakan MPI + OpenMP agar setiap proses MPI juga memanfaatkan paralelisasi multithreading di dalam node (VM), sehingga _resource_ CPU dapat digunakan lebih efisien. Berdasarkan observasi, citra berukuran kecil tidak menunjukkan peningkatan kinerja yang signifikan karena overhead komunikasi lebih besar dibanding beban komputasi, sedangkan citra besar memberikan percepatan yang jelas. Selain itu, optimisasi dapat dilakukan dengan mengurangi frekuensi pertukaran _ghost row_, menggunakan teknik non-blocking communication seperti MPI_Isend dan MPI_Irecv, serta menerapkan read dan write file secara paralel untuk mengurangi bottleneck pada proses I/O.

## 8. References
- OPEN MPI Documentation: https://www.open-mpi.org/doc/

## 9. How to Run
1. Clone Repository
   ```bash
      git clone https://github.com/labsister22/tugas-kecil-if3130-sistem-paralel-dan-terdistribusi-onezerone.git
   ```
2. Install dependencies pada Master VM lalu lakukan cloning ke 3 Worker VM lainnya.
   ```bash
      su -
      apt update
      apt install openssh-server -y
      systemctl status ssh
      apt install openmpi-bin openmpi-common libopenmpi-dev
      apt install libopencv-dev
      apt install g++ build-essential
   ```
3. Generate ssh key pada master VM
   Pastikan setiap VM memiliki ip dan hostname yang berbeda. Gunakan host-only adapter pada network settings.
   ```bash
      ssh-keygen -t rsa -b 4096
      ssh-copy-id {username}@{ip-worker1}
      ssh-copy-id {username}@{ip-worker2}
      ssh-copy-id {username}@{ip-worker3}
   ```
5. Konfigurasi hostfile pada master VM
   sesuaikan ip dan slots sesuai kebutuhan
   ```bash
      nano hostfile
      192.168.56.101 slots=2
      192.168.56.102 slots=2
      192.168.56.103 slots=2
      192.168.56.104 slots=2
   ```
6. Kirimkan file mpi.cpp dan input images ke master VM
   ```bash
      scp mpi.cpp {username}@{ip-masterVM}:/home/{username}/
      scp birds.jpg {username}@{ip-masterVM}:/home/{username}/
      scp fish.jpg {username}@{ip-masterVM}:/home/{username}/
      scp lion.jpg {username}@{ip-masterVM}:/home/{username}/
   ```
7. Kompilasi file mpi.cpp menjadi file binary pada master VM kemudian kirimkan file binary beserta input images pada seluruh worker VM
   ```bash
      mpic++ mpi.cpp -o mpi `pkg-config --cflags --libs opencv4`
      scp mpi {username}@{ip-worker-tujuan}:/home/{username}/
      scp birds.jpg {username}@{ip-worker-tujuan}:/home/{username}/
      scp fish.jpg {username}@{ip-worker-tujuan}:/home/{username}/
      scp lion.jpg {username}@{ip-worker-tujuan}:/home/{username}/
   ```
8. Jalankan program
   ```bash
      mpirun --hostfile hostfile ./mpi 0 birds.jpg output1.jpg > output1.txt
      mpirun --hostfile hostfile ./mpi 1 fish.jpg output2.jpg > output2.txt
      mpirun --hostfile hostfile ./mpi 4 lion.jpg output3.jpg > output3.txt
   ```
9. Untuk menganalisis output.txt, gunakan perintah:
   ```bash
      cat output1.txt
      cat output2.txt
      cat output3.txt
   ```
10. Untuk menganalisis output image, buka Command Prompt lalu jalankan:
    ```bash
      scp {username}@{ip-masterVM}:/home/{username}/output1.jpg C:\Users\USER\Pictures\
      scp {username}@{ip-masterVM}:/home/{username}/output2.jpg C:\Users\USER\Pictures\
      scp {username}@{ip-masterVM}:/home/{username}/output3.jpg C:\Users\USER\Pictures\

      //sesuaikan output path
    ```
