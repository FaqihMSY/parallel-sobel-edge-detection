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
   - Dekomposisi domain: Kode sudah mengimplementasikan teknik dekomposisi domain di mana gambar dibagi secara <xxxx misal blok/baris>. Setiap proses menerima <blok/baris> sendiri, dan setiap proses kemudian dapat menjalankan perhitungan Sobel pada baris pikselnya secara independen dan simultan tanpa harus menunggu proses lain.
   - Beban kerja yang berat: Operasi ini adalah bagian yang paling intensif secara komputasi dalam program, sehingga menjadi kandidat utama untuk percepatan melalui komputasi paralel.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Describe how the workload is divided among MPI processes (e.g., row-wise distribution, block distribution). Mention how many processes you tested.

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
You may also include screenshots of modified sections and highlight the differences.


## 4. Results and Evaluation

### 4.1 Correctness
- Did the parallel version produce the same output image as the serial version?  
- Show example input and output images for both versions.  

Example:

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/birds.jpg) | ![serial](../serial/test1.jpg) | ![parallel](output1-1.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/test2.jpg) | ![parallel](output2-1.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/test3.jpg) | ![parallel](output3-1.jpg) |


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
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes  



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. Additional Notes (Optional)
- Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).  
- Observations for different input sizes (small vs large images).  
- Any optimizations beyond the basic parallelization.  



## 8. References
List any references you used (books, lecture notes, research papers, or online sources).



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
