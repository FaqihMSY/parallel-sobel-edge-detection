# Parallelization Report — Sobel Edge Detection with CUDA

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

- [Parallelization Report — Sobel Edge Detection with CUDA](#parallelization-report--sobel-edge-detection-with-cuda)
  - [Team Information](#team-information)
    - [Members](#members)
  - [List of Contents](#list-of-contents)
  - [1. Introduction](#1-introduction)
  - [2. Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
  - [3. Code Changes and Implementation](#3-code-changes-and-implementation)
    - [3.1 Parallelization Strategy](#31-parallelization-strategy)
    - [3.2 Code Modifications](#32-code-modifications)
  - [4. Results and Evaluation](#4-results-and-evaluation)
    - [4.1 Correctness](#41-correctness)
    - [4.2 Performance Comparison](#42-performance-comparison)
      - [Serial Version](#serial-version)
      - [Parallel Version (CUDA)](#parallel-version-cuda)
    - [4.3 Speedup and Efficiency](#43-speedup-and-efficiency)
  - [5. Discussion](#5-discussion)
  - [6. Conclusion](#6-conclusion)
  - [7. Additional Notes (Optional)](#7-additional-notes-optional)
  - [8. References](#8-references)
  - [9. How to Run](#9-how-to-run)
    - [Kompilasi](#kompilasi)
    - [Eksekusi di Local](#eksekusi-di-local)
    - [Eksekusi di Google Colab](#eksekusi-di-google-colab)

## 1. Introduction

Tugas Kecil 4 ini bertujuan untuk mengeksplorasi akselerasi pemrosesan gambar menggunakan arsitektur GPU melalui platform CUDA. Algoritma Sobel Edge Detection, yang secara inheren bersifat paralel, diimplementasikan untuk memanfaatkan ribuan core yang tersedia di GPU dalam hal ini GPU T4 google collab. Dengan memindahkan beban komputasi dari CPU ke GPU, setiap piksel dapat diproses secara simultan oleh thread yang berbeda. Hal ini diharapkan dapat menghasilkan percepatan (speedup) yang sangat signifikan dibandingkan dengan eksekusi sekuensial (serial), terutama pada gambar beresolusi tinggi.

## 2. Theory: Parallelizable Operations

Langkah **perhitungan sobel per piksel** dapat dilakukan secara paralel dengan alasan sebagai berikut:

- **Data Independence**: Perhitungan gradien Sobel untuk satu piksel hanya bergantung pada nilai intensitas piksel tetangga dalam kernel 3×3. Ini berarti perhitungan untuk satu piksel tidak bergantung pada hasil perhitungan piksel lain. Setiap piksel dapat diproses secara mandiri.
- **Domain Decomposition**: Gambar dapat dengan mudah dipartisi menjadi unit-unit kecil (dalam hal ini, piksel individual). Setiap thread pada GPU dapat diberi tugas untuk memproses satu piksel (atau sekelompok kecil piksel) secara independen dan simultan tanpa perlu menunggu thread lain.
- **Computational Load**: Operasi konvolusi 3x3 yang diulang untuk setiap piksel adalah bagian yang paling intensif secara komputasi dalam program. Sifatnya yang repetitif dan independen menjadikannya kandidat utama untuk akselerasi masif melalui arsitektur SIMT (Single Instruction, Multiple Threads) pada GPU.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Strategi paralelisasi CUDA yang digunakan adalah **pemetaan satu thread per piksel**.

1. **Transfer Data (Host-to-Device)**: Gambar input yang dimuat oleh CPU (host) disalin ke memori global GPU (device) menggunakan `cudaMemcpy`.
2. **Eksekusi Kernel**: Sebuah fungsi kernel CUDA (`sobelKernel`) diluncurkan pada GPU. Grid dan block dari kernel dikonfigurasi sedemikian rupa sehingga jumlah total thread yang dieksekusi sesuai dengan jumlah piksel pada gambar. Setiap thread menggunakan ID uniknya (`blockIdx` dan `threadIdx`) untuk menghitung koordinat `(x, y)` dari piksel yang menjadi tanggung jawabnya.
3. **Komputasi Paralel**: Setiap thread secara mandiri membaca nilai piksel tetangga dari memori global GPU, melakukan perhitungan konvolusi Sobel, dan menuliskan hasilnya kembali ke memori output di GPU.
4. **Transfer Data (Device-to-Host)**: Setelah semua thread menyelesaikan eksekusi kernel, gambar hasil yang ada di memori GPU disalin kembali ke memori CPU untuk disimpan sebagai file output.

### 3.2 Code Modifications

Perubahan utama adalah mengubah loop pemrosesan piksel serial menjadi pemanggilan kernel CUDA.

Loop serial pada `serial.cpp`:

```cpp
// Serial version loop
for(int y=1; y<in.h-1; y++){
    for(int x=1; x<in.w-1; x++){
        int sx=0, sy=0;
        for(int ky=-1; ky<=1; ky++)
            for(int kx=-1; kx<=1; kx++){
                int px=in.at(x+kx,y+ky);
                sx += px * Gx[ky+1][kx+1];
                sy += px * Gy[ky+1][kx+1];
            }
        int g = std::sqrt(sx*sx + sy*sy);
        // ... (logic for modes)
    }
}
```

Diubah menjadi fungsi `sobel` yang memanggil kernel dan fungsi kernel itu sendiri pada `cuda.cu`:

```cpp
// Host function to call the Sobel kernel
Image sobel(const Image &in, int mode, const std::vector<int>& thresholds, int block_dim_x, int block_dim_y) {
    // ... (memory allocation and data transfer Host-to-Device)

    dim3 blockSize(block_dim_x, block_dim_y);
    dim3 gridSize((w + blockSize.x - 1) / blockSize.x, (h + blockSize.y - 1) / blockSize.y);

    sobelKernel<<<gridSize, blockSize>>>(d_input_pixels, d_output_pixels, w, h, mode, d_thresholds, thresholds.size());

    cudaDeviceSynchronize();

    // ... (data transfer Device-to-Host and memory deallocation)
    return out;
}

// CUDA kernel for Sobel edge detection
__global__ void sobelKernel(const unsigned char* in_p, unsigned char* out_p, int w, int h, int mode, const int* thresholds, int num_thresholds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {
        // ... (Sobel calculation logic, same as serial but for one pixel)
    }
}
```

## 4. Results and Evaluation

### 4.1 Correctness

Komputasi versi paralel CUDA menghasilkan citra keluaran yang identik secara visual dengan versi serial. Ini karena algoritma dan logika matematika yang digunakan di dalam kernel CUDA sama persis dengan yang ada di loop serial. Perbedaannya hanya terletak pada arsitektur eksekusinya, di mana ribuan kalkulasi terjadi secara bersamaan, bukan berurutan.

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/birds.jpg) | ![serial](../serial/tests/mode2-n4/birds.jpg) | ![parallel](test_results_cuda/birds_mode4_block8x8.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/tests/mode2-n4/fish.jpg) | ![parallel](test_results_cuda/fish_mode4_block8x8.jpg)|
| ![input](../test_cases/lion.jpg) | ![serial](../serial/tests/mode2-n4/lion.jpg) | ![parallel](test_results_cuda/lion_mode4_block8x8.jpg) |
| ![input](../test_cases/snake.jpg) | ![serial](../serial/tests/mode2-n4/snake.jpg) | ![parallel](test_results_cuda/snake_mode4_block8x8.jpg) |
| ![input](../test_cases/view.jpg) | ![serial](../serial/tests/mode2-n4/view.jpg) | ![parallel](test_results_cuda/view_mode4_block8x8.jpg) |

### 4.2 Performance Comparison

Analisis performa dilakukan dengan membandingkan waktu pemrosesan (`Processing Time`) antara versi serial dan versi paralel CUDA. Waktu I/O tidak diikutsertakan untuk mengukur speedup komputasi secara akurat.

#### Serial Version

Tabel berikut menunjukkan waktu pemrosesan untuk setiap gambar dan mode pada eksekusi serial.

| Gambar      | Mode | Waktu Proses (ms) |
| :---------- | :--: | :---------------: |
| `birds.jpg` | 0    | 10                |
| `birds.jpg` | 1    | 16                |
| `birds.jpg` | 4    | 62                |
| `fish.jpg`  | 0    | 767               |
| `fish.jpg`  | 1    | 683               |
| `fish.jpg`  | 4    | 2227              |
| `lion.jpg`  | 0    | 97                |
| `lion.jpg`  | 1    | 104               |
| `lion.jpg`  | 4    | 277               |
| `snake.jpg` | 0    | 96                |
| `snake.jpg` | 1    | 102               |
| `snake.jpg` | 4    | 279               |
| `view.jpg`  | 0    | 187               |
| `view.jpg`  | 1    | 191               |
| `view.jpg`  | 4    | 570               |

#### Parallel Version (CUDA)

Tabel berikut menunjukkan waktu pemrosesan **terbaik** yang dicapai oleh implementasi CUDA dan konfigurasi ukuran blok yang menghasilkan waktu tersebut.

| Gambar      | Mode | Waktu Proses Terbaik (ms) | Ukuran Blok Optimal |
| :---------- | :--: | :-----------------------: | :-----------------: |
| `birds.jpg` | 0    | 97                        | 32x16               |
| `birds.jpg` | 1    | 97                        | 8x8, 32x16, 32x32   |
| `birds.jpg` | 4    | 96                        | 32x32               |
| `fish.jpg`  | 0    | 86                        | 32x32               |
| `fish.jpg`  | 1    | 86                        | 8x8                 |
| `fish.jpg`  | 4    | 86                        | 8x8, 32x32          |
| `lion.jpg`  | 0    | 78                        | 8x8                 |
| `lion.jpg`  | 1    | 93                        | 32x16               |
| `lion.jpg`  | 4    | 94                        | 8x8                 |
| `snake.jpg` | 0    | 80                        | 8x8                 |
| `snake.jpg` | 1    | 91                        | 8x8                 |
| `snake.jpg` | 4    | 92                        | 8x8                 |
| `view.jpg`  | 0    | 79                        | 8x8                 |
| `view.jpg`  | 1    | 92                        | 8x8                 |
| `view.jpg`  | 4    | 92                        | 32x16               |

### 4.3 Speedup and Efficiency

Speedup dihitung dengan rumus `Waktu Serial / Waktu Paralel Terbaik`.

| Gambar      | Mode | Waktu Serial (ms) | Waktu CUDA (ms) | Speedup (x Kali) |
| :---------- | :--: | :---------------: | :-------------: | :--------------: |
| `birds.jpg` | 0    | 10                | 97              | 0.10x (Slowdown) |
| `birds.jpg` | 1    | 16                | 97              | 0.16x (Slowdown) |
| `birds.jpg` | 4    | 62                | 96              | 0.65x (Slowdown) |
| `fish.jpg`  | 0    | 767               | 86              | 8.92x            |
| `fish.jpg`  | 1    | 683               | 86              | 7.94x            |
| `fish.jpg`  | 4    | 2227              | 86              | 25.90x           |
| `lion.jpg`  | 0    | 97                | 78              | 1.24x            |
| `lion.jpg`  | 1    | 104               | 93              | 1.12x            |
| `lion.jpg`  | 4    | 277               | 94              | 2.95x            |
| `snake.jpg` | 0    | 96                | 80              | 1.20x            |
| `snake.jpg` | 1    | 102               | 91              | 1.12x            |
| `snake.jpg` | 4    | 279               | 92              | 3.03x            |
| `view.jpg`  | 0    | 187               | 79              | 2.37x            |
| `view.jpg`  | 1    | 191               | 92              | 2.08x            |
| `view.jpg`  | 4    | 570               | 92              | 6.20x            |

## 5. Discussion

Hasil eksperimen menunjukkan bahwa implementasi CUDA memberikan speedup yang signifikan pada gambar beresolusi tinggi seperti `fish.jpg` (mencapai ~26x). Namun, untuk gambar dengan resolusi lebih kecil (`birds.jpg`), terjadi **slowdown** yang cukup signifikan. Hal ini membuktikan hipotesis bahwa *overhead* dari transfer data antara memori host (CPU) dan device (GPU) melalui `cudaMemcpy` menjadi faktor dominan. Waktu yang dihabiskan untuk menyalin data ke dan dari GPU ternyata lebih besar daripada waktu yang dihemat melalui komputasi paralel di GPU untuk gambar kecil. Sebaliknya, pada gambar besar, waktu komputasi serial yang sangat lama berhasil dipangkas secara drastis oleh GPU, sehingga *overhead* transfer data menjadi tidak signifikan secara relatif dan speedup yang tinggi dapat tercapai.

Terkait ukuran blok, tidak ditemukan satu ukuran blok yang optimal secara universal untuk semua kasus. Ukuran blok yang berbeda memberikan performa terbaik tergantung pada kombinasi gambar dan mode. Ini menunjukkan bahwa performa kernel CUDA dipengaruhi oleh bagaimana thread dijadwalkan dan bagaimana akses memori dilakukan, yang dapat bervariasi tergantung pada beban kerja spesifik.

## 6. Conclusion

Paralelisasi algoritma Sobel menggunakan CUDA terbukti sangat efektif untuk mengakselerasi waktu komputasi, terutama pada dataset gambar berukuran besar. Dengan memanfaatkan arsitektur GPU yang mampu mengeksekusi ribuan thread secara bersamaan, waktu pemrosesan dapat ditekan secara drastis dibandingkan dengan eksekusi serial. Meskipun terdapat *overhead* dari transfer data antara CPU dan GPU yang menyebabkan *slowdown* pada gambar kecil, keuntungan dari komputasi paralel masif jauh melampaui biaya tersebut untuk beban kerja yang cukup besar, menunjukkan kekuatan GPGPU (*General-Purpose computing on Graphics Processing Units*) untuk masalah pemrosesan gambar.

## 7. Additional Notes (Optional)

Untuk pengembangan lebih lanjut, performa dapat ditingkatkan dengan beberapa cara:

1. **Shared Memory**: Menggunakan memori bersama (shared memory) di dalam blok thread untuk menyimpan data piksel yang dibutuhkan oleh beberapa thread. Ini dapat mengurangi akses ke memori global yang lebih lambat.
2. **Asynchronous Operations**: Menggunakan *CUDA streams* untuk melakukan transfer data dan eksekusi kernel secara asinkron, sehingga dapat menutupi latensi transfer data dengan komputasi.
3. **Texture Memory**: Memanfaatkan *texture memory* pada GPU yang dioptimalkan untuk akses data spasial 2D, yang dapat mempercepat pembacaan piksel tetangga.

## 8. References

- CUDA C++ Programming Guide: <https://docs.nvidia.com/cuda/cuda-c-programming-guide/>
- Sobel Operator - Wikipedia: <https://en.wikipedia.org/wiki/Sobel_operator>
- How to run CUDA programs: <https://www.geeksforgeeks.org/c/how-to-run-cuda-c-c-on-jupyter-notebook-in-google-colaboratory/>

## 9. How to Run

### Kompilasi

Pastikan CUDA Toolkit dan OpenCV sudah terinstal. Perintah kompilasi direkomendasikan untuk menyertakan flag arsitektur GPU yang sesuai.

```bash
# Contoh untuk arsitektur modern yang umum di cloud (Tesla T4, Ampere)
nvcc -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86 cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
```

*Catatan: Di Windows atau jika `pkg-config` tidak dikonfigurasi, Anda perlu menyediakan path ke include dan library OpenCV secara manual.*

### Eksekusi di Local

```bash
./cuda <mode> <input_image.jpg> <output_image.jpg> <block_x> <block_y> > <output_log.txt>
```

**Contoh:**

```bash
./cuda 0 ../test_cases/birds.jpg cuda_birds_mode0.jpg 16 16 > cuda_birds_mode0.txt
```

### Eksekusi di Google Colab

1. Akses Google Colab Notebook dan data terkait melalui [**link Google Drive ini**](https://drive.google.com/drive/folders/1rNhnM5DKw-kshPDA3KPRZ5zhq9SznyjU?usp=sharing).
2. Pastikan Runtime di Google Colab sudah diatur untuk menggunakan **GPU Hardware Accelerator**.
3. Jika tidak menjalankan langsung dari notebook di Drive, upload file `cuda.cu` dan folder `test_cases` ke environment Colab Anda.
4. Buat sel kode untuk instalasi dependensi dan kompilasi:

    ```python
    !apt-get -qq install libopencv-dev
    !nvcc -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86 cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
    ```

4. Buat sel kode untuk menjalankan program (contoh):

    ```python
    !./cuda 0 test_cases/birds.jpg cuda_birds_mode0.jpg 16 16 > cuda_birds_mode0.txt
    ```

5. Untuk melihat hasil waktu, jalankan:

    ```python
    !cat cuda_birds_mode0.txt
    ```
