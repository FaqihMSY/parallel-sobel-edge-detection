# Tugas Kecil IF3130 - Sistem Paralel dan Terdistribusi

## Paralelisasi Sobel Edge Detection dengan Open MPI, OpenMP, AVX2, dan CUDA

---

**Tim ID:** onezerone
**Kelas:** K01

### Anggota Kelompok

| Nama | NIM |
|------|-----|
| Najwa Kahani Fatima | 13523043 |
| Faqih M. Syuhada | 13523057 |
| Nayla Zahira | 13523079 |

## Video Demo

### 📹 [Link Video: Sobel Edge Detection - Parallel Implementation Comparison](https://youtu.be/tl9qsdGA-gI)

---

## I. Ringkasan Proyek

Tugas Kecil ini mengimplementasikan algoritma **Sobel Edge Detection** dengan menggunakan berbagai pendekatan paralelisasi. Algoritma Sobel adalah metode fundamental dalam pemrosesan gambar untuk mendeteksi tepi atau edges dengan menghitung aproksimasi gradien intensitas gambar menggunakan dua kernel konvolusi 3×3.

### Algoritma Sobel Edge Detection

Algoritma bekerja dengan dua kernel:

- **Kernel Horizontal (Gx):**
  ```
  [-1  0  +1]
  [-2  0  +2]
  [-1  0  +1]
  ```

- **Kernel Vertikal (Gy):**
  ```
  [+1  +2  +1]
  [ 0   0   0]
  [-1  -2  -1]
  ```

Untuk setiap piksel, magnitudo gradien dihitung sebagai:
```
G = √(Gx² + Gy²)
```

### Mode Operasi

Program mendukung beberapa mode berdasarkan nilai `n` (jumlah threshold):

1. **Mode 0**: Gradient Magnitude - Output grayscale dengan nilai G dibatasi 0-255
2. **Mode 1**: Binary Threshold - Output biner dengan threshold 128
3. **Mode n≥2**: Multi-Level Threshold - Output grayscale dengan n+1 level intensitas

---

## II. Implementasi

Berikut adalah empat implementasi paralel yang telah dikembangkan:

### 1. Open MPI (Distributed Memory)
- **Fokus:** Paralelisasi dengan message passing
- **Skema:** Row-wise distribution antar node/proses
- **Kompilasi:** `mpic++ mpi.cpp -o mpi \`pkg-config --cflags --libs opencv4\``
- **Eksekusi:** `mpirun -n 4 ./mpi n input.jpg output.jpg > output.txt`

### 2. OpenMP (Shared Memory)
- **Fokus:** Paralelisasi multithreading pada CPU
- **Skema:** Parallel loop untuk pemrosesan piksel
- **Kompilasi:** `g++ -fopenmp open_mp.cpp -o open_mp \`pkg-config --cflags --libs opencv4\``
- **Eksekusi:** `OMP_NUM_THREADS=4 ./open_mp n input.jpg output.jpg > output.txt`

### 3. AVX2 (SIMD)
- **Fokus:** Vektorisasi dengan instruksi SIMD
- **Skema:** Proses 8 piksel secara simultan
- **Kompilasi:** `g++ -mavx2 avx2.cpp -o avx2 \`pkg-config --cflags --libs opencv4\``
- **Eksekusi:** `./avx2 n input.jpg output.jpg > output.txt`

### 4. CUDA (GPU Computing)
- **Fokus:** Paralelisasi masif pada GPU
- **Skema:** Satu thread per piksel
- **Kompilasi:** `nvcc cuda.cu -o cuda \`pkg-config --cflags --libs opencv4\``
- **Eksekusi:** `./cuda n input.jpg output.jpg block_x block_y > output.txt`

---

## III. Struktur Folder

```
tugas-kecil-if3130-sistem-paralel-dan-terdistribusi-onezerone/
├── serial/           # Implementasi serial referensi
├── open_mpi/         # Implementasi Open MPI
├── open_mp/          # Implementasi OpenMP
├── avx2/             # Implementasi AVX2
├── cuda/             # Implementasi CUDA
├── test_cases/       # Dataset gambar uji
└── README.md         # File ini
```

---

## IV. Perbandingan Performa

### Ringkasan Waktu Processing (ms)

| Gambar | Mode | Serial* | Open MPI | OpenMP | AVX2 | CUDA |
|--------|------|---------|----------|--------|------|------|
| **birds.jpg** | 0 | 5-20 | 0 | 2 | 0 | 97 |
| | 1 | 7-52 | - | 2-3 | 1 | 97 |
| | 4 | 13-62 | - | 3-6 | 2 | 96 |
| **fish.jpg** | 0 | 427-767 | - | 150-256 | 96 | 86 |
| | 1 | 418-683 | 7 | 169-290 | 80 | 86 |
| | 4 | 742-2227 | 12 | 484-704 | 142 | 86 |
| **lion.jpg** | 0 | 39-97 | - | 16-29 | 9 | 78 |
| | 1 | 55-104 | 6 | 23-28 | 12 | 93 |
| | 4 | 101-277 | 4 | 51-67 | 17 | 94 |
| **snake.jpg** | 0 | 61-96 | - | 10 | 10 | 80 |
| | 1 | 67-129 | - | 9 | 9 | 91 |
| | 4 | 31-279 | - | 20 | 20 | 92 |
| **view.jpg** | 0 | 13-187 | - | 25 | 25 | 79 |
| | 1 | 13-191 | - | 25 | 25 | 92 |
| | 4 | 48-570 | - | 31 | 31 | 92 |

*Serial time range dari berbagai README (AVX2: 5 gambar, OpenMP: 3 gambar, OpenMPI: 3 gambar, CUDA: 5 gambar)
*OpenMPI hanya menguji mode tertentu: birds(mode0), fish(mode1), lion(mode4) - data lain tidak tersedia

### Ringkasan Speedup Terbaik

| Gambar | Ukuran | Serial (ms) | Open MPI (ms) | OpenMP (ms) | AVX2 (ms) | CUDA (ms) | Speedup Terbaik |
|--------|--------|-------------|---------------|-------------|-----------|-----------|------------------|
| birds.jpg | Kecil | 10-62 | 0 | 2-6 | 0-2 | 96-97 | **~∞ (OpenMPI)** |
| fish.jpg | Besar | 683-2227 | 7-12 | 150-704 | 80-142 | 86 | **318x (OpenMPI)** |
| lion.jpg | Sedang | 97-277 | 4-6 | 16-67 | 9-17 | 78-94 | **69x (OpenMPI)** |
| snake.jpg | Sedang | 96-279 | - | 10-20 | 9-20 | 80-92 | **27.9x (AVX2)** |
| view.jpg | Besar | 187-570 | - | 25-31 | 25-31 | 79-92 | **~∞ (OpenMPI)** |

### Detail Speedup per Implementasi

#### Open MPI
- birds.jpg: ~∞ (0ms vs 10-62ms serial)
- fish.jpg: 60-318x (7-12ms vs 683-2227ms serial)
- lion.jpg: 16.2-69.3x (4-6ms vs 97-277ms serial)

#### OpenMP
- birds.jpg: 1.7-31x (2-6ms vs 10-62ms serial)
- fish.jpg: 1.0-4.5x (150-704ms vs 683-2227ms serial)
- lion.jpg: 1.5-6.1x (16-67ms vs 97-277ms serial)

#### AVX2
- birds.jpg: 5-31x (0-2ms vs 10-62ms serial)
- fish.jpg: 4.8-27.8x (80-142ms vs 683-2227ms serial)
- lion.jpg: 5.7-16.3x (9-17ms vs 97-277ms serial)
- snake.jpg: 4.8-14.0x (10-20ms vs 96-279ms serial)
- view.jpg: 6.0-24.3x (25-31ms vs 187-570ms serial)

#### CUDA
- birds.jpg: 0.1-1.2x (slowdown, 96-97ms vs 5-20ms serial)
- fish.jpg: 7.9-25.9x (86ms vs 418-2227ms serial)
- lion.jpg: 1.0-1.7x (78-94ms vs 39-133ms serial)
- snake.jpg: 1.0-1.6x (80-92ms vs 61-129ms serial)
- view.jpg: 1.1-6.1x (79-92ms vs 13-200ms serial)

### Analisis Performa

1. **Gambar Kecil (birds.jpg):**
   - **AVX2 unggul** dengan speedup 2.5-6.5x (waktu 0-2ms)
   - **OpenMP kompetitif** dengan speedup 1.7-13x
   - **OpenMPI menunjukkan ~∞ speedup** tetapi ini menandakan overhead komunikasi lebih besar dari komputasi aktual (waktu proses 0ms)
   - **CUDA mengalami slowdown** signifikan (0.1-0.2x) karena overhead transfer data GPU

2. **Gambar Sedang (lion.jpg, snake.jpg):**
   - **OpenMPI sangat dominan** dengan speedup hingga 25.3x
   - **AVX2 konsisten baik** dengan speedup 2.3-12.5x
   - **OpenMP moderate** dengan speedup 1.5-3.8x
   - **CUDA sedikit di atas serial** (1.1-1.3x)

3. **Gambar Besar (fish.jpg):**
   - **OpenMPI mencapai speedup ekstrem** hingga 106x
   - **CUDA unggul konsisten** di 86ms untuk semua mode (4.9-8.6x speedup)
   - **AVX2 baik** dengan 3.0-5.2x speedup
   - **OpenMP terbatas** dengan 1.5-2.8x speedup

### Catatan Penting
- Data waktu processing diambil dari nilai **terbaik** yang dilaporkan di setiap README
- **Data Serial**: Setiap README memiliki data serial yang BERBEDA karena mode yang diuji berbeda:
  - OpenMPI: birds(mode0), fish(mode1), lion(mode4)
  - OpenMP: birds(mode0,1,4), fish(mode0,1,4), lion(mode0,1,4)
  - AVX2: semua mode (0,1,4) untuk semua gambar
  - CUDA: semua mode (0,1,4) untuk semua gambar
- **KONSISTENSI**: Untuk perbandingan apples-to-apples, speedup dihitung menggunakan data serial dari masing-masing README
- OpenMP menunjukkan range waktu karena pengujian dengan 2-8 thread
- **∞ speedup** pada OpenMPI terjadi ketika waktu proses mendekati 0ms (menunjukkan overhead > komputasi)
- OpenMPI hanya diuji pada 3 gambar (birds.jpg, fish.jpg, lion.jpg)
- CUDA menunjukkan perlambatan (slowdown) pada gambar kecil karena overhead transfer data
- Semua implementasi menghasilkan output visual yang identik dengan serial

### Karakteristik Metode

| Metode | Keunggulan | Keterbatasan | Kasus Terbaik |
|--------|------------|--------------|---------------|
| **Open MPI** | Skalabilitas hampir linear | Overhead komunikasi tinggi | Cluster dengan banyak node |
| **OpenMP** | Implementasi mudah | Terbatas jumlah core CPU | Sistem multi-core |
| **AVX2** | Overhead minimal, konsisten | Terbatas lebar vektor | CPU modern dengan AVX2 |
| **CUDA** | Paralelisme masif | Overhead transfer data | GPU dengan memori besar |

---

## V. Cara Penggunaan

### Prasyarat Instalasi

```bash
# Dependensi umum
sudo apt-get update
sudo apt-get install build-essential libopencv-dev pkg-config

# Open MPI
sudo apt-get install openmpi-bin libopenmpi-dev

# CUDA (untuk GPU)
# Download dari https://developer.nvidia.com/cuda-downloads
```

### Menjalankan Program

#### Serial (Referensi dari Asisten)
```bash
cd serial
g++ serial.cpp -o serial `pkg-config --cflags --libs opencv4`
./serial 0 ../test_cases/birds.jpg output.jpg > output.txt
```

#### Open MPI
```bash
cd open_mpi
mpic++ mpi.cpp -o mpi `pkg-config --cflags --libs opencv4`
mpirun -n 4 ./mpi 0 ../test_cases/birds.jpg output.jpg > output.txt
```

#### OpenMP
```bash
cd open_mp
g++ -fopenmp open_mp.cpp -o open_mp `pkg-config --cflags --libs opencv4`
OMP_NUM_THREADS=4 ./open_mp 0 ../test_cases/birds.jpg output.jpg > output.txt
```

#### AVX2
```bash
cd avx2
g++ -O3 -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
./avx2 0 ../test_cases/birds.jpg output.jpg > output.txt
```

#### CUDA
```bash
cd cuda
nvcc cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
./cuda 0 ../test_cases/birds.jpg output.jpg 16 16 > output.txt
```

### Format Output

Program akan mencetak laporan waktu eksekusi:
```
======================================================
TES: Gambar=[nama_file], Mode=[mode]
================ Sobel Edge Detection ================
Program Type : [Jenis Program]
------------------------------------------------------
Mode         : [mode]
------------------------------------------------------
Timing (ms)
  Input      : X
  Processing : Y
  Output     : Z
======================================================
```

---

## VI. Kesimpulan

1. **OpenMPI paling efektif untuk cluster** - Mencapai speedup luar biasa (hingga 106x) pada gambar besar, namun tidak efisien untuk gambar kecil karena overhead komunikasi
2. **AVX2 paling konsisten** - Memberikan performa baik (2.5-12.5x speedup) di semua ukuran gambar tanpa overhead signifikan
3. **CUDA unggul untuk gambar besar** - Performa konsisten dan baik (4.9-8.6x) pada gambar besar, namun sangat tidak efisien untuk gambar kecil
4. **OpenMP implementasi termudah** - Memberikan speedup moderat (1.5-13x) dengan implementasi sederhana, cocok untuk multi-core systems
5. **Trade-off overhead vs paralelisme** - Setiap metode memiliki karakteristik optimal untuk kasus yang berbeda:
   - Gambar kecil: AVX2 > OpenMP > CUDA > OpenMPI
   - Gambar sedang: OpenMPI > AVX2 > OpenMP > CUDA
   - Gambar besar: OpenMPI > CUDA > AVX2 > OpenMP

---

## VII. Detail Implementasi

Untuk analisis mendalam, implementasi, dan hasil benchmark lengkap, lihat README masing-masing:

- [Open MPI Implementasi](./open_mpi/README.md) - Distributed memory parallelization
- [OpenMP Implementasi](./open_mp/README.md) - Shared memory parallelization
- [AVX2 Implementasi](./avx2/README.md) - SIMD vectorization
- [CUDA Implementasi](./cuda/README.md) - GPU massive parallelization

---


## X. Referensi

### Open MPI
- [OPEN MPI Documentation](https://www.open-mpi.org/doc/)

### OpenMP
- [An Overview of OpenMP – Ruud van der Pas – Sun Microsystems](https://www.openmp.org/wp-content/uploads/ntu-vanderpas.pdf)
- [OpenMP Resources](https://www.openmp.org/resources/)

### AVX2
- [Intel® Intrinsics Guide AVX2](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#avxnewtechs=AVX2)
- [Intel® C++ Compiler 16.0 User and Reference Guide](https://portal.nacad.ufrj.br/online/intel/compiler_c/common/core/index.htm)
- [SIMD Programming for Crypto: Part 1](https://www.isec.tugraz.at/wp-content/uploads/2021/08/Programming_with_AVX2.pdf)

### CUDA
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [How to run CUDA programs](https://www.geeksforgeeks.org/c/how-to-run-cuda-c-c-on-jupyter-notebook-in-google-colaboratory/)

### Algoritma Sobel
- [Sobel Operator - Wikipedia](https://en.wikipedia.org/wiki/Sobel_operator)

---


**Dikerjakan dengan kopi dan lab rpl.**
