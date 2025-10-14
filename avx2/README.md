# Parallelization Report — Sobel Edge Detection with AVX2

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
Tugas Kecil 3 ini bertujuan untuk mengimplementasikan program paralel menggunakan AVX2 (Advanced Vector Extensions) dengan memanfaatkan SIMD (Single Instruction Multiple Data). SIMD merupakan klasifikasi arsitektur komputer yang memungkinkan satu instruksi tunggal diterapkan pada beberapa data secara bersamaan. <br>

Program operasi paralel yang diimplementasikan adalah seleksi tepi gambar (citra) dengan menggunakan _Sobel Edge Detection_. Algoritma Sobel digunakan untuk menyoroti perubahan intensitas pada citra, yang umumnya menunjukkan keberadaan tepi atau batas objek. Deteksi tepi ini penting dalam berbagai aplikasi pengolahan citra, termasuk segmentasi objek, pengenalan pola, dan computer vision. <br>

**Sobel Edge Detection** <br>

Algoritma Sobel menghitung perkiraan gradien intensitas pada setiap piksel dalam citra menggunakan dua kernel konvolusi 3×3: satu untuk arah horizontal (Gx) dan satu untuk arah vertikal (Gy). Magnitude gradien kemudian dihitung yang menunjukkan kekuatan tepi pada piksel tersebut. Dengan AVX2 SIMD, operasi ini diparalelkan dalam satu inti dengan memproses beberapa piksel sekaligus menggunakan register vektor 256-bit, sehingga konvolusi dan penjumlahan dilakukan secara simultan pada banyak data, mempercepat perhitungan gradien dibandingkan metode sekuensial per-piksel. <br>

**AVX2 dan SIMD** <br>
Dengan AVX2, setiap instruksi SIMD dapat memproses 8 piksel 32-bit secara bersamaan.
- Operasi konvolusi Sobel diparalelkan dalam satu inti (core) menggunakan register vektor 256-bit.  
- Instruksi SIMD seperti `_mm256_add_epi32`, `_mm256_mullo_epi32`, dan `_mm256_loadl_epi256` digunakan untuk menghitung gradien beberapa piksel secara bersamaan.  
- Hasil dari paralelisasi ini adalah peningkatan performa signifikan dibandingkan implementasi sekuensial, terutama pada citra berukuran besar.

## 2. Theory: Parallelizable Operations
Dalam program ini, operasi yang paling cocok untuk paralelisasi adalah perhitungan konvolusi Sobel per piksel, karena setiap piksel dihitung secara independen dari piksel lain (kecuali piksel tetangganya yang tetap dapat diakses lokal dalam blok data). Hal ini mencakup perhitungan gradien horizontal (Gx) dan vertikal (Gy) serta magnitude gradien, yang bisa diproses bersamaan untuk banyak piksel tanpa menimbulkan konflik data. Selain itu, operasi thresholding atau klasifikasi multi-level pada magnitude gradien juga bersifat independen untuk tiap piksel, sehingga dapat dieksekusi secara paralel. <br>

Dalam program ini, operasi yang dapat diparalelkan terutama adalah perhitungan konvolusi Sobel per piksel, karena setiap piksel dihitung secara independen dari piksel lain kecuali tetangganya yang digunakan dalam kernel 3×3. Dengan menggunakan AVX2 dan SIMD, beberapa piksel (dalam program ini sebanyak 8 piksel) dapat diproses secara bersamaan dalam satu instruksi 256-bit, termasuk perhitungan gradien horizontal (Gx), vertikal (Gy), dan magnitude gradien. <br>

Selain itu, operasi thresholding atau normalisasi juga dapat dieksekusi secara paralel menggunakan vektor, karena tiap piksel diproses secara independen (dalam program ini untuk mode 0 dan 1). Thresholding mode 2 tidak diimplementasikan menggunakan SIMD dan AVX2 karena ada kemungkinan overhead yang besar terutama jika jumlah bins besar, sehingga diimplementasikan secara sekuensial. <br>

Operasi thresholding sangat cocok untuk diparalelisasi karena tidak ada konflik data antar piksel. Sebaliknya, operasi I/O citra (membaca atau menyimpan file) tidak di-paralelkan karena terbatas oleh kecepatan disk dan tidak memberikan peningkatan performa. Dengan pendekatan ini, paralelisasi AVX2/SIMD mempercepat perhitungan Sobel dalam satu core tanpa perlu menambah proses atau thread tambahan.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Dalam program ini, pembagian beban kerja dilakukan di tingkat data menggunakan AVX2 dan SIMD. Setiap instruksi AVX2 memproses 8 piksel (unsigned char 8-bit yang dikonversi menjadi signed integer 32 bit) dalam 1 baris sekaligus dalam register 256-bit. Jika terdapat modulo (sisa < 8 piksel) dalam satu row, maka perhitungan sisa akan diproses secara sekuensial. Pemrosesan _fallback_ secara sekuensial ini dipilih karena _sobel edge detection_ dipengaruhi oleh pixel-pixel tetangganya. Sehingga sebisa mungkin pemrosesan dilakukan secara teratur untuk masing-masing row hingga tuntas, lalu lanjut ke row berikutnya. <br>

Pada konvolusi Sobel, perhitungan gradien horizontal (Gx) dan vertikal (Gy), serta magnitude gradien dapat dihitung secara paralel untuk beberapa piksel sekaligus. Untuk mode 0 dan mode 1, operasi thresholding berupa komparasi dengan _threshold_ juga dilakukan dengan operasi SIMD. Dengan pendekatan ini, seluruh citra tetap diproses oleh satu proses, tetapi instruksi SIMD memungkinkan pemrosesan banyak piksel secara simultan. Hal ini secara efektif membagi beban komputasi di dalam inti CPU dan meningkatkan performa tanpa memerlukan pembagian antar proses.

### 3.2 Code Modifications
Berikut adalah perubahan utama yang dilakukan.

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```
With this
``` cpp
// Parallel version with AVX2 
for (int y = 1; y < height-1; y++) {
        int x = 1;
        for (; x < width-8-1; x += 8) {
            __m256i sx = _mm256_setzero_si256();
            __m256i sy = _mm256_setzero_si256();
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    const unsigned char* p_start = &img.p[((j + y) * width) + (i + x)];
                    __m256i raw = _mm256_loadu_si256((const __m256i*)p_start);
                    __m256i data = _mm256_cvtepu8_epi32(_mm256_castsi256_si128(raw));

                    int wx = Gx[j+1][i+1];
                    int wy = Gy[j+1][i+1];

                    if(wx != 0) sx = _mm256_add_epi32(sx, _mm256_mullo_epi32(data, _mm256_set1_epi32(wx)));
                    if(wy != 0) sy = _mm256_add_epi32(sy, _mm256_mullo_epi32(data, _mm256_set1_epi32(wy)));
                }
            }
            
            __m256 sx_f = _mm256_cvtepi32_ps(sx);
            __m256 sy_f = _mm256_cvtepi32_ps(sy);
            __m256 mag_f = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(sx_f,sx_f), _mm256_mul_ps(sy_f,sy_f)));
            __m256i mag = _mm256_cvtps_epi32(mag_f);

            alignas(32) int temp[8];
            _mm256_store_si256((__m256i*)temp, mag);
            unsigned char* out_ptr = &out.p[y*width + x];

            if (mode == 0) {
                __m256i min = _mm256_setzero_si256();
                __m256i max = _mm256_set1_epi32(255);
                __m256i res = _mm256_min_epi32(_mm256_max_epi32(mag, min), max);
                _mm256_store_si256((__m256i*)temp, res);

                for(int i = 0; i < 8; i++) {
                    out_ptr[i] = static_cast<unsigned char>(temp[i]);
                }

            } else if (mode == 1) {               
                __m256i thres = _mm256_set1_epi32(thresholds[0]);
                __m256i mask = _mm256_cmpgt_epi32(mag, thres);
                __m256i zero = _mm256_setzero_si256();
                __m256i ones = _mm256_set1_epi32(255);
                __m256i res = _mm256_blendv_epi8(ones, zero, mask);
                _mm256_store_si256((__m256i*)temp, res);
                    
                for(int i = 0; i < 8; i++) {
                    out_ptr[i] = static_cast<unsigned char>(temp[i]);
                }

            } else {
                for(int i=0;i<8;i++){
                    int g = temp[i];
                    int idx = 0;
                    while(idx < (int)thresholds.size() && g > thresholds[idx]) ++idx;
                    int res = std::max(0,std::min(255,vals[idx]));
                    out_ptr[i] = static_cast<unsigned char>(res);
                }
            }
        }
...
```

## 4. Results and Evaluation

### 4.1 Correctness
Kedua versi (sekuensial dan paralel menggunakan AVX2) menghasilkan gambar output yang sama. Berikut ini adalah contoh beberapa hasil test case untuk n = 4 (4 bins, 3 thresholds). 

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](../test_cases/birds.jpg) | ![serial](../serial/tests/mode2-n4/birds.jpg) | ![parallel](tests/mode2/birds.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/tests/mode2-n4/fish.jpg) | ![parallel](tests/mode2/fish.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/tests/mode2-n4/lion.jpg) | ![parallel](tests/mode2/lion.jpg) |
| ![input](../test_cases/snake.jpg) | ![serial](../serial/tests/mode2-n4/snake.jpg) | ![parallel](tests/mode2/snake.jpg) |
| ![input](../test_cases/view.jpg) | ![serial](../serial/tests/mode2-n4/view.jpg) | ![parallel](tests/mode2/view.jpg) |


### 4.2 Performance Comparison
Berikut adalah perbandingan performansi dari program sekuensial (n = 4) dan paralel dengan menggunakan AVX2 (n = 2, 4, 8).

#### Serial Version
| Bins Number| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|------------|-----------------|-----------------------|------------------|-----------------|
| 0 | birds.jpg |  20               |  5                     |   17               |   42              |
| 0 | fish.jpg | 426               |  613                     |   732               |   1771              |
| 0 | lion.jpg |  133               |  83                     |   97               |   313              |
| 0 | snake.jpg |  61               |  63                     |   130               |   254              |
| 0 | view.jpg |  200               |  146                     |  266               |  612              |
| 1 | birds.jpg |  52               |  7                     |   23               |   82              |
| 1 | fish.jpg |  256               |  610                     |   199               |   1065              |
| 1 | lion.jpg |  30                |  65                     |   74               |   169              |
| 1 | snake.jpg |  129               |  67                     |   219               |   415              |
| 1 | view.jpg |  13               |  13                     |   8               |   34              |
| 4 | birds.jpg |  13               |  13                     |   8               |   34              |
| 4 | fish.jpg | 121                |  742                     |  236                |  1099               |
| 4 | lion.jpg |   12              |    101                   |     25             |  138               |
| 4 | snake.jpg |  31               |   125                    |    58              |  214               |
| 4 | view.jpg | 60                |   210                    |    48              |    318             |

#### Parallel Version
| Bins Number | Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|--------------|-------------|-----------------|----------------------|------------------|-----------------|
| 0 | birds.jpg | 12 | 0 | 7 | 19 |
| 0 | fish.jpg | 150 | 96 | 170 | 416 |
| 0 | lion.jpg | 15 | 9 | 36 | 60 |
| 0 | snake.jpg | 43 | 10 | 99 | 152 |
| 0 | view.jpg | 61 | 25 | 54 | 140 |
| 1 | birds.jpg | 9 | 1 | 7 | 17 |
| 1 | fish.jpg | 117 | 80 | 62 | 259 |
| 1 | lion.jpg | 19 | 12 | 38 | 69 |
| 1 | snake.jpg | 32 | 9 | 84 | 125 |
| 1 | view.jpg | 62 | 25 | 57 | 144 |
| 4 | birds.jpg | 10 | 2 | 6 | 18 |
| 4 | fish.jpg | 134 | 142 | 165 | 441 |
| 4 | lion.jpg | 13 | 17 | 46 | 76 |
| 4 | snake.jpg | 27 | 20 | 39 | 86 |
| 4 | view.jpg | 57 | 31 | 111 | 199 |


### 4.3 Speedup and Efficiency
Berikut adalah perhitungan hasil test case dengan metriks speedup dan efficiency pada percobaan bins (n) = 4.
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = ((Serial - Parallel) / Serial) * 100%

| Bins Number | Image Name | Serial Time (ms) | Parallel Time (AVX2) | Speedup | Efficiency (%) |
|--------------|-------------|------------------|-----------------------|----------|----------------|
| 0 | birds.jpg | 42 | 19 | 2.21 | 54.76 |
| 0 | fish.jpg | 1771 | 416 | 4.26 | 76.51 |
| 0 | lion.jpg | 313 | 60 | 5.22 | 80.83 |
| 0 | snake.jpg | 254 | 152 | 1.67 | 40.16 |
| 0 | view.jpg | 612 | 140 | 4.37 | 77.12 |
| 1 | birds.jpg | 82 | 17 | 4.82 | 79.27 |
| 1 | fish.jpg | 1065 | 259 | 4.11 | 75.68 |
| 1 | lion.jpg | 169 | 69 | 2.45 | 59.17 |
| 1 | snake.jpg | 415 | 125 | 3.32 | 69.88 |
| 1 | view.jpg | 471 | 144 | 3.27 | 69.43 |
| 4 | birds.jpg | 34 | 18 | 1.89 | 47.06 |
| 4 | fish.jpg | 1099 | 441 | 2.49 | 59.87 |
| 4 | lion.jpg | 138 | 76 | 1.82 | 44.93 |
| 4 | snake.jpg | 214 | 86 | 2.49 | 59.81 |
| 4 | view.jpg | 318 | 199 | 1.6 | 37.42 |


## 5. Discussion
Pendekatan menggunakan AVX2 dan SIMD berhasil mempercepat komputasi Sobel karena memungkinkan pemrosesan beberapa piksel sekaligus dalam satu instruksi. Perhitungan gradien horizontal, vertikal, dan magnitude gradien dapat dilakukan secara paralel pada register 256-bit, sehingga waktu eksekusi jauh lebih cepat dibandingkan metode sekuensial per-piksel, terutama untuk citra berukuran besar. Thresholding dan normalisasi juga dapat diproses secara vektor, sehingga seluruh alur konvolusi tetap efisien. <br> 

Karena SIMD bekerja di dalam satu inti, tantangan utama bukan pada distribusi data antar proses atau sinkronisasi, tetapi lebih pada manajemen memori dan alignment data agar AVX2 dapat membaca dan menulis register dengan benar. Selain itu, untuk baris atau piksel yang tidak kelipatan 8, diperlukan penanganan khusus menggunakan perhitungan skalar, sehingga alur kode menjadi sedikit lebih kompleks. <br>

Terdapat sedikit overhead pada konversi tipe data dan pemrosesan sisa piksel scalar di ujung baris atau kolom. Hal ini berdampak pada performa secara keseluruhan, terutama pada citra dengan ukuran kecil atau yang dimensinya tidak kelipatan 8. Namun, untuk citra besar, keuntungan SIMD jauh lebih signifikan dibanding overhead kecil tersebut, sehingga speedup tetap terlihat jelas.

## 6. Conclusion
Dari hasil eksperimen, paralelisasi menggunakan AVX2 SIMD terbukti efektif, karena pemrosesan beberapa piksel sekaligus dalam register 256-bit mempercepat komputasi Sobel secara signifikan dibandingkan versi sekuensial (37 - 80 %). Performa meningkat terutama pada citra berukuran besar, dengan speedup rata-rata mencapai 1.6–5 kali lebih cepat. Karena paralelisasi dilakukan di dalam satu inti (SIMD), tidak ada komunikasi antar proses, sehingga overhead komunikasi hampir tidak ada; _tradeoff_ utamanya adalah kebutuhan manajemen memori dan penanganan piksel sisa scalar untuk memastikan _data alignment_ dan hasil yang benar. Dengan demikian, peningkatan kecepatan diperoleh dengan sedikit tambahan kompleksitas pada kode.


## 7. Additional Notes (Optional)
**Saran untuk peningkatan lebih lanjut** <br>
Untuk meningkatkan performa, paralelisasi dapat diperluas dengan multi-threading atau distribusi MPI, sehingga beberapa inti CPU dapat bekerja secara bersamaan selain SIMD. Optimisasi lebih lanjut bisa dilakukan dengan blocking atau tiling agar data tetap berada di cache dan mengurangi akses memori, serta menggunakan instruksi AVX2 lanjutan atau FMA (Fused Multiply-Add) untuk mempercepat operasi perkalian dan penjumlahan.

**Observasi terhadap ukuran input berbeda** <br>
Pada citra kecil, keuntungan paralelisasi SIMD relatif lebih kecil karena overhead konversi data dan penanganan piksel sisa skalar menjadi proporsional lebih besar. Sebaliknya, pada citra besar, paralelisasi SIMD memberikan peningkatan performa yang signifikan karena jumlah piksel yang diproses bersamaan jauh lebih banyak dibanding overhead-nya.

**Optimisasi tambahan di luar paralelisasi dasar** <br>
Selain SIMD, optimisasi lain yang bisa diterapkan termasuk meminimalkan konversi tipe data adalah menggunakan memory alignment untuk akses vektor yang lebih cepat, dan menggabungkan perhitungan magnitude dan thresholding dalam satu loop vektor untuk mengurangi jumlah operasi. Teknik ini bisa mengurangi instruksi yang tidak dibutuhkan dan meningkatkan efisiensi keseluruhan program.

## 8. References
- [Intel® Intrinsics Guide AVX2](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#avxnewtechs=AVX2)
- [Intel® C++ Compiler 16.0 User and Reference Guide](https://portal.nacad.ufrj.br/online/intel/compiler_c/common/core/index.htm)
- [SIMD Programming for Crypto: Part 1](https://www.isec.tugraz.at/wp-content/uploads/2021/08/Programming_with_AVX2.pdf)
- [C++ SIMD (AVX2) Part 1](https://www.youtube.com/watch?v=-ICr0WmNxGg)

## 9. How to Run
1. Clone Repository
   ```bash
      git clone https://github.com/labsister22/tugas-kecil-if3130-sistem-paralel-dan-terdistribusi-onezerone.git
   ```
2. Install library OpenCV dan g++ Compiler pada Komputer
   ```bash
      sudo update
      sudo apt install libopencv-dev
      sudo apt install g++ build-essential
   ```
3. Pindah ke direktori AVX2, lalu compile kode pada file avx2.cpp
   ```bash
      g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4` 
   ```
4. Jalankan binary file avx2
   ```bash
      ./avx2 <n jumlah bins> <input>.jpg <output>.jpg > <output>.txt 
   ```
