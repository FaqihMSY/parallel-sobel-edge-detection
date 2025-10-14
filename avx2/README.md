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
        // iterate each pixel (in column)
        int x = 1;
        for (; x < width-8-1; x += 8) {
            // create empty (fill with 0) int simd array for result (sx and sy)
            __m256i sx = _mm256_setzero_si256();
            __m256i sy = _mm256_setzero_si256();
            // process kernel operation (j = gy offset, yi = gx offset)
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    const unsigned char* p_start = &img.p[((j + y) * width) + (i + x)]; // take start pixel pointer
                    __m128i raw = _mm_loadl_epi64((const __m128i*)p_start); // load lower to simd array
                    __m256i data = _mm256_cvtepu8_epi32(raw); // convert to signed 32-bit int simd array

                    // init 256-bit vector with scalar int val from Gx and Gy -> multiply lower (to get 32-bit int) -> adds all
                    int wx = Gx[j+1][i+1];
                    int wy = Gy[j+1][i+1];

                    if(wx != 0) sx = _mm256_add_epi32(sx, _mm256_mullo_epi32(data, _mm256_set1_epi32(wx)));
                    if(wy != 0) sy = _mm256_add_epi32(sy, _mm256_mullo_epi32(data, _mm256_set1_epi32(wy)));
                }
            }
            
            // calculate magnitude: convert to float -> squared -> sum -> convert and rount to int
            __m256 sx_f = _mm256_cvtepi32_ps(sx);
            __m256 sy_f = _mm256_cvtepi32_ps(sy);
            __m256 mag_f = _mm256_sqrt_ps(_mm256_add_ps(_mm256_mul_ps(sx_f,sx_f), _mm256_mul_ps(sy_f,sy_f)));
            __m256i mag = _mm256_cvtps_epi32(mag_f); // convert magnitude to integer, rounding

            alignas(32) int temp[8]; // store result to temp
            _mm256_store_si256((__m256i*)temp, mag);
            unsigned char* out_ptr = &out.p[y*width + x];

            // update output based on mode -> cast to unsigned char
            // mode 0 and 1 use simd comp, mode 2 use scalar comp
            if (mode == 0) {
                __m256i min = _mm256_setzero_si256();
                __m256i max = _mm256_set1_epi32(255);
                __m256i res = _mm256_min_epi32(_mm256_max_epi32(mag, min), max);

                __m128i lo = _mm256_castsi256_si128(res);        // lower 128 bits
                __m128i hi = _mm256_extracti128_si256(res, 1);   // upper 128 bits

                __m128i packed16 = _mm_packs_epi32(lo, hi);      // signed saturate 32 -> 16
                __m128i packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128()); // unsigned saturate 16 -> 8
                _mm_storel_epi64((__m128i*)out_ptr, packed8);
            } else if (mode == 1) {
                __m256i thres = _mm256_set1_epi32(thresholds[0]);
                __m256i mask = _mm256_cmpgt_epi32(mag, thres);
                __m256i min = _mm256_setzero_si256();
                __m256i max = _mm256_set1_epi32(255);
                __m256i res = _mm256_blendv_epi8(max, min, mask);

                __m128i lo = _mm256_castsi256_si128(res);       // lower 128 bits
                __m128i hi = _mm256_extracti128_si256(res, 1);  // upper 128 bits

                __m128i packed16 = _mm_packs_epi32(lo, hi);
                __m128i packed8 = _mm_packus_epi16(packed16, _mm_setzero_si128());

                _mm_storel_epi64((__m128i*)out_ptr, packed8);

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
| ![input](../test_cases/birds.jpg) | ![serial](../serial/tests_avx2/birds.jpg) | ![parallel](tests/birds4.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/tests_avx2/fish.jpg) | ![parallel](tests/fish4.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/tests_avx2/lion.jpg) | ![parallel](tests/lion4.jpg) |
| ![input](../test_cases/snake.jpg) | ![serial](../serial/tests_avx2/snake.jpg) | ![parallel](tests/snake4.jpg) |
| ![input](../test_cases/view.jpg) | ![serial](../serial/tests_avx2/view.jpg) | ![parallel](tests/view4.jpg) |


### 4.2 Performance Comparison
Berikut adalah perbandingan performansi dari program sekuensial (n = 4) dan paralel dengan menggunakan AVX2 (n = 2, 4, 8).

#### Serial Version
| Bins Number| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|------------|-----------------|-----------------------|------------------|-----------------|
| 0 | birds.jpg |  20               |  5                     |   17               |   42              |
| 0 | fish.jpg | 426               |  613                     |   732               |   xx              |
| 0 | lion.jpg |  133               |  83                     |   97               |   xx              |
| 0 | snake.jpg |  61               |  63                     |   130               |   xx              |
| 0 | view.jpg |  200               |  146                     |  266               |   xx              |
| 1 | birds.jpg |  52               |  7                     |   23               |   82              |
| 1 | fish.jpg |  256               |  610                     |   199               |   xx              |
| 1 | lion.jpg |  30                |  65                     |   74               |   xx              |
| 1 | snake.jpg |  129               |  67                     |   219               |   xx              |
| 1 | view.jpg |  13               |  13                     |   8               |   34              |
| 4 | birds.jpg |  13               |  13                     |   8               |   34              |
| 4 | fish.jpg | 121                |  742                     |  236                |  1099               |
| 4 | lion.jpg |   12              |    101                   |     25             |  138               |
| 4 | snake.jpg |  31               |   125                    |    58              |  214               |
| 4 | view.jpg | 60                |   210                    |    48              |    318             |

#### Parallel Version
| Image Name | Bins Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 0           |  21              |    1                   |    17              |    39             |
| birds.jpg | 1           |   73              |    1                   |    12             |    86             |
| birds.jpg | 2           |   11              |    1                   |    6              |    18             |
| birds.jpg | 4           |   7              |    2                   |    8             |  17               |
| birds.jpg | 8           |  11               |    3                   |   9               |    23             |
| fish.jpg | 0           |   238              |   145                    |   669               |   xx              |
| fish.jpg | 1           |   234              |   156                    |   162              |   xx              |
| fish.jpg | 2           |   148              |   144                    |   55               |   347              |
| fish.jpg | 4           |   113              |      121                 |    106              |  340               |
| fish.jpg | 8           |   106              |     170                  |    161              |   437              |
| lion.jpg | 0           |   30              |   15                    |   123               |      xx           |
| lion.jpg | 1           |   80              |   18                    |   81               |      179           |
| lion.jpg | 2           |   41              |   21                    |   26               |      88           |
| lion.jpg | 4           |  17               |   13                    |   43               |      73           |
| lion.jpg | 8           |  15               |  15                     |   54               |       84          |
| snake.jpg | 0           |  89               |   16                   |   257               |     xx            |
| snake.jpg | 1           |  75               |   18                    |   214               |     xx            |
| snake.jpg | 2           |  60               |   14                    |   57               |     131            |
| snake.jpg | 4           |  30               |   24                    |     53             |     107            |
| snake.jpg | 8           |  25               |    33                   |     71             |     129            |
| view.jpg | 0           |   110              |     45                  |     194             |      xx           |
| view.jpg | 1           |   116              |     36                  |     185             |      xx           |
| view.jpg | 2           |   82              |     35                  |     41             |      159           |
| view.jpg | 4           |    52             |      47                 |      67            |     166            |
| view.jpg | 8           |   55              |      42                 |     65             |      162           |


### 4.3 Speedup and Efficiency
Berikut adalah perhitungan hasil test case dengan metriks speedup dan efficiency pada percobaan bins (n) = 4.
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes

| Bins Number| Image Name | Serial Time (ms) | Parallel Time | Speedup | Efficiency (%) |
|------------|------------|-----------------|----------------------------|---------|----------------|
| 0 | birds.jpg  | 34              | x                         | 2.00    | 25.0           |
| 0 | fish.jpg   | 1099            | x                        | 3.23    | 40.4           |
| 0 | lion.jpg   | 138             | x                         | 1.89    | 23.6           |
| 0 | snake.jpg  | 214             | x                        | 2.00    | 25.0           |
| 0 | view.jpg   | 318             | x                        | 1.91    | 23.9           |
| 1 | birds.jpg  | 34              | x                         | 2.00    | 25.0           |
| 1 | fish.jpg   | 1099            | x                        | 3.23    | 40.4           |
| 1 | lion.jpg   | 138             | x                         | 1.89    | 23.6           |
| 1 | snake.jpg  | 214             | x                        | 2.00    | 25.0           |
| 1 | view.jpg   | 318             | x                        | 1.91    | 23.9           |
| 4 | birds.jpg  | 34              | 17                         | 2.00    | 25.0           |
| 4 | fish.jpg   | 1099            | 340                        | 3.23    | 40.4           |
| 4 | lion.jpg   | 138             | 73                         | 1.89    | 23.6           |
| 4 | snake.jpg  | 214             | 107                        | 2.00    | 25.0           |
| 4 | view.jpg   | 318             | 166                        | 1.91    | 23.9           |



## 5. Discussion
Pendekatan menggunakan AVX2 dan SIMD berhasil mempercepat komputasi Sobel karena memungkinkan pemrosesan beberapa piksel sekaligus dalam satu instruksi. Perhitungan gradien horizontal, vertikal, dan magnitude gradien dapat dilakukan secara paralel pada register 256-bit, sehingga waktu eksekusi jauh lebih cepat dibandingkan metode sekuensial per-piksel, terutama untuk citra berukuran besar. Thresholding dan normalisasi juga dapat diproses secara vektor, sehingga seluruh alur konvolusi tetap efisien. <br> 

Karena SIMD bekerja di dalam satu inti, tantangan utama bukan pada distribusi data antar proses atau sinkronisasi, tetapi lebih pada manajemen memori dan alignment data agar AVX2 dapat membaca dan menulis register dengan benar. Selain itu, untuk baris atau piksel yang tidak kelipatan 8, diperlukan penanganan khusus menggunakan perhitungan skalar, sehingga alur kode menjadi sedikit lebih kompleks. <br>

Terdapat sedikit overhead pada konversi tipe data dan pemrosesan sisa piksel scalar di ujung baris atau kolom. Hal ini berdampak pada performa secara keseluruhan, terutama pada citra dengan ukuran kecil atau yang dimensinya tidak kelipatan 8. Namun, untuk citra besar, keuntungan SIMD jauh lebih signifikan dibanding overhead kecil tersebut, sehingga speedup tetap terlihat jelas.

## 6. Conclusion
Dari hasil eksperimen, paralelisasi menggunakan AVX2 SIMD terbukti efektif, karena pemrosesan beberapa piksel sekaligus dalam register 256-bit mempercepat komputasi Sobel secara signifikan dibandingkan versi sekuensial (23.6 - 40.4 %). Performa meningkat terutama pada citra berukuran besar, dengan speedup rata-rata mencapai 2–3 kali lebih cepat. Karena paralelisasi dilakukan di dalam satu inti (SIMD), tidak ada komunikasi antar proses, sehingga overhead komunikasi hampir tidak ada; _tradeoff_ utamanya adalah kebutuhan manajemen memori dan penanganan piksel sisa scalar untuk memastikan _data alignment_ dan hasil yang benar. Dengan demikian, peningkatan kecepatan diperoleh dengan sedikit tambahan kompleksitas pada kode.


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
