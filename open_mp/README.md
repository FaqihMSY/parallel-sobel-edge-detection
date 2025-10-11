# Parallelization Report — Sobel Edge Detection with OpenMPI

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
Penugasan Tugas Kecil 2 ini bertujuan untuk meningkatkan efisiensi komputasi dalam pemrosesan citra digital dengan menerapkan paralelisasi berbasis OpenMP pada algoritma Sobel Edge Detection. Algoritma Sobel digunakan untuk mendeteksi tepi (edge) dalam gambar dengan menghitung estimasi gradien intensitas piksel pada arah horizontal dan vertikal.
Perhitungan ini memerlukan operasi konvolusi pada setiap piksel yang relatif mahal secara komputasi bila dijalankan secara sekuensial. Dengan memanfaatkan OpenMP, tugas komputasi Sobel dapat diparalelkan menggunakan shared memory model, di mana beberapa thread bekerja secara bersamaan dalam satu ruang memori. Setiap thread memproses sebagian baris citra (domain decomposition), sehingga keseluruhan waktu eksekusi dapat berkurang signifikan dibandingkan implementasi serial yang memproses seluruh piksel secara berurutan.



## 2. Theory: Parallelizable Operations
Explain which operations or functions in the program can be parallelized and why.  
Examples:
- Pixel-by-pixel convolution in the Sobel operator is independent and can be distributed across processes.  
- Gradient magnitude and thresholding can also be computed in parallel since each pixel is independent.  
- Image I/O is not parallelized as it does not benefit significantly from MPI.  


## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Pendekatan paralelisasi dilakukan dengan membagi domain citra berdasarkan baris piksel (rows) sehingga masing-masing thread menangani subset baris yang berbeda. Dengan shared memory model, seluruh thread membaca data dari citra input yang sama dan menuliskan hasilnya ke buffer keluaran yang sama dengan indeks yang berbeda untuk tiap piksel sehingga tidak terjadi konflik data (race condition).

### 3.2 Code Modifications
Document the changes you made to the code. Use **before vs after** snippets and provide explanations.

Example:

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
Komputasi versi paralel menghasilkan citra keluaran yang sama dengan versi serial. Hal ini karena algoritma Sobel yang digunakan identik, hanya cara pembagian dan pemrosesannya yang berbeda. Dalam versi paralel, setiap thread menghitung gradien untuk subset baris piksel secara mandiri menggunakan model shared memory, kemudian seluruh hasil ditulis langsung ke buffer keluaran bersama tanpa mengubah nilai piksel dari thread lain. Dengan demikian, tidak terdapat perbedaan hasil antara versi serial dan versi paralel. Perbedaannya hanya terletak pada waktu eksekusi, di mana versi paralel memproses citra berukuran besar dengan jauh lebih cepat karena beban kerja dibagi secara simultan antar-thread. Sebagai contoh, hasil pengujian berikut menunjukkan bahwa citra keluaran versi serial dan OpenMP parallel menghasilkan output yang identik.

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
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| image1.jpg | 2           |                 |                       |                  |                 |
| image1.jpg | 4           |                 |                       |                  |                 |
| image1.jpg | 8           |                 |                       |                  |                 |
| image2.jpg | 2           |                 |                       |                  |                 |
| image2.jpg | 4           |                 |                       |                  |                 |
| image2.jpg | 8           |                 |                       |                  |                 |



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
How to run the programs (compiling and running process must atleast)
