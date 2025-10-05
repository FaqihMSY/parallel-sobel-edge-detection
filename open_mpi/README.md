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
// Parallel version with MPI (row distribution example)
int rowsPerProcess = in.h / world_size;
int startRow = rank * rowsPerProcess;
int endRow   = (rank == world_size - 1) ? in.h - 1 : (startRow + rowsPerProcess);

for (int y = startRow; y < endRow; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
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
| ![input](../test_cases/birds.jpg) | ![serial](../serial/test1.jpg) | ![parallel](path/to/parallel_output.jpg) |
| ![input](../test_cases/fish.jpg) | ![serial](../serial/test2.jpg) | ![parallel](path/to/parallel_output.jpg) |
| ![input](../test_cases/lion.jpg) | ![serial](../serial/test3.jpg) | ![parallel](path/to/parallel_output.jpg) |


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
