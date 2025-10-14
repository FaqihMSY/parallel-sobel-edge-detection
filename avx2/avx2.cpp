#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <immintrin.h> // avx2 intrinsics

// image struct
struct Image {
    int w, h;
    std::vector<unsigned char> p; // unsigned char: 8-bit integer data
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

// load/save
Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

// avx2 implementation (simd: single instruction multiple data)
Image avx2_sobel(const Image &img, int mode, const std::vector<int>& thresholds) {
    // sobel kernels
    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};

    // initialize result image = input
    Image out=img;
    int width = img.w;
    int height = img.h;

    // compute values for multi-level mode
    std::vector<int> vals;
    if (mode == 2) {
        int bins = thresholds.size() + 1;
        vals.resize(bins);
        for (int i =0;i <bins; i++) vals[i] = (255 * i) / (bins - 1);
    }

    // each pixel's size = 8 bit (uchar) -> to operate need to cast to uint (32-bit). avx2 vector can store 256-bit data = 8 uint
    // iterate each row. borders excluded in loop since sobel needs neighbouring pixels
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

        // remaining pixels in row (use scalar)
        for(; x < width - 1; ++x) {
            int sx_s = 0, sy_s = 0;
            for(int j =-1; j <= 1; j++)
                for(int i =-1; i <= 1; i++){
                    int px = img.at(x+i, y+j);
                    sx_s += px * Gx[j+1][i+1];
                    sy_s += px * Gy[j+1][i+1];
                }
            int res = (int)std::sqrt((double)sx_s * sx_s + (double)sy_s * sy_s);

            if (mode == 0){
                res = std::max(0,std::min(255,res));
                out.at(x,y) = static_cast<unsigned char>(res);
            } else if (mode==1){
                out.at(x,y) = (res>thresholds[0]) ? 0u : 255u;
            } else {
                int idx = 0;
                while(idx <(int)thresholds.size() && res >thresholds[idx]) ++idx;
                int res = std::max(0,std::min(255,vals[idx]));
                out.at(x,y) = static_cast<unsigned char>(res);
            }
        }
    }

    return out;
}

// main program
int main(int argc, char* argv[]) {
    // args uncomplete
    if (argc < 4) {
        std::cerr << "Usage: ./avx2 <mode (n)> input.jpg output.jpg > output.txt\n";
        return 1;
    }

    // extract info from args
    int n = std::stoi(argv[1]);
    std::string inputFile = argv[2];
    std::string outputFile = argv[3];

    // mode invalid
    if (n < 0) {
        std::cerr << "n must be >= 0\n";
        return 1;
    }

    // get node and determine thresholds
    int mode;
    std::vector<int> thresholds;
    if (n == 0) {
        mode = 0; // gradient magnitude
    } else if (n == 1) {
        mode = 1; // binary magnitude
        thresholds.push_back(128);
    } else {
        mode = 2; // multiple bins
        for (int  i = 1; i < n; i++) {
            thresholds.push_back(int ((255 * i) / n));
        }
    }

    // start process and get durations
    auto t0 = std::chrono::high_resolution_clock::now();
    Image img = loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();
    Image result = avx2_sobel(img, mode, thresholds);
    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(result, outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
    auto tProcess = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count();

    std::cout << "================ Sobel Edge Detection ================\n";
    std::cout << "Program Type : AVX2 (SIMD)\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Input      : " << tInput  << "\n";
    std::cout << "  Processing : " << tProcess   << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";
}