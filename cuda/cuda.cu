#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

// image struct
struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

// Function to load image using OpenCV
Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

// Function to save image using OpenCV
void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

// CUDA kernel for Sobel edge detection
__global__ void sobel_kernel(const unsigned char* in, unsigned char* out, int w, int h, int mode, const int* thresholds, int num_thresholds) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 1 && x < w - 1 && y >= 1 && y < h - 1) {
        int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
        int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};

        int sx = 0, sy = 0;
        for (int ky = -1; ky <= 1; ky++) {
            for (int kx = -1; kx <= 1; kx++) {
                int px = in[(y + ky) * w + (x + kx)];
                sx += px * Gx[ky + 1][kx + 1];
                sy += px * Gy[ky + 1][kx + 1];
            }
        }

        int g = sqrt(sx * sx + sy * sy);

        if (mode == 0) {
            out[y * w + x] = (g > 255) ? 255 : g;
        } else if (mode == 1) {
            out[y * w + x] = (g > thresholds[0]) ? 0 : 255;
        } else {
            int bins = num_thresholds + 1;
            int level = 0;
            while (level < num_thresholds && g > thresholds[level]) {
                level++;
            }
            out[y * w + x] = (255 * level) / (bins - 1);
        }
    }
}

// Host function to call the Sobel kernel
Image sobel(const Image &in, int mode, const std::vector<int>& thresholds, int block_dim_x, int block_dim_y) {
    Image out = in;
    int w = in.w;
    int h = in.h;
    size_t size = w * h * sizeof(unsigned char);

    unsigned char *d_in, *d_out;
    cudaMalloc((void**)&d_in, size);
    cudaMalloc((void**)&d_out, size);

    cudaMemcpy(d_in, in.p.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, out.p.data(), size, cudaMemcpyHostToDevice);

    int* d_thresholds = nullptr;
    if (!thresholds.empty()) {
        cudaMalloc((void**)&d_thresholds, thresholds.size() * sizeof(int));
        cudaMemcpy(d_thresholds, thresholds.data(), thresholds.size() * sizeof(int), cudaMemcpyHostToDevice);
    }

    dim3 threadsPerBlock(block_dim_x, block_dim_y);
    dim3 numBlocks((w + threadsPerBlock.x - 1) / threadsPerBlock.x, (h + threadsPerBlock.y - 1) / threadsPerBlock.y);

    sobel_kernel<<<numBlocks, threadsPerBlock>>>(d_in, d_out, w, h, mode, d_thresholds, thresholds.size());

    cudaDeviceSynchronize();

    cudaMemcpy(out.p.data(), d_out, size, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    if (d_thresholds) {
        cudaFree(d_thresholds);
    }

    return out;
}

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::cerr << "Usage: ./cuda n input.jpg output.jpg block_x block_y > output.txt\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile = argv[2];
    std::string outputFile = argv[3];
    int block_dim_x = std::stoi(argv[4]);
    int block_dim_y = std::stoi(argv[5]);


    if (n < 0) {
        std::cerr << "Error: n must be greater than or equal to 0\n";
        return 1;
    }

    int mode;
    std::vector<int> thresholds;

    if (n == 0) {
        mode = 0; // gradient magnitude
    } else if (n == 1) {
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    } else {
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++) {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img = loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();
    Image res = sobel(img, mode, thresholds, block_dim_x, block_dim_y);
    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res, outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    auto tProc = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    std::cout << "================ Sobel Edge Detection ================\n";
    std::cout << "Program Type : CUDA\n";
    std::cout << "Block Size   : " << block_dim_x << "x" << block_dim_y << "\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Input      : " << tInput << "\n";
    std::cout << "  Processing : " << tProc << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";

    return 0;
}
