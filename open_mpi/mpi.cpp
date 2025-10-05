#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <string>
#include <unistd.h>   // gethostname()

// image struct from serial
struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

// load image
Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

// save image
void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

// implementasi algorimta sobel
Image sobel(const Image &in, int mode, const std::vector<int>& thresholds) {
    int Gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3]={{1,2,1},{0,0,0},{-1,-2,-1}};
    Image out=in;

    for(int y=1;y<in.h-1;y++){
        for(int x=1;x<in.w-1;x++){
            int sx=0, sy=0;
            for(int ky=-1; ky<=1; ky++)
                for(int kx=-1; kx<=1; kx++){
                    int px=in.at(x+kx,y+ky);
                    sx += px * Gx[ky+1][kx+1];
                    sy += px * Gy[ky+1][kx+1];
                }
            int g = std::sqrt(sx*sx + sy*sy);

            if(mode == 0) { 
                out.at(x,y) = (g > 255) ? 255 : g;
            }
            else if(mode == 1) { 
                out.at(x,y) = (g > thresholds[0]) ? 0 : 255;
            }
            else {
                int bins = thresholds.size() + 1;
                std::vector<int> levels(bins);
                for(int i=0; i<bins; i++){
                    levels[i] = (255 * i) / (bins - 1);
                }

                int idx = 0;
                while(idx < thresholds.size() && g > thresholds[idx]) idx++;
                out.at(x,y) = levels[idx];
            }
        }
    }
    return out;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int mode;
    std::vector<int> thresholds;
    std::string inputFile, outputFile;
    long long tInput = 0, tOutput = 0;

    // get hostname
    char hostname[256];
    gethostname(hostname, 256);
    std::cout << "Rank " << rank << " of " << size << " running on " << hostname << std::endl;

    // root process handles arguments
    if (rank == 0) {
        if (argc < 4) {
            std::cerr << "Usage: mpirun -np <P> ./sobel_mpi n input.jpg output.jpg\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        int n = std::stoi(argv[1]);
        inputFile = argv[2];
        outputFile = argv[3];

        if (n < 0) {
            std::cerr << "Error: n must be >= 0\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        if (n == 0) mode = 0;
        else if (n == 1) {
            mode = 1;
            thresholds.push_back(128);
        } else {
            mode = 2;
            for (int i = 1; i < n; i++) {
                int threshold = (255 * i) / n;
                thresholds.push_back(threshold);
            }
        }
    }

    // broadcast parameters
    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int threshold_count = (rank == 0) ? thresholds.size() : 0;
    MPI_Bcast(&threshold_count, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank != 0) thresholds.resize(threshold_count);
    MPI_Bcast(thresholds.data(), threshold_count, MPI_INT, 0, MPI_COMM_WORLD);

    Image local_img, local_result;
    int width = 0, num_rows = 0;

    if (rank == 0) {
        // load input image
        auto t0 = std::chrono::high_resolution_clock::now();
        Image img = loadJPG(inputFile);
        auto t1 = std::chrono::high_resolution_clock::now();
        tInput = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        width = img.w;
        int rows_per_proc = img.h / size;
        int remaining = img.h % size;

        // send chunks to workers
        int offset = 0;
        for (int i = 1; i < size; i++) {
            int send_rows = rows_per_proc + (i <= remaining ? 1 : 0);
            MPI_Send(&width, 1, MPI_INT, i, 0, MPI_COMM_WORLD);
            MPI_Send(&send_rows, 1, MPI_INT, i, 1, MPI_COMM_WORLD);
            MPI_Send(&img.p[offset * width], send_rows * width, MPI_UNSIGNED_CHAR, i, 2, MPI_COMM_WORLD);
            offset += send_rows;
        }

        // masster’s chunk
        num_rows = rows_per_proc + (0 < remaining ? 1 : 0);
        local_img.w = width;
        local_img.h = num_rows;
        local_img.p.assign(img.p.begin(), img.p.begin() + num_rows * width);
    } else {
        // receive image metadata
        MPI_Recv(&width, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&num_rows, 1, MPI_INT, 0, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // receive pixel data
        local_img.w = width;
        local_img.h = num_rows;
        local_img.p.resize(num_rows * width);
        MPI_Recv(local_img.p.data(), num_rows * width, MPI_UNSIGNED_CHAR, 0, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // exchange ghost rows
    unsigned char *send_top = local_img.p.data();
    unsigned char *send_bottom = local_img.p.data() + (num_rows - 1) * width;
    std::vector<unsigned char> recv_top(width), recv_bottom(width);

    if (rank > 0) {
        MPI_Sendrecv(send_top, width, MPI_UNSIGNED_CHAR, rank - 1, 10,
                     recv_top.data(), width, MPI_UNSIGNED_CHAR, rank - 1, 11,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    if (rank < size - 1) {
        MPI_Sendrecv(send_bottom, width, MPI_UNSIGNED_CHAR, rank + 1, 11,
                     recv_bottom.data(), width, MPI_UNSIGNED_CHAR, rank + 1, 10,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    // extend local image
    Image extended = local_img;
    if (rank > 0) {
        extended.h += 1;
        extended.p.insert(extended.p.begin(), recv_top.begin(), recv_top.end());
    }
    if (rank < size - 1) {
        extended.h += 1;
        extended.p.insert(extended.p.end(), recv_bottom.begin(), recv_bottom.end());
    }

    // measure Sobel processing time
    auto t_proc0 = std::chrono::high_resolution_clock::now();
    Image result_ext = sobel(extended, mode, thresholds);
    auto t_proc1 = std::chrono::high_resolution_clock::now();
    long long proc_ms_local = std::chrono::duration_cast<std::chrono::milliseconds>(t_proc1 - t_proc0).count();

    // remove ghost rows from result
    int start_y = (rank > 0) ? 1 : 0;
    int end_y = result_ext.h - ((rank < size - 1) ? 1 : 0);
    local_result.w = width;
    local_result.h = end_y - start_y;
    local_result.p.resize(local_result.h * width);

    for (int y = 0; y < local_result.h; y++)
        std::copy(result_ext.p.begin() + (start_y + y) * width,
                  result_ext.p.begin() + (start_y + y + 1) * width,
                  local_result.p.begin() + y * width);

    // gather results to master
    if (rank == 0) {
        Image final_img = local_result;
        for (int i = 1; i < size; i++) {
            int recv_rows;
            MPI_Recv(&recv_rows, 1, MPI_INT, i, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            std::vector<unsigned char> recv_buf(recv_rows * width);
            MPI_Recv(recv_buf.data(), recv_rows * width, MPI_UNSIGNED_CHAR, i, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            final_img.p.insert(final_img.p.end(), recv_buf.begin(), recv_buf.end());
            final_img.h += recv_rows;
        }

        // save final image
        auto t_save0 = std::chrono::high_resolution_clock::now();
        saveJPG(final_img, outputFile);
        auto t_save1 = std::chrono::high_resolution_clock::now();
        tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t_save1 - t_save0).count();

        // compute max processing time among all ranks
        long long proc_ms_max = 0;
        MPI_Reduce(&proc_ms_local, &proc_ms_max, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

        std::cout << "\n================ Sobel Edge Detection ================\n";
        std::cout << "Program Type : Distributed MPI (no threads)\n";
        std::cout << "Processes    : " << size << "\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Mode         : " << mode << "\n";
        if (!thresholds.empty()) {
            std::cout << "Threshold(s) : ";
            for (auto t : thresholds) std::cout << t << " ";
            std::cout << "\n";
        }
        std::cout << "Image W x H  : " << width << " x " << final_img.h << "\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Input      : " << tInput  << "\n";
        std::cout << "  Processing : " << proc_ms_max << " (max across ranks)\n";
        std::cout << "  Output     : " << tOutput << "\n";
        std::cout << "======================================================\n";
    } else {
        // worker sends result back to root
        MPI_Send(&local_result.h, 1, MPI_INT, 0, 3, MPI_COMM_WORLD);
        MPI_Send(local_result.p.data(), local_result.h * width, MPI_UNSIGNED_CHAR, 0, 4, MPI_COMM_WORLD);

        // wend its processing time to root
        MPI_Reduce(&proc_ms_local, nullptr, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}