#include <opencv2/opencv.hpp>

int main() {
    cv::VideoCapture cap(0);
    cv::Mat img;
    while (true)
    {
        cap >> img;
        cv::imshow("Camera", img);
        cv::waitKey(1);
    }
    return 0;
}
