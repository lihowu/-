#include <chrono>
#include <mutex>
#include <thread>
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include <opencv2/opencv.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <robomini_interfaces/msg/gimbal_to_vision.hpp>
#include <robomini_interfaces/msg/vision_to_gimbal.hpp>

class VisionControl : public rclcpp::Node
{
public:
  VisionControl() : rclcpp::Node("vision_node")
  {
    // 仿真相机画面
    image_subscription_ = create_subscription<sensor_msgs::msg::Image>(
      "/camera/image_raw", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(image_mutex_);
        latest_image_ = std::move(msg);
      });

    // 云台反馈（先存着，后面做闭环用）
    gimbal_subscription_ = create_subscription<robomini_interfaces::msg::GimbalToVision>(
      "/gimbal_to_vision", rclcpp::SensorDataQoS(),
      [this](robomini_interfaces::msg::GimbalToVision::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lock(gimbal_mutex_);
        latest_gimbal_ = msg;
      });

    // 视觉指令出口（当前不发布，避免干扰仿真）
    vision_publisher_ = create_publisher<robomini_interfaces::msg::VisionToGimbal>(
      "/vision_to_gimbal", rclcpp::QoS(10));
  }

  sensor_msgs::msg::Image::ConstSharedPtr take_latest_image()
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    auto msg = latest_image_;
    latest_image_.reset();
    return msg;
  }

  robomini_interfaces::msg::GimbalToVision::ConstSharedPtr latest_gimbal()
  {
    std::lock_guard<std::mutex> lock(gimbal_mutex_);
    return latest_gimbal_;
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscription_;
  rclcpp::Subscription<robomini_interfaces::msg::GimbalToVision>::SharedPtr gimbal_subscription_;
  rclcpp::Publisher<robomini_interfaces::msg::VisionToGimbal>::SharedPtr vision_publisher_;

  std::mutex image_mutex_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_image_;

  std::mutex gimbal_mutex_;
  robomini_interfaces::msg::GimbalToVision::ConstSharedPtr latest_gimbal_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<VisionControl>();

  while (rclcpp::ok()) {
    rclcpp::spin_some(node);

    auto msg = node->take_latest_image();
    if (msg && msg->data.size() >= msg->step * msg->height) {
      cv::Mat rgb(msg->height, msg->width, CV_8UC3,
                  const_cast<uint8_t *>(msg->data.data()), msg->step);
      cv::Mat bgr;
      if (msg->encoding == "rgb8") {
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);   // gz 输出是 rgb8
      } else {
        bgr = rgb;
      }
      cv::imshow("camera", bgr);
    }

    if (cv::waitKey(1) == 27) {   // ESC 退出
      break;
    }
  }

  cv::destroyAllWindows();
  rclcpp::shutdown();
  return 0;
}