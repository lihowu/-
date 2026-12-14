#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <opencv2/opencv.hpp>
#include <robomini_interfaces/msg/gimbal_to_vision.hpp>
#include <robomini_interfaces/msg/vision_to_gimbal.hpp>

static constexpr float R_MIN          = 45.f; // Hough 搜索半径下限（px）
static constexpr float R_MAX          = 65.f; // 上限；近靶 54~58、远靶 49~52、hub 56~61
static constexpr int   HOUGH_MIN_DIST = 60;   // 两个候选圆心的最小距离（px）
static constexpr int   HOUGH_PARAM1   = 80;   // Canny 高阈值
static constexpr int   HOUGH_PARAM2   = 22;   // 累加器阈值（越小越敏感、假圆越多）

static constexpr float BAR_SAMPLE_RATIO = 0.49f; // 灯条中心到靶心距离 / 靶盘半径
static constexpr int   BAR_CONTRAST     = 8;     // 灯条与靶盘中心的灰度差阈值
static constexpr int   BAR_MIN_COUNT    = 3;     // 4 个采样点至少几个明显不同
static constexpr int   PLATE_MAX_GRAY   = 100;   // 靶盘中心必须是暗色（排除天空/地面假圆）
static constexpr int   HUB_SECTORS      = 12;    // 找 hub 用的角度扇区数（30°/扇区）

static constexpr int   MIN_BAR_AREA   = 40;   // 单根灯条最小面积（像素）
static constexpr int   PRINT_EVERY    = 10;   // 每 N 帧打印一次识别结果

static constexpr int H_BLUE_LO = 90,  H_BLUE_HI = 130;
static constexpr int H_RED_LO1 = 0,   H_RED_HI1 = 12;
static constexpr int H_RED_LO2 = 168, H_RED_HI2 = 180;
static constexpr int SAT_MIN   = 100, VAL_MIN = 150;

static const cv::Point2f center (640.f, 410.f);
static constexpr float HUB_PITCH = 0.17f;

static const float fx = 1108.51;
static const float fy = fx;

enum class TargetType { Off, Pending, Active, Unknown };

struct Target
{
  cv::Point2f center;
  float radius = 0.f;
  int bars = 0;
  TargetType type = TargetType::Unknown;
};

struct DetectionResult
{
  std::vector<Target> targets;
  std::vector<cv::Point2f> pending_centers;
};

static const char * typeName(TargetType t)
{
  switch (t)
  {
    case TargetType::Pending: return "Pending";
    case TargetType::Active:  return "Active";
    case TargetType::Off:     return "Off";
    default:                  return "UNKNOWN";
  }
}

static int countBars(const cv::Mat & bgr, const cv::Point2f & center, float radius, bool blue)
{
  const int half = static_cast<int>(radius * 1.1f);
  cv::Rect roi(
    static_cast<int>(center.x) - half,
    static_cast<int>(center.y) - half,
    2 * half, 2 * half);
  roi &= cv::Rect(0, 0, bgr.cols, bgr.rows);
  if (roi.width < 5 || roi.height < 5) return 0;

  cv::Mat hsv;
  cv::cvtColor(bgr(roi), hsv, cv::COLOR_BGR2HSV);

  cv::Mat mask;
  if (blue)
  {
    cv::inRange(hsv, cv::Scalar(H_BLUE_LO, SAT_MIN, VAL_MIN),cv::Scalar(H_BLUE_HI, 255, 255), mask);
  }
  else
  {
    cv::Mat m1, m2;
    cv::inRange(hsv, cv::Scalar(H_RED_LO1, SAT_MIN, VAL_MIN),cv::Scalar(H_RED_HI1, 255, 255), m1);
    cv::inRange(hsv, cv::Scalar(H_RED_LO2, SAT_MIN, VAL_MIN),cv::Scalar(H_RED_HI2, 255, 255), m2);
    mask = m1 | m2;
  }

  cv::morphologyEx(mask, mask, cv::MORPH_OPEN,cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  int n = 0;
  for (const auto & c : contours)
  {
    if (cv::contourArea(c) < MIN_BAR_AREA) continue;
    const cv::Moments m = cv::moments(c);
    if (m.m00 <= 0.0) continue;
    const cv::Point2f bar(static_cast<float>(m.m10 / m.m00 + roi.x),static_cast<float>(m.m01 / m.m00 + roi.y));
    if (cv::norm(bar - center) > radius * 0.95f) continue;
    ++n;
  }
  return n;
}

static double patchMean(const cv::Mat & gray, const cv::Point2f & p)
{
  cv::Rect r(cvRound(p.x) - 2, cvRound(p.y) - 2, 5, 5);
  r &= cv::Rect(0, 0, gray.cols, gray.rows);
  if (r.width < 5 || r.height < 5) return -1.0;
  return cv::mean(gray(r))[0];
}

static int angularCoverage(const std::vector<Target> & cand, size_t i)
{
  bool occupied[HUB_SECTORS] = {false};
  for (size_t j = 0; j < cand.size(); ++j)
  {
    if (j == i) continue;
    const float dx = cand[j].center.x - cand[i].center.x;
    const float dy = cand[j].center.y - cand[i].center.y;
    const float a = std::atan2(dy, dx);
    int s = static_cast<int>((a + CV_PI) / (2.0 * CV_PI) * HUB_SECTORS);
    s = std::max(0, std::min(HUB_SECTORS - 1, s));
    occupied[s] = true;
  }
  int n = 0;
  for (int k = 0; k < HUB_SECTORS; ++k) if (occupied[k]) ++n;
  return n;
}

static int countPlateBars(const cv::Mat & gray, const cv::Point2f & center, float radius,const cv::Point2f & hub)
{
  cv::Point2f radial = center - hub;
  const float len = std::hypot(radial.x, radial.y);
  if (len < 1e-3f) return 0;
  radial *= 1.f / len;
  const cv::Point2f tangent(-radial.y, radial.x);

  const double center_val = patchMean(gray, center);

  if (center_val < 0.0 || center_val > PLATE_MAX_GRAY) return 0;

  const float d = BAR_SAMPLE_RATIO * radius;
  const cv::Point2f dirs[4] ={radial, cv::Point2f(-radial.x, -radial.y),tangent, cv::Point2f(-tangent.x, -tangent.y)};

  int n = 0;
  for (const auto & u : dirs)
  {
    const cv::Point2f p(center.x + d * u.x, center.y + d * u.y);
    const double v = patchMean(gray, p);
    if (v >= 0.0 && std::abs(v - center_val) > BAR_CONTRAST) ++n;
  }
  return n;
}

 
 
static DetectionResult detectTargets(const cv::Mat & bgr, bool blue)
{
  DetectionResult result;
  if (bgr.empty()) return result;

  cv::Mat gray, blur;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  cv::GaussianBlur(gray, blur, cv::Size(5, 5), 1.2);

  std::vector<cv::Vec3f> found;
  cv::HoughCircles(blur, found, cv::HOUGH_GRADIENT, 1.0,HOUGH_MIN_DIST, HOUGH_PARAM1, HOUGH_PARAM2,static_cast<int>(R_MIN), static_cast<int>(R_MAX));

  std::vector<Target> cand;
  for (const auto & c : found)
  {
    if (c[2] < R_MIN || c[2] > R_MAX) continue;
    Target t;
    t.center = cv::Point2f(c[0], c[1]);
    t.radius = c[2];
    const double cv = patchMean(gray, t.center);
    if (cv < 0.0 || cv > PLATE_MAX_GRAY) continue;
    cand.push_back(t);
  }
  if (cand.size() < 3)
  {
    return result;
  }

  size_t hub = 0;
  int best_cov = -1;
  for (size_t i = 0; i < cand.size(); ++i)
  {
    const int cov = angularCoverage(cand, i);
    if (cov > best_cov)
    {
      best_cov = cov;
      hub = i;
    }
  }

  for (size_t i = 0; i < cand.size(); ++i)
  {
    if (i == hub) continue;

    const int plate_bars = countPlateBars(gray, cand[i].center, cand[i].radius, cand[hub].center);
    if (plate_bars < BAR_MIN_COUNT) continue;

    Target t = cand[i];
    t.bars = countBars(bgr, t.center, t.radius, blue);
    t.type = (t.bars == 4) ? TargetType::Pending
            : (t.bars == 2) ? TargetType::Active
                            : TargetType::Off;
    result.targets.push_back(t);
    if (t.bars == 4)
      result.pending_centers.push_back(t.center);
  }
  return result;
}

static void drawTargets(cv::Mat & img, const std::vector<Target> & targets)
{
  for (const auto & t : targets)
  {
    cv::Scalar color(0, 0, 255);
    if (t.type == TargetType::Pending) color = cv::Scalar(0, 255, 0);
    else if (t.type == TargetType::Active) color = cv::Scalar(0, 180, 255);
    else if (t.type == TargetType::Off) color = cv::Scalar(170, 170, 170);

    cv::circle(img, t.center, static_cast<int>(t.radius), color, 2, cv::LINE_AA);

    const int r = static_cast<int>(t.radius * 1.05f);
    const cv::Rect box(static_cast<int>(t.center.x) - r,static_cast<int>(t.center.y) - r,2 * r, 2 * r);
    cv::rectangle(img, box, color, 2, cv::LINE_AA);

    char text[80];
    std::snprintf(text, sizeof(text), "%s (%.0f,%.0f)", typeName(t.type),t.center.x, t.center.y);
    cv::putText(img, text, cv::Point(box.x, std::max(14, box.y - 5)),cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
  }
}

class VisionNode : public rclcpp::Node
{
public:
  VisionNode() : rclcpp::Node("vision_node")
  {
    const std::string team = declare_parameter<std::string>("team", "blue");
    blue_ = (team == "blue" || team == "blue_team" || team == "0");

    image_subscription_ = create_subscription<sensor_msgs::msg::Image>("/camera/image_raw", rclcpp::SensorDataQoS(),[this](sensor_msgs::msg::Image::ConstSharedPtr msg)
    {
      std::lock_guard<std::mutex> lock(image_mutex_);
      latest_image_ = std::move(msg);
    });
    vision_publisher_ = create_publisher<robomini_interfaces::msg::VisionToGimbal>("/vision_to_gimbal", rclcpp::QoS(10));
    gimbal_subscription_ = create_subscription<robomini_interfaces::msg::GimbalToVision>("/gimbal_to_vision", rclcpp::SensorDataQoS(),[this](const robomini_interfaces::msg::GimbalToVision::ConstSharedPtr msg)
    /*旧思路回调错了。想用回调调用检测，应该写在图像的订阅回调里面。但是回调最好不做检测，容易堵塞订阅造成图像更新延迟。*/
    {
      {
        std::lock_guard<std::mutex> lock(gimbal_mutex_);
        latest_gimbal_ = msg;
      }

      bool valid = false;
      bool fire = false;
      float target_yaw = 0.f;
      float target_pitch = 0.f;
      {
        std::lock_guard<std::mutex> lock(cmd_mutex_);
        if (has_target_ && std::chrono::steady_clock::now() - last_target_time_ > std::chrono::milliseconds(300))
        {
          has_target_ = false;
          fire_ready_ = false;
        }
        valid = has_target_;
        fire = fire_ready_;
        target_yaw = target_yaw_;
        target_pitch = target_pitch_;
      }
      if (!valid)
      {
        aim_hub();
        return;
      }

      robomini_interfaces::msg::VisionToGimbal out_msg;
      out_msg.mode = fire ? 2 : 1;
      out_msg.yaw = target_yaw;
      out_msg.pitch = target_pitch;
      vision_publisher_->publish(out_msg);
    });
  }

  sensor_msgs::msg::Image::ConstSharedPtr take_latest_image()
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    auto msg = latest_image_;
    latest_image_.reset();//用指针指图，转移指针后立马用 .reset()释放指针数值，确保下一次take_latest_image()调用时不会重复使用旧图像，避免控制失衡
    return msg;
  }

  bool isBlue() const { return blue_; }

  robomini_interfaces::msg::GimbalToVision::ConstSharedPtr latest_gimbal()
  {
    std::lock_guard<std::mutex> lock(gimbal_mutex_);
    return latest_gimbal_;
  }

  void set_target(float yaw, float pitch, bool fire_ready)
  {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    target_yaw_ = yaw;
    target_pitch_ = pitch;
    fire_ready_ = fire_ready;
    has_target_ = true;
    last_target_time_ = std::chrono::steady_clock::now();
  }

  void mark_pending_missing()
  {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    fire_ready_ = false;
    if (has_target_ && std::chrono::steady_clock::now() - last_target_time_ > std::chrono::milliseconds(300))
    {
      has_target_ = false;
    }
  }

  void aim_hub()
  {
    robomini_interfaces::msg::VisionToGimbal out_msg;
    out_msg.mode = 1;
    out_msg.yaw = 0.0f;
    out_msg.pitch = HUB_PITCH;
    vision_publisher_->publish(out_msg);
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_subscription_;
  rclcpp::Subscription<robomini_interfaces::msg::GimbalToVision>::SharedPtr gimbal_subscription_;
  rclcpp::Publisher<robomini_interfaces::msg::VisionToGimbal>::SharedPtr vision_publisher_;

  std::mutex image_mutex_;
  sensor_msgs::msg::Image::ConstSharedPtr latest_image_;

  std::mutex gimbal_mutex_;
  robomini_interfaces::msg::GimbalToVision::ConstSharedPtr latest_gimbal_;

  std::mutex cmd_mutex_;
  float target_yaw_ = 0.f;
  float target_pitch_ = 0.f;
  bool has_target_ = false;
  bool fire_ready_ = false;
  std::chrono::steady_clock::time_point last_target_time_{};

  bool blue_ = true;
};




















int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<VisionNode>();

  bool show = true;
  try
  {
    cv::namedWindow("result", cv::WINDOW_AUTOSIZE);
  }
  catch (const cv::Exception &)
  {
    show = false;
  }

  long frame = 0;
  while (rclcpp::ok())
  {
    rclcpp::spin_some(node);

    auto msg = node->take_latest_image();
    if (!msg)
    {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      continue;
    }
    if (msg->data.size() < msg->step * msg->height) continue;

    cv::Mat raw(
      msg->height, msg->width, CV_8UC3,
      const_cast<uint8_t *>(msg->data.data()), msg->step);
    cv::Mat bgr;
    if (msg->encoding == "rgb8")
    {
      cv::cvtColor(raw, bgr, cv::COLOR_RGB2BGR);
    }
    else
    {
      bgr = raw;
    }

    const auto result = detectTargets(bgr, node->isBlue());

    if (result.pending_centers.size() == 1)
    {
      auto gimbal = node->latest_gimbal();
      if (gimbal)
      {
        const float dx = result.pending_centers[0].x - center.x;
        const float dy = result.pending_centers[0].y - center.y;
        node->set_target(
          static_cast<float>(gimbal->yaw - std::atan2(dx, fx)),
          static_cast<float>(gimbal->pitch - std::atan2(dy, fy)),
          std::hypot(dx, dy) < 25.f);
      }
      else
      {
        node->mark_pending_missing();
      }
    }
    else
    {
      node->mark_pending_missing();
    }

    if (show)
    {
      try
      {
        cv::Mat display = bgr.clone();
        drawTargets(display, result.targets);
        if (result.pending_centers.size() > 1)
        {
          cv::putText(display, "pending_centers > 1 : drop frame, re-detect",cv::Point(20, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7,cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        }
        cv::imshow("result", display);
        if (cv::waitKey(1) == 27) break;     // ESC 退出
      }
      catch (const cv::Exception &)
      {
        show = false;
      }
    }

    if (result.pending_centers.size() > 1)
    {
      RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 1000,"pending_centers=%zu > 1，丢弃本帧，重新检测",result.pending_centers.size());
      continue;
    }

    if (++frame % PRINT_EVERY == 0)
    {
      std::printf("targets=%zu\n", result.targets.size());
      for (const auto & t : result.targets)
      {
        std::printf(
          "  %-7s center=(%.1f, %.1f) r=%.1f bars=%d\n",
          typeName(t.type), t.center.x, t.center.y, t.radius, t.bars);
      }

      std::printf("pending_centers=%zu\n", result.pending_centers.size());
      if (result.pending_centers.size() == 1)
      {
        std::printf(
          "pending center=(%.1f, %.1f)\n",
          result.pending_centers[0].x, result.pending_centers[0].y);
      }
      std::fflush(stdout);
    }
  }

  if (show) cv::destroyAllWindows();
  rclcpp::shutdown();
  return 0;
}
