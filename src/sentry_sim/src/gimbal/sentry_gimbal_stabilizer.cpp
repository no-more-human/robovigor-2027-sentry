// Copyright 2026 RoboVigor contributors
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>

#include "sentry_sim/patrol_sweep.hpp"

namespace sentry_sim
{
// 两台导航雷达共用转台 yaw 关节。
class GimbalStabilizer : public gazebo::ModelPlugin
{
public:
  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    node_ = gazebo_ros::Node::Get(sdf);
    joint_ = model->GetJoint("gimbal_yaw_joint");
    if (!joint_) {
      RCLCPP_ERROR(node_->get_logger(), "Missing gimbal_yaw_joint in the navigation model");
      return;
    }
    small_yaw_ = model->GetJoint("small_yaw_joint");
    fixed_ = sdf->HasElement("fixed_scan") && sdf->Get<bool>("fixed_scan");
    pitch_ = model->GetJoint("patrol_pitch_joint");
    if (fixed_ || pitch_) {
      if (!small_yaw_) {
        RCLCPP_ERROR(node_->get_logger(), "Scan model lacks small yaw");
        return;
      }
      stop_ = node_->create_subscription<std_msgs::msg::Bool>(
        "/estop", 1, [this](const std_msgs::msg::Bool::SharedPtr msg) {
          stopped_.store(msg->data);
        });
      RCLCPP_INFO(node_->get_logger(), "Scan enabled: %s",
        pitch_ ? "world yaw + asymmetric yaw + pitch" : "fixed base dual yaw");
    }
    gimbal_ = joint_->GetChild();
    relative_target_ = joint_->Position(0);
    command_ = node_->create_subscription<std_msgs::msg::Bool>(
      "/spin_mode", 1, [this](const std_msgs::msg::Bool::SharedPtr message) {
        requested_.store(message->data);
      });
    states_ = node_->create_publisher<sensor_msgs::msg::JointState>("/joint_states", 10);
    pose_ = node_->create_publisher<geometry_msgs::msg::PoseStamped>("/gimbal_pose", 10);
    update_ = gazebo::event::Events::ConnectWorldUpdateBegin(
      std::bind(&GimbalStabilizer::Update, this, std::placeholders::_1));
    RCLCPP_INFO(node_->get_logger(), "Navigation turntable ready on /spin_mode");
  }

  void Reset() override
  {
    requested_.store(false);
    fault_ = false;
    stalls_.fill(-1.0);
    started_ = -1.0;
    active_ = false;
    last_publish_ = gazebo::common::Time::Zero;
    if (joint_) {
      relative_target_ = joint_->Position(0);
    }
  }

private:
  bool Stalled(size_t axis, double now, double error, double velocity)
  {
    if (!std::isfinite(error) || !std::isfinite(velocity)) {
      return true;
    }
    if (std::abs(error) < 0.04 || std::abs(velocity) > 0.01) {
      stalls_[axis] = -1.0;
    } else if (stalls_[axis] < 0.0) {
      stalls_[axis] = now;
    }
    return stalls_[axis] >= 0.0 && now - stalls_[axis] > 0.2;
  }

  void Scan(double now)
  {
    const bool stopped = stopped_.load() || (fixed_ && requested_.load());
    const double heading = gimbal_->WorldPose().Rot().Yaw();
    if (started_ < 0.0 || stopped || now < started_) {
      started_ = now;
      world_heading_ = heading;
      stalls_.fill(-1.0);
    }
    const double t = now - started_;
    const auto sweep = sweep_targets(t);
    const double big = joint_->Position(0);
    const double speed = pitch_ ? gimbal_->WorldAngularVel().Z() : joint_->GetVelocity(0);
    const double error = pitch_ ? wrap_angle(world_heading_ + sweep.heading - heading) :
      scan_wave(t, 20.0, 4.8) - big;
    const double q = small_yaw_->Position(0);
    const double v = small_yaw_->GetVelocity(0);
    const double yaw_error = (pitch_ ? sweep.yaw : scan_wave(t, 8.0, 2.4)) - q;
    const double p = pitch_ ? pitch_->Position(0) : 0.0;
    const double w = pitch_ ? pitch_->GetVelocity(0) : 0.0;
    if (!stopped && !fault_ &&
      ((fixed_ && std::abs(big) > 0.4) || std::abs(q) > 0.192 || std::abs(p) > 0.295 ||
      Stalled(0, now, error, speed) || Stalled(1, now, yaw_error, v) ||
      (pitch_ && Stalled(2, now, sweep.pitch - p, w))))
    {
      fault_ = true;
      RCLCPP_ERROR(node_->get_logger(), "Scan feedback fault or stall. Reset simulation to clear.");
    }
    const bool brake = stopped || fault_;
    const double forward = pitch_ ? sweep.rate : 0.0;
    joint_->SetForce(0, bounded_torque(
      (brake ? 0.0 : 80.0 * error + 4.0 * forward) - 4.0 * speed, 5.0));
    small_yaw_->SetForce(0, bounded_torque(
      (brake ? 0.0 : 12.0 * yaw_error) - 0.38 * v, 0.6));
    if (pitch_) {
      pitch_->SetForce(0, bounded_torque(
        (brake ? 0.0 : 12.0 * (sweep.pitch - p)) - 0.30 * w, 0.8));
    }
  }

  void Update(const gazebo::common::UpdateInfo & info)
  {
    if (fixed_ || pitch_) {
      Scan(info.simTime.Double());
    } else {
      const bool requested = requested_.load();
      if (requested != active_) {
        if (requested) {
          world_heading_ = gimbal_->WorldPose().Rot().Yaw();
        } else {
          relative_target_ = joint_->Position(0);
        }
        active_ = requested;
      }
      const double current = joint_->Position(0);
      if (active_) {
        relative_target_ = hold_heading(
          current, gimbal_->WorldPose().Rot().Yaw() - current, world_heading_);
      }
      const double rate = active_ ? gimbal_->WorldAngularVel().Z() : joint_->GetVelocity(0);
      joint_->SetForce(0, bounded_torque(80.0 * wrap_angle(relative_target_ - current) -
        4.0 * rate, 5.0));
    }
    if (info.simTime < last_publish_ ||
      (info.simTime - last_publish_).Double() >= 1.0 / 50.0)
    {
      last_publish_ = info.simTime;
      sensor_msgs::msg::JointState state;
      state.header.stamp.sec = static_cast<int32_t>(info.simTime.sec);
      state.header.stamp.nanosec = static_cast<uint32_t>(info.simTime.nsec);
      state.name = {"gimbal_yaw_joint"};
      state.position = {joint_->Position(0)};
      state.velocity = {joint_->GetVelocity(0)};
      state.effort = {joint_->GetForce(0)};
      // 发布实际关节反馈。
      if (small_yaw_) {
        state.name.push_back(small_yaw_->GetName());
        state.position.push_back(small_yaw_->Position(0));
        state.velocity.push_back(small_yaw_->GetVelocity(0));
        state.effort.push_back(small_yaw_->GetForce(0));
      }
      if (pitch_) {
        state.name.push_back("patrol_pitch_joint");
        state.position.push_back(pitch_->Position(0));
        state.velocity.push_back(pitch_->GetVelocity(0));
        state.effort.push_back(pitch_->GetForce(0));
      }
      states_->publish(state);
      auto message = PoseMessage(gimbal_->WorldPose());
      message.header = state.header;
      message.header.frame_id = "world";
      pose_->publish(message);
    }
  }

  static geometry_msgs::msg::PoseStamped PoseMessage(const ignition::math::Pose3d & actual)
  {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = actual.Pos().X();
    pose.pose.position.y = actual.Pos().Y();
    pose.pose.position.z = actual.Pos().Z();
    pose.pose.orientation.x = actual.Rot().X();
    pose.pose.orientation.y = actual.Rot().Y();
    pose.pose.orientation.z = actual.Rot().Z();
    pose.pose.orientation.w = actual.Rot().W();
    return pose;
  }

  bool fixed_{false};
  double started_{-1.0};
  std::atomic<bool> stopped_{false};
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr stop_;
  bool fault_{false};
  std::array<double, 3> stalls_{{-1.0, -1.0, -1.0}};
  gazebo::physics::JointPtr pitch_;
  gazebo::physics::JointPtr joint_;
  gazebo::physics::JointPtr small_yaw_;
  gazebo::physics::LinkPtr gimbal_;
  gazebo_ros::Node::SharedPtr node_;
  gazebo::event::ConnectionPtr update_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr command_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr states_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_;
  std::atomic<bool> requested_{false};
  bool active_{false};
  double world_heading_{0.0}, relative_target_{0.0};
  gazebo::common::Time last_publish_;
};

GZ_REGISTER_MODEL_PLUGIN(GimbalStabilizer)
}  // namespace sentry_sim
