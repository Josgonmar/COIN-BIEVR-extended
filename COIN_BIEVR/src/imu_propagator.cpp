#include "coin_bievr/imu_propagator.h"

#include "coin_bievr/log++.h"
#include "coin_bievr/utils.h"

namespace coin_bievr {

namespace {
// Upper bound on the replay buffer. reset() normally keeps it to the samples
// since the last LiDAR state; this only bounds it when no state arrives.
const uint64_t kMaxBufferNs = sToNs(10.0);
}  // namespace

bool ImuPropagator::addImu(const ImuMeasurement& imu, Odometry& odom) {
  std::lock_guard<std::mutex> lock(mutex_);

  buffer_.push_back(imu);
  while (!buffer_.empty() && imu.stamp > buffer_.front().stamp + kMaxBufferNs) {
    buffer_.pop_front();
  }

  if (!initialized_ || imu.stamp <= stamp_) return false;
  step(imu);

  odom.pose = Transform(quat_, p_);
  odom.linear_velocity = quat_.conjugate() * v_;
  odom.angular_velocity = last_gyro_;
  return true;
}

void ImuPropagator::reset(const Anchor& anchor) {
  std::lock_guard<std::mutex> lock(mutex_);

  anchor_ = anchor;
  stamp_ = anchor.stamp;
  quat_ = anchor.quat.normalized();
  p_ = anchor.p;
  v_ = anchor.v;
  last_acc_ = anchor.acc_scale * anchor.imu.acc - anchor.acc_bias;
  last_gyro_ = anchor.imu.gyro - anchor.gyro_bias;
  initialized_ = true;

  while (!buffer_.empty() && buffer_.front().stamp <= anchor.stamp) {
    buffer_.pop_front();
  }
  for (const ImuMeasurement& imu : buffer_) {
    step(imu);
  }
}

void ImuPropagator::step(const ImuMeasurement& imu) {
  const double dt = nsToS(imu.stamp - stamp_);
  const V3 acc = anchor_.acc_scale * imu.acc - anchor_.acc_bias;
  const V3 gyro = imu.gyro - anchor_.gyro_bias;

  // Midpoint integration: rotate with the mean angular rate, then integrate the
  // mean of the world-frame accelerations at both ends of the interval.
  const Quaternion quat_next =
      (quat_ * Quaternion(expMap(0.5 * (last_gyro_ + gyro) * dt))).normalized();
  const V3 acc_W = 0.5 * (quat_ * last_acc_ + quat_next * acc) - anchor_.gravity;

  p_ += v_ * dt + 0.5 * acc_W * dt * dt;
  v_ += acc_W * dt;
  quat_ = quat_next;
  last_acc_ = acc;
  last_gyro_ = gyro;
  stamp_ = imu.stamp;
}

}  // namespace coin_bievr
