#ifndef COIN_BIEVR_IMU_PROPAGATOR_H_
#define COIN_BIEVR_IMU_PROPAGATOR_H_

#include <deque>
#include <mutex>

#include "coin_bievr/common.h"

namespace coin_bievr {

// Dead-reckons the latest LiDAR-inertial state forward with every incoming IMU
// sample, so odometry is available at IMU rate in between registrations.
//
// It never feeds back into the pipeline: the pipeline only hands it a snapshot
// of the newest state (reset) after each frame, and it keeps its own copy of the
// raw IMU samples received since then. Both calls are thread-safe, so addImu can
// run on the sensor callback while the pipeline processes on another thread.
class ImuPropagator {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  // Everything the propagation needs from the pipeline, at one stamp.
  struct Anchor {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint64_t stamp = 0;
    Quaternion quat = Quaternion::Identity();
    V3 p = V3::Zero();
    V3 v = V3::Zero();  // world frame
    V3 acc_bias = V3::Zero();
    V3 gyro_bias = V3::Zero();
    V3 gravity = V3(0, 0, 9.80665);  // world frame, pointing up (a_W = R * a_meas - G)
    double acc_scale = 1.0;          // applied to raw accelerations before the bias
    ImuMeasurement imu;              // raw measurement at `stamp`
  };

  ImuPropagator() = default;

  // Adds a raw IMU sample. Returns true and fills `odom` with the propagated
  // state at imu.stamp when one is available.
  bool addImu(const ImuMeasurement& imu, Odometry& odom);

  // Re-anchors the propagation at a new pipeline state and replays the samples
  // received after it, so the next output continues from the corrected state.
  void reset(const Anchor& anchor);

 private:
  // Advances the propagated state to imu.stamp. Requires mutex_.
  void step(const ImuMeasurement& imu);

  std::mutex mutex_;
  std::deque<ImuMeasurement> buffer_;  // raw samples newer than the anchor
  bool initialized_ = false;
  Anchor anchor_;

  // Propagated state.
  uint64_t stamp_ = 0;
  Quaternion quat_ = Quaternion::Identity();
  V3 p_ = V3::Zero();
  V3 v_ = V3::Zero();
  V3 last_acc_ = V3::Zero();   // bias-corrected, scaled, body frame
  V3 last_gyro_ = V3::Zero();  // bias-corrected, body frame
};

}  // namespace coin_bievr

#endif  // COIN_BIEVR_IMU_PROPAGATOR_H_
