#ifndef COIN_BIEVR_SYNCHRONIZER_H_
#define COIN_BIEVR_SYNCHRONIZER_H_

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "coin_bievr/pipeline.h"

namespace coin_bievr {

class Synchronizer {
 public:
  // With threaded = true, Pipeline::processFrame runs on a worker thread, so
  // addImu/addPointcloud only queue data and return right away. The sensor
  // callbacks then keep running while a frame is processed, which the IMU-rate
  // odometry needs. Frames are still processed one at a time, in order and with
  // the same data as in the synchronous mode.
  explicit Synchronizer(std::shared_ptr<Pipeline> pipeline, bool threaded = false);
  virtual ~Synchronizer();
  bool addImu(const ImuMeasurement& imu);
  bool addPointcloud(const StampedIntensityPointcloud& cloud);
  // Stops the worker thread after the frame it is processing; frames still
  // queued are dropped. Call it before destroying anything the pipeline
  // publishes through. No-op in synchronous mode.
  void stop();

 private:
  struct Frame {
    std::vector<ImuMeasurement> imu;
    StampedIntensityPointcloud cloud;
  };

  // Requires mutex_.
  void synchronizeData();
  void workerLoop();

  std::deque<ImuMeasurement> imu_queue_;
  std::deque<StampedIntensityPointcloud> point_queue_;
  std::shared_ptr<Pipeline> pipeline_;

  const bool threaded_;
  std::mutex mutex_;
  std::condition_variable frame_cv_;
  std::deque<Frame> frames_;  // synchronized frames waiting for the worker
  bool stop_ = false;
  std::thread worker_;
};
}  // namespace coin_bievr

#endif  // COIN_BIEVR_SYNCHRONIZER_H_
