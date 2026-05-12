#ifndef MOE_DEVICE_BUFFER_H_
#define MOE_DEVICE_BUFFER_H_

#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "common.h"

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() : ptr_(nullptr), n_(0) {}
  explicit DeviceBuffer(size_t n) : ptr_(nullptr), n_(0) { resize(n); }
  ~DeviceBuffer() { free(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), n_(o.n_) {
    o.ptr_ = nullptr;
    o.n_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      free();
      ptr_ = o.ptr_;
      n_ = o.n_;
      o.ptr_ = nullptr;
      o.n_ = 0;
    }
    return *this;
  }

  void resize(size_t n) {
    if (n == n_) return;
    free();
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
    n_ = n;
  }

  void zero() {
    if (n_ > 0) CUDA_CHECK(cudaMemset(ptr_, 0, n_ * sizeof(T)));
  }

  void copy_from_host(const T* h, size_t n) {
    CUDA_CHECK(cudaMemcpy(ptr_, h, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  void copy_from_host(const std::vector<T>& v) {
    copy_from_host(v.data(), v.size());
  }
  void copy_to_host(T* h, size_t n) const {
    CUDA_CHECK(cudaMemcpy(h, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
  std::vector<T> to_host() const {
    std::vector<T> v(n_);
    copy_to_host(v.data(), n_);
    return v;
  }

  T* data() { return ptr_; }
  const T* data() const { return ptr_; }
  size_t size() const { return n_; }

 private:
  void free() {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    n_ = 0;
  }
  T* ptr_;
  size_t n_;
};

#endif  // MOE_DEVICE_BUFFER_H_
