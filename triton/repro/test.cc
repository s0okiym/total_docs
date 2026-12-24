// Exercise upstream BackendInputCollector on CPU without a running server.
// One request has a single INT32 input with one buffer per element, or
// zero buffers when empty, matching Core's AppendData behavior.
#include <cassert>
#include <cstring>
#include <iostream>

#include "triton/backend/backend_input_collector.h"

struct TRITONBACKEND_Input {
  std::vector<int32_t> values;
};
struct TRITONBACKEND_Request {
  TRITONBACKEND_Input input;
};
using Err = TRITONSERVER_Error*;
using Mem = TRITONSERVER_MemoryType;
constexpr Mem cpu = TRITONSERVER_MEMORY_CPU;
Err
TRITONBACKEND_RequestInput(
    TRITONBACKEND_Request* r, const char*, TRITONBACKEND_Input** in)
{
  *in = &r->input;
  return nullptr;
}
Err
TRITONBACKEND_InputPropertiesForHostPolicy(
    TRITONBACKEND_Input* in, const char*, const char**, TRITONSERVER_DataType*,
    const int64_t**, uint32_t*, uint64_t* bytes, uint32_t* n)
{
  *n = in->values.size();
  if (bytes)
    *bytes = *n * sizeof(int32_t);
  return nullptr;
}
Err
TRITONBACKEND_InputBufferForHostPolicy(
    TRITONBACKEND_Input* in, const char*, uint32_t i, const void** p,
    uint64_t* bytes, Mem* type, int64_t* id)
{
  *p = &in->values.at(i);
  *bytes = sizeof(int32_t);
  *type = cpu;
  *id = 0;
  return nullptr;
}
// Unexpected error handling or asynchronous work should fail the test.
Err
TRITONSERVER_ErrorNew(TRITONSERVER_Error_Code, const char* msg)
{
  std::cerr << msg;
  abort();
}
void
TRITONSERVER_ErrorDelete(Err)
{
  abort();
}
const char*
TRITONSERVER_ErrorMessage(Err)
{
  abort();
}
const char*
TRITONSERVER_ErrorCodeString(Err)
{
  abort();
}
TRITONSERVER_Error_Code
TRITONSERVER_ErrorCode(Err)
{
  abort();
}
Err
TRITONSERVER_LogMessage(TRITONSERVER_LogLevel, const char*, int, const char*)
{
  abort();
}
Err
TRITONBACKEND_ResponseSend(TRITONBACKEND_Response*, uint32_t, Err)
{
  abort();
}
const char*
TRITONSERVER_MemoryTypeString(Mem)
{
  abort();
}
namespace triton::common {
size_t
AsyncWorkQueue::WorkerCount()
{
  return 1;
}
Error
AsyncWorkQueue::AddTask(std::function<void()>&&)
{
  abort();
}
}  // namespace triton::common
static int32_t sentinel;
namespace triton::backend {
Err
CommonErrorToTritonError(common::Error)
{
  abort();
}
Mem
GetUsePinnedMemoryType(Mem)
{
  abort();
}
Err
CopyBuffer(
    const std::string&, Mem src, int64_t, Mem dst, int64_t, size_t n,
    const void* p, void* q, cudaStream_t, bool* cuda, bool)
{
  assert(src == cpu && dst == cpu);
  memcpy(q, p, n);
  *cuda = false;
  return nullptr;
}
Err
BackendMemory::Create(
    TRITONBACKEND_MemoryManager* mgr, const std::vector<AllocationType>&,
    int64_t, size_t bytes, BackendMemory** out)
{
  auto p = new char[bytes];
  for (size_t i = 0; i < bytes; i += 4) memcpy(p + i, &sentinel, 4);
  *out = new BackendMemory(mgr, AllocationType::CPU, 0, p, bytes);
  return nullptr;
}
BackendMemory::~BackendMemory()
{
  delete[] buffer_;
}
Mem
BackendMemory::AllocTypeToMemoryType(AllocationType)
{
  return cpu;
}
}  // namespace triton::backend

int
main(int argc, char** argv)
{
  const bool exhaustive = argc == 2 && std::string(argv[1]) == "--exhaustive";
  if (argc != 1 && !exhaustive) return 2;
  std::vector<std::string> patterns = {
      "AB", "EA", "EAB", "AEB", "ABE", "EEB", "AEEB", "EE", "MEB"};
  if (exhaustive) {
    // All nonempty strings of length 1 through 7 over {E, A, M}.
    patterns.clear();
    std::vector<std::string> layer = {""};
    for (int length = 1; length <= 7; ++length) {
      std::vector<std::string> next;
      for (const auto& prefix : layer)
        for (char kind : std::string("EAM")) next.push_back(prefix + kind);
      patterns.insert(patterns.end(), next.begin(), next.end());
      layer.swap(next);
    }
  }
  int failed = 0, total = 0;
  for (bool automatic : {false, true})
    for (bool coalesce : {false, true}) {
      for (const auto& pattern : patterns) {
        for (int fill : {-11, -22}) {
          sentinel = fill;
          std::vector<TRITONBACKEND_Request> batch(pattern.size());
          std::vector<TRITONBACKEND_Request*> requests;
          std::vector<int32_t> expected;
          for (size_t i = 0; i < batch.size(); ++i) {
            auto& v = batch[i].input.values;
            if (pattern[i] == 'A')
              v = {101};
            if (pattern[i] == 'B')
              v = {202};
            if (pattern[i] == 'M')
              v = {301, 302};
            if (exhaustive) {
              // Distinguish duplicate lengths, so a reordered copy also fails.
              for (size_t j = 0; j < v.size(); ++j)
                v[j] = static_cast<int32_t>(i * 100 + j + 1);
            }
            expected.insert(expected.end(), v.begin(), v.end());
            requests.push_back(&batch[i]);
          }
          std::vector<TRITONBACKEND_Response*> responses(batch.size(), nullptr);
          triton::backend::BackendInputCollector c(
              requests.data(), batch.size(), &responses, nullptr, false,
              nullptr, nullptr, nullptr, 0, nullptr, false, coalesce);
          std::vector<int32_t> actual(expected.size(), fill);
          size_t bytes = actual.size() * sizeof(int32_t);
          if (automatic) {
            const char* data;
            size_t n;
            Mem type;
            int64_t id;
            auto err = c.ProcessTensor(
                "x", nullptr, 0, {{cpu, 0}}, &data, &n, &type, &id);
            assert(!err && n == bytes);
            assert(!c.Finalize());
            if (bytes)
              memcpy(actual.data(), data, bytes);
          } else {
            c.ProcessTensor(
                "x", reinterpret_cast<char*>(actual.data()), bytes, cpu, 0);
            assert(!c.Finalize());
          }
          ++total;
          if (actual != expected) {
            ++failed;
            std::cout << (automatic ? "auto" : "provided")
                      << " coalesce=" << coalesce << " " << pattern
                      << " expected";
            for (auto v : expected) std::cout << " " << v;
            std::cout << " got";
            for (auto v : actual) std::cout << " " << v;
            std::cout << "\n";
          }
        }
      }
    }
  std::cout << failed << "/" << total << " mismatches\n";
  return failed ? 1 : 0;
}
