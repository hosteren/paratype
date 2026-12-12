#include "ggml_graph.hpp"
#include "backend.hpp"
#include "common.hpp"
#include "ggml.h"
#include <atomic>
#include <memory>
#include <mutex>

namespace pk {

// Process-global compute-thread override. 0 == unset (use the default thread
// count). Atomic so it is safe to set from one thread and read from the compute
// path; the benchmark CLI sets it once before any inference.
static std::atomic<int> g_num_threads{0};

void set_num_threads(int n) { g_num_threads.store(n < 0 ? 0 : n, std::memory_order_relaxed); }
int  num_threads()          { return g_num_threads.load(std::memory_order_relaxed); }

namespace {
// Process-global persistent backend. Created on first use with the configured
// thread count and reused across every graph computation. Holding it here (vs.
// per-Model) keeps the migration minimal: the components call pk::run_graph,
// which routes through this single Backend, so the per-call ggml_init/ggml_free
// churn is eliminated without threading a Backend handle through every layer.
// Task 2+ will fuse graphs on top of the same Backend.
static Backend* g_backend = nullptr;
int g_backend_threads = 0;
std::mutex g_backend_mutex;
} // namespace

constexpr int kDefaultThreads = 8;

Backend& global_backend() {
    if (!g_backend) {
        const int g = g_num_threads.load(std::memory_order_relaxed);
        const int n = g > 0 ? g : kDefaultThreads;
        g_backend = new Backend(n);
        g_backend_threads = n;
    }
    const int g = g_num_threads.load(std::memory_order_relaxed);
    if (g > 0 && g != g_backend_threads) {
        g_backend->set_n_threads(g);
        g_backend_threads = g;
    }
    return *g_backend;
}

void shutdown_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    if (g_backend) {
        delete g_backend;
        g_backend = nullptr;
    }
    g_backend_threads = 0;
}

bool run_graph(size_t /*mem_bytes*/, int n_threads,
               const std::function<ggml_tensor*(ggml_context*)>& build,
               std::vector<float>& out) {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    Backend& be = global_backend();
    // When no global override is set, honor the caller's per-call n_threads (the
    // historical behavior, used by the unit tests). A positive global override
    // already pinned the backend's thread count in global_backend().
    const int g = g_num_threads.load(std::memory_order_relaxed);
    if (g <= 0 && n_threads > 0 && n_threads != g_backend_threads) {
        be.set_n_threads(n_threads);
        g_backend_threads = n_threads;
    }

    // Backend::compute builds the graph in a no_alloc context, allocates via the
    // persistent gallocr, pushes inputs AFTER alloc, computes, and reads back.
    return be.compute(build, out);
}

} // namespace pk
