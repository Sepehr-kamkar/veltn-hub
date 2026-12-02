/* Veltn Kernel (VK) Persistent Thread Pool Header (POSIX pthread + Win32 SRWLOCK) */
#ifndef VELTN_VK_THREADPOOL_H
#define VELTN_VK_THREADPOOL_H

/* ---------- 5. Persistent Thread Pool (Zero per-op pthread_create overhead) ---------- */
#if VK_HAS_PTHREAD
#ifndef VK_POOL_MAX_WORKERS
#define VK_POOL_MAX_WORKERS 16
#endif
typedef struct {
    int initialized;
    int n_workers;
    int shutdown;
    uint64_t generation;
    int active_jobs;
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    pthread_t workers[VK_POOL_MAX_WORKERS];
    /* current matvec job payload */
    const int8_t *q;
    const float *scales;
    const float *x;
    float *out;
    int rows;
    int cols;
    int n_active_threads;
} VkThreadPool;

static VkThreadPool g_vk_pool = {0};

static void *vk_pool_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t last_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_vk_pool.mu);
        while (!g_vk_pool.shutdown && g_vk_pool.generation == last_gen) {
            pthread_cond_wait(&g_vk_pool.cv_start, &g_vk_pool.mu);
        }
        if (g_vk_pool.shutdown) {
            pthread_mutex_unlock(&g_vk_pool.mu);
            break;
        }
        last_gen = g_vk_pool.generation;
        int nt = g_vk_pool.n_active_threads;
        int rows = g_vk_pool.rows;
        int cols = g_vk_pool.cols;
        const int8_t *q = g_vk_pool.q;
        const float *scales = g_vk_pool.scales;
        const float *x = g_vk_pool.x;
        float *out = g_vk_pool.out;
        pthread_mutex_unlock(&g_vk_pool.mu);

        if (tid < nt) {
            int chunk = (rows + nt - 1) / nt;
            int rs = tid * chunk;
            int re = rs + chunk;
            if (rs < rows) {
                if (re > rows) re = rows;
                vk_matvec_q8_0_slice(q, scales, x, out, rs, re, cols);
            }
        }

        pthread_mutex_lock(&g_vk_pool.mu);
        g_vk_pool.active_jobs--;
        if (g_vk_pool.active_jobs == 0) {
            pthread_cond_signal(&g_vk_pool.cv_done);
        }
        pthread_mutex_unlock(&g_vk_pool.mu);
    }
    return NULL;
}

static void vk_pool_ensure(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
    if (g_vk_pool.initialized) return;
    pthread_mutex_init(&g_vk_pool.mu, NULL);
    pthread_cond_init(&g_vk_pool.cv_start, NULL);
    pthread_cond_init(&g_vk_pool.cv_done, NULL);
    g_vk_pool.n_workers = n_threads;
    g_vk_pool.shutdown = 0;
    g_vk_pool.generation = 0;
    for (int i = 0; i < n_threads; ++i) {
        pthread_create(&g_vk_pool.workers[i], NULL, vk_pool_worker_main, (void *)(intptr_t)i);
    }
    g_vk_pool.initialized = 1;
}
#endif

VK_EXPORT void vk_matvec_q8_0_pooled(const int8_t *q, const float *scales, const float *x, float *out, int rows, int cols, int n_threads) {
    if (!q || !scales || !x || !out || rows <= 0 || cols <= 0) return;
#if VK_HAS_PTHREAD
    if (n_threads > 1 && rows >= 128) {
        if (n_threads > VK_POOL_MAX_WORKERS) n_threads = VK_POOL_MAX_WORKERS;
        vk_pool_ensure(n_threads);
        int nt = n_threads < g_vk_pool.n_workers ? n_threads : g_vk_pool.n_workers;
        pthread_mutex_lock(&g_vk_pool.mu);
        g_vk_pool.q = q;
        g_vk_pool.scales = scales;
        g_vk_pool.x = x;
        g_vk_pool.out = out;
        g_vk_pool.rows = rows;
        g_vk_pool.cols = cols;
        g_vk_pool.n_active_threads = nt;
        g_vk_pool.active_jobs = g_vk_pool.n_workers;
        g_vk_pool.generation++;
        pthread_cond_broadcast(&g_vk_pool.cv_start);
        while (g_vk_pool.active_jobs > 0) {
            pthread_cond_wait(&g_vk_pool.cv_done, &g_vk_pool.mu);
        }
        pthread_mutex_unlock(&g_vk_pool.mu);
        return;
    }
#endif
    vk_matvec_q8_0_slice(q, scales, x, out, 0, rows, cols);
}


#endif /* VELTN_VK_THREADPOOL_H */
