/* LD_PRELOAD shim for the ZED SDK 5.4 V4L2 capture race (original ZED, FW 1142):
 * its capture thread calls VIDIOC_DQBUF on an O_NONBLOCK fd before STREAMON returns, gets EAGAIN,
 * re-queues a buffer that is still queued (EINVAL) and exits -> "Corrupted frames were detected".
 * The camera also needs ~260 ms after STREAMON for its first frame, but the SDK declares the stream failed after
 * 100 ms (checkStreamStatus). So here:
 *  - DQBUF waits for a frame (poll, up to ZED_DQBUF_WAIT_MS, default 2000) instead of returning EAGAIN;
 *  - STREAMON returns only once the first frame is ready (poll, which does not dequeue it). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <poll.h>
#include <stdarg.h>
#include <stdlib.h>
#include <linux/videodev2.h>

typedef int (*ioctl_fn)(int, unsigned long, void *);

int ioctl(int fd, unsigned long req, ...) {
    static ioctl_fn real = 0;
    if (!real) real = (ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    int r = real(fd, req, arg);
    if (r == 0 && req == VIDIOC_STREAMON) {
        struct pollfd p = {fd, POLLIN, 0};
        poll(&p, 1, 2000);
        return 0;
    }
    if (r == -1 && errno == EAGAIN && req == VIDIOC_DQBUF) {
        static int wait_ms = -1;
        if (wait_ms < 0) { const char *s = getenv("ZED_DQBUF_WAIT_MS"); wait_ms = s ? atoi(s) : 2000; }
        struct pollfd p = {fd, POLLIN, 0};
        if (poll(&p, 1, wait_ms) > 0) r = real(fd, req, arg);
        else errno = EAGAIN;
    }
    return r;
}
