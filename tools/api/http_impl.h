/* Internal helpers shared between http_read.c (headers) and http_body.c (Content-Length & chunked body) */
#pragma once

#include <stddef.h>
#include <sys/types.h>

#include "api.h"

/* EINTR-safe deadline recv with per-poll idle timeout: >0 bytes, 0 EOF, -1 error, -2 deadline/idle expired */
ssize_t http_recv_by(int fd, void *p, size_t n, double deadline);
