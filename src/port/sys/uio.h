#ifndef OSMOS_PORT_SYS_UIO_H
#define OSMOS_PORT_SYS_UIO_H
#ifdef _WIN32
#include "port.h"
#ifndef OSMOS_IOVEC_DEFINED
#define OSMOS_IOVEC_DEFINED
struct iovec
{
  void *iov_base;
  size_t iov_len;
};
#endif
#endif
#endif
