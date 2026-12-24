#ifndef OSMOS_PORT_POLL_H
#define OSMOS_PORT_POLL_H
#ifdef _WIN32
#include "port.h"
static inline int osmos_poll(struct pollfd *fds, unsigned long nfds, int timeout)
{
  return WSAPoll(fds, nfds, timeout);
}
#define poll osmos_poll
#endif
#endif
