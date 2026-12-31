#ifndef OSMOS_PORT_SYS_SOCKET_H
#define OSMOS_PORT_SYS_SOCKET_H
#ifdef _WIN32
#include "port.h"
#include "sys/uio.h"
#define SOCK_NONBLOCK 0x800
#define SOCK_CLOEXEC 0x800000
#define MSG_DONTWAIT 0x40
#define MSG_NOSIGNAL 0x4000
#define MSG_PEEK 0x2
#define SHUT_RD 0
#define SHUT_WR 1
#define SHUT_RDWR 2
typedef struct msghdr
{
  void *msg_name;
  int msg_namelen;
  struct iovec *msg_iov;
  size_t msg_iovlen;
} msghdr;
SOCKET osmos_socket(int af, int type, int proto);
#define socket(a, b, c) osmos_socket(a, b, c)
int accept4(int fd, struct sockaddr *addr, socklen_t *len, int flags);
int socketpair(int domain, int type, int protocol, int fds[2]);
ssize_t sendmsg(int fd, const struct msghdr *msg, int flags);
/* Winsock recv/send reject Linux msg_flags; translate the ones the api tools use (WIN-6 smoke). */
ssize_t osmos_recv(int fd, void *buf, size_t len, int flags);
ssize_t osmos_send(int fd, const void *buf, size_t len, int flags);
#define recv(f, b, l, fl) osmos_recv(f, b, l, fl)
#define send(f, b, l, fl) osmos_send(f, b, l, fl)
#endif
#endif
