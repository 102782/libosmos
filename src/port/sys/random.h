#ifndef OSMOS_PORT_SYS_RANDOM_H
#define OSMOS_PORT_SYS_RANDOM_H
#ifdef _WIN32
#include "port.h" /* getrandom() is declared there and implemented in port_win.c */
#endif /* _WIN32 */
#endif /* OSMOS_PORT_SYS_RANDOM_H */
