#ifndef OSMOS_PORT_UNISTD_H
#define OSMOS_PORT_UNISTD_H
#ifdef _WIN32
#include "port.h"
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#endif
#endif
