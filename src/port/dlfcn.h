#ifndef OSMOS_PORT_DLFCN_H
#define OSMOS_PORT_DLFCN_H
#ifdef _WIN32
#include "port.h"
#define RTLD_LAZY 0
#define RTLD_NOW 1
#define RTLD_LOCAL 4
#define RTLD_GLOBAL 8
void *dlopen(const char *name, int flags);
void *dlsym(void *handle, const char *sym);
int dlclose(void *handle);
const char *dlerror(void);
#endif
#endif
