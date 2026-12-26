#ifndef OSMOS_PORT_DIRENT_H
#define OSMOS_PORT_DIRENT_H
#ifdef _WIN32
#include "port.h"
#include <windows.h>
#define DT_REG 8
#define DT_DIR 4
struct dirent
{
  unsigned long long d_ino;
  char d_name[MAX_PATH];
  unsigned char d_type;
};
typedef struct osmos_dir
{
  HANDLE h;
  WIN32_FIND_DATAA fd;
  struct dirent ent;
  int first;
  int fd_of; /* owned fd when created by fdopendir(), else -1 */
} DIR;
#ifdef __cplusplus
extern "C" { /* C++ TUs must reach the C definitions in port_win.c */
#endif
DIR *opendir(const char *path);
DIR *fdopendir(int fd);
struct dirent *readdir(DIR *d);
int closedir(DIR *d);
#ifdef __cplusplus
}
#endif
#endif
#endif
