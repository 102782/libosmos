#ifndef OSMOS_PORT_LINUX_FS_H
#define OSMOS_PORT_LINUX_FS_H
/* shim: linux/fs.h on Windows carries only FICLONE; add ioctls as tests need them */
#ifndef FICLONE
#define FICLONE 0x9409
#endif
#endif
