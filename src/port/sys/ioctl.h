#ifndef OSMOS_PORT_SYS_IOCTL_H
#define OSMOS_PORT_SYS_IOCTL_H
/* shim: UCRT has no sys/ioctl.h; port.h's ioctl stub answers FICLONE with -1 */
#include <port.h>
#endif
