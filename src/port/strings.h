#ifndef OSMOS_PORT_STRINGS_H
#define OSMOS_PORT_STRINGS_H
#ifdef _WIN32
/* MSVC/Win CRT shim (WIN-4.2): http_read/image/route use only the case-insensitive compares. */
#include <string.h> /* cl has no #include_next; UCRT's strings.h lives here (signal.h shim does the same) */
#ifndef strcasecmp
#define strcasecmp _stricmp
#endif
#ifndef strncasecmp
#define strncasecmp _strnicmp
#endif
#endif /* _WIN32 */
#endif /* OSMOS_PORT_STRINGS_H */
