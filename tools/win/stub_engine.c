/* WIN-13.6 probe engine: speaks just enough of osmos-serve's protocol for osmos-api tests:
   READY on start, and a canned T/DONE reply to one GEN. fake_engine.py can't be CreateProcess'd on Windows. */
#include "port.h"
#include <stdio.h>

int main(void) {
  WSADATA w;
  char b[4096];
  WSAStartup(MAKEWORD(2, 2), &w);
  osmos_win_child_stdio(); /* adopt OSMOS_SPAWN_IN/OUT socketpair ends; CRT stdout is dead (port.h) */
  const char *ready = "READY 4096 stop multi=1\n";
  write(osmos_out_fd(), ready, (int)strlen(ready));
  ssize_t kr;
  while ((kr = read(osmos_stdin_fd(), b, sizeof b - 1)) > 0) {
    b[kr] = 0; /* the reply is parsed as text: keep it NUL-terminated */
    if (!memcmp(b, "GEN", 3)) {
      const char *rp = strstr(b, "rid=");
      long long rid = rp ? atoll(rp + 4) : 0;
      char rep[128];
      int n = snprintf(rep, sizeof rep, "T %lld 1\nDONE %lld 1 2 0.5 0.5 stop\n", rid, rid);
      write(osmos_out_fd(), rep, (size_t)n); /* one write: the reader parses lines, not split packets */
    }
  }
  return 0;
}
