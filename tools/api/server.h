#pragma once
/* HTTP listener, accept loop, connection tracking, auth/Host/Origin enforcement, and routing (server.c) */
#include <stdbool.h>

#include "api.h"

#define API_PORT 8091  /* default port (tools/install/rig.py PORT_BASE) */
#define API_CONNS 16   /* base concurrent connections (scales with parallel + 16 when parallel > 1) */
#define API_POLL_MS 1000
#define API_IDLE_S 10  /* header read idle timeout */
#define API_STALL_S 60 /* reply send timeout before declaring client gone */
#define API_QUIT_S 120 /* max seconds to wait for osmos-serve to save slots on clean SIGTERM */

/* bind IPv4/IPv6 (or "localhost" -> 127.0.0.1) non-blocking listening socket; sets *port_out (for --port 0),
   *loopback_out, and normalized host_out; returns >= 0 fd or -1 with err populated */
int server_listen(const char *host, int port, int backlog, int *port_out, bool *loopback_out, char host_out[64],
                  char err[OSMOS_ERR]);
bool server_valid_origin(const char *origin);
bool server_auth_ok(const Api *a, const Http *h);
void server_handle_conn(Api *a, Http *h);
int server_run(Api *a, int lfd);
